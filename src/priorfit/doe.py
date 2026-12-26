"""Using a surrogate for designed experiments: next runs, important factors, a safe wrapper."""

import numpy as np
from scipy.stats import qmc

from .surrogates import network


class Space:
    """Named factors with their ranges; converts to and from the coded scale [-1, 1].

    Space(temperature=(20, 60), dose=(0.01, 10, "log")): doses, concentrations and times often act
    by their logarithm. The middle of a logarithmic range is the geometric mean, here 0.32.
    """

    def __init__(self, **ranges: tuple):
        self.names = list(ranges)
        kind = [r[2] if len(r) > 2 else "linear" for r in ranges.values()]
        if set(kind) - {"linear", "log"}:
            raise ValueError("a scale is 'linear' or 'log'")
        self.log = np.array([k == "log" for k in kind])
        lo, hi = np.array([r[:2] for r in ranges.values()], float).T
        if np.any(hi <= lo):
            raise ValueError("every range needs a lower and a higher limit")
        if np.any(lo[self.log] <= 0):
            raise ValueError("a logarithmic range must start above 0")
        self.lo, self.hi = self._scale(lo), self._scale(hi)

    def _scale(self, X) -> np.ndarray:
        X = np.array(X, float)
        X[..., self.log] = np.log(X[..., self.log])
        return X

    def code(self, runs) -> np.ndarray:
        if len(runs) and isinstance(runs[0], dict):
            runs = [[r[n] for n in self.names] for r in runs]
        X = np.asarray(runs, float)
        for j in np.flatnonzero(self.log):
            if np.any(X[..., j] <= 0):
                raise ValueError(f"{self.names[j]} is on a logarithmic scale and must be above 0")
        Z = 2 * (self._scale(X) - self.lo) / (self.hi - self.lo) - 1
        for j in np.flatnonzero((np.abs(Z) > 1 + 1e-9).reshape(-1, len(self.names)).any(0)):
            raise ValueError(f"a run lies outside the range of {self.names[j]}: widen the range")
        return np.clip(Z, -1, 1)

    def decode(self, Z) -> list[dict[str, float]]:
        X = self.lo + (np.asarray(Z) + 1) / 2 * (self.hi - self.lo)
        X[..., self.log] = np.exp(X[..., self.log])
        return [dict(zip(self.names, map(float, x))) for x in X]


def candidates(k: int, size: int = 512, rng=None) -> np.ndarray:
    """Scrambled Sobol points and, for few factors, the points with levels -1, 0, 1."""
    points = 2 * qmc.Sobol(k, seed=rng).random(size) - 1
    if k <= 5:
        grid = np.stack(np.meshgrid(*[[-1.0, 0.0, 1.0]] * k), -1).reshape(-1, k)
        points = np.vstack([points, grid])
    return points


def suggest(X, y, options=None, batch: int = 1, maximise: bool = True, surrogate=network, rng=None):
    """The next runs by expected improvement of the true response.

    For a batch, each chosen run is added with its predicted mean before the next is chosen, and
    settings close to it count less.
    The best value so far is the best predicted mean at a finished run, not the best reading.
    Returns coded settings (batch, k) and their expected improvements.
    """
    X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float)
    sign = 1.0 if maximise else -1.0
    P = candidates(X.shape[1], rng=rng) if options is None else np.asarray(options, float)
    y, picked, gains = sign * y, [], []
    for _ in range(batch):
        truth, _ = surrogate(X, y, np.vstack([P, X]))
        best = truth.mean[len(P) :].max()
        ei = truth.improvement(best)[: len(P)]
        for q in picked:  # keep the runs of a batch apart (after Gonzalez et al. 2016)
            ei = ei * -np.expm1(-((P - q) ** 2).sum(1) / (2 * 0.25**2))
        i = int(np.argmax(ei))
        picked.append(P[i])
        gains.append(float(ei[i]))
        X, y = np.vstack([X, P[i]]), np.append(y, truth.mean[i])
    return np.array(picked), np.array(gains)


def importance(X, y, surrogate=network, size: int = 256, rng=None) -> np.ndarray:
    """Share of the predicted variation that disappears when a factor is held fixed.

    Total Sobol indices of the predicted mean, by the estimator of Jansen (1999).
    """
    k = np.atleast_2d(X).shape[1]
    U = 2 * qmc.Sobol(2 * k, seed=rng).random(size) - 1
    A, B = U[:, :k], U[:, k:]
    mixed = np.repeat(A[None], k, 0)
    for j in range(k):
        mixed[j, :, j] = B[:, j]
    m = surrogate(X, y, np.vstack([A, mixed.reshape(-1, k)]))[0].mean
    base, rest = m[:size], m[size:].reshape(k, size)
    return ((base - rest) ** 2).mean(1) / 2 / max(base.var(), 1e-12)


def leave_one_out(X, y, surrogate=network) -> dict[str, float]:
    """How well the surrogate predicts each run from the others: a check on your own data."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    lp, err, inside = [], [], []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        _, seen = surrogate(X[keep], y[keep], X[i : i + 1])
        lp.append(seen.logpdf(y[i : i + 1])[0])
        err.append(seen.mean[0] - y[i])
        inside.append(seen.quantile(0.05)[0] <= y[i] <= seen.quantile(0.95)[0])
    return {
        "log_density": float(np.mean(lp)),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "coverage_90": float(np.mean(inside)),
    }


def tabpfn(X, y, Xnew):
    """The same interface for the published TabPFN regressor (package `tabpfn`).

    Written from its documentation and NOT tested here, because its weights could not be
    downloaded. It predicts observations; the first mixture is therefore the same as the second.
    """
    from tabpfn import TabPFNRegressor

    from .mixture import Mixture

    model = TabPFNRegressor()
    model.fit(np.asarray(X), np.asarray(y))
    levels = [(i + 0.5) / 20 for i in range(20)]
    q = np.array(model.predict(np.asarray(Xnew), output_type="quantiles", quantiles=levels)).T
    width = np.maximum(np.diff(q, axis=1).mean(1, keepdims=True), 1e-9)
    m = Mixture(np.full(q.shape, 1 / 20), q, np.broadcast_to(width, q.shape))
    return m, m
