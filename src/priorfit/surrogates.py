"""Surrogates for small experiments behind one interface.

Each takes runs X (n, k) scaled to [-1, 1], responses y (n) and new settings (m, k), and
returns two mixtures: for the true response and for a new observation.
"""

import functools
from importlib import resources

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

from . import transformer as N
from .mixture import Mixture


def _standard(X, y, Xnew):
    X, y, Xnew = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float), np.asarray(Xnew, float)
    if X.ndim != 2 or y.shape != (len(X),) or Xnew.ndim != 2 or Xnew.shape[1] != X.shape[1]:
        raise ValueError("expected X (n, k), y (n) and new settings (m, k)")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("missing values: leave the run out")
    if len(y) < 3:
        raise ValueError("at least three runs are needed")
    s = y.std(ddof=1)
    return X, y, Xnew, y.mean(), s if s > 0 else 1.0


@functools.cache
def weights() -> dict[str, np.ndarray]:
    with resources.files(__package__).joinpath("weights.npz").open("rb") as f:
        return {k: v.astype(np.float32) for k, v in np.load(f).items()}


def network(X, y, Xnew):
    """The pre-trained network. No fitting: the data are the input of one forward pass.

    Trained for 1 to 6 factors and 4 to 30 runs; outside this range it warns.
    """
    X, y, Xnew, c, s = _standard(X, y, Xnew)
    if X.shape[1] > 6 or not 4 <= len(X) <= 30:
        import warnings

        warnings.warn("outside the range of training (1-6 factors, 4-30 runs)", stacklevel=2)
    if max(np.abs(X).max(), np.abs(Xnew).max()) > 1 + 1e-9:
        raise ValueError("scale all factors to [-1, 1]")
    f32 = np.float32
    raw = N.forward(weights(), X.astype(f32), ((y - c) / s).astype(f32), Xnew.astype(f32))
    return tuple(Mixture(*[a.astype(float) for a in m]).shifted(c, s) for m in N.mixtures(raw))


# --- Gaussian processes -------------------------------------------------------------------


def _matern(D2):
    r = np.sqrt(5 * D2)
    return (1 + r + r * r / 3) * np.exp(-r)


def _posterior(K, noise, Kn, knn, y):
    """Mean and variance of the function at new points, and the log marginal likelihood."""
    L = np.linalg.cholesky(K + noise * np.eye(len(y)))
    a = cho_solve((L, True), y)
    V = solve_triangular(L, Kn, lower=True)
    like = -0.5 * y @ a - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)
    return Kn.T @ a, np.maximum(knn - (V * V).sum(0), 1e-10), like


def _fit(X, y, penalty, starts, rng):
    n, k = X.shape
    D2 = (X[:, None] - X[None]) ** 2

    def value(t):  # log lengthscales, log signal variance, log noise variance
        q = D2 / np.exp(2 * t[:k])
        r = np.sqrt(5 * q.sum(-1))
        e = np.exp(-r)
        S, v = np.exp(t[k]) * (1 + r + r * r / 3) * e, np.exp(t[k + 1])
        try:
            L = np.linalg.cholesky(S + (v + 1e-8) * np.eye(n))
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(t)
        a = cho_solve((L, True), y)
        W = np.outer(a, a) - cho_solve((L, True), np.eye(n))
        g = np.empty_like(t)
        base = np.exp(t[k]) * 5 / 3 * (1 + r) * e  # derivative with respect to log lengthscale
        g[:k] = 0.5 * np.einsum("ij,ijl->l", W * base, q)
        g[k], g[k + 1] = 0.5 * np.sum(W * S), 0.5 * v * np.trace(W)
        f = -0.5 * y @ a - np.log(np.diag(L)).sum()
        m, s = penalty
        f -= 0.5 * np.sum(((t - m) / s) ** 2)
        g -= (t - m) / s**2
        return -f, -g

    bounds = [(-3.5, 5)] * k + [(-5, 5), (-13, 2)]
    best = None
    for i in range(starts):
        t0 = np.r_[rng.normal(0, 1, k) if i else np.zeros(k), 0.0, -4.0 if i % 2 == 0 else -1.0]
        r = minimize(value, t0, jac=True, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def _gp(X, y, Xnew, penalty, starts, rng):
    X, y, Xnew, c, s = _standard(X, y, Xnew)
    k = X.shape[1]
    t = _fit(X, (y - c) / s, penalty(k), starts, rng or np.random.default_rng(0))
    l, v, noise = np.exp(t[:k]), np.exp(t[k]), np.exp(t[k + 1])
    K = v * _matern((((X[:, None] - X[None]) / l) ** 2).sum(-1))
    Kn = v * _matern((((X[:, None] - Xnew[None]) / l) ** 2).sum(-1))
    m, w, _ = _posterior(K, noise + 1e-8, Kn, v, (y - c) / s)
    one = np.ones((len(m), 1))
    return tuple(
        Mixture(one, m[:, None], np.sqrt(q)[:, None]).shifted(c, s) for q in (w, w + noise)
    )


def gp_likelihood(X, y, Xnew, starts: int = 5, rng=None):
    """Gaussian process (Matérn 5/2, one lengthscale per factor), maximum likelihood."""
    return _gp(X, y, Xnew, lambda k: (np.zeros(k + 2), np.full(k + 2, 1e3)), starts, rng)


def gp_penalised(X, y, Xnew, starts: int = 5, rng=None):
    """The same with mild priors: lengthscales near 1.5 (they grow with the number of factors),
    signal near 1, noise sd near 0.1, each within a factor of two to four."""

    def penalty(k):
        centre = np.r_[np.full(k, 0.4 + 0.5 * np.log(k)), 0.0, 2 * np.log(0.1)]
        return centre, np.r_[np.full(k, 0.8), 1.0, 2.0]

    return _gp(X, y, Xnew, penalty, starts, rng)


def _draw(k, S, rng):
    """Hyperparameters from the prior of the network (see training/prior.py), without bends."""
    active = rng.random((S, k)) > rng.uniform(0, 0.6, (S, 1))
    active[np.arange(S), rng.integers(0, k, S)] = True
    kind = rng.choice(3, S, p=[0.45, 0.25, 0.3])
    return dict(
        slope=active / np.exp(0.2 + 0.7 * rng.normal(size=(S, k))),
        rough=rng.random(S) < 0.5,
        smooth=np.select([kind == 0, kind == 1], [1.0, 0.0], rng.uniform(0.05, 0.6, S)),
        poly=np.where(kind == 0, 0.0, 1.0),
        main=active * np.exp(0.5 * rng.normal(size=(S, k))),
        cross=rng.uniform(0, 0.8, S),
        square=rng.uniform(0, 1, S),
        additive=rng.random(S) < 0.2,
        noise=np.exp(rng.uniform(np.log(0.01), np.log(1.2), S)),
    )


def _kernels(h, X, Z):
    e = lambda q: q[:, None, None]  # noqa: E731
    d2 = ((X[:, None] - Z[None])[None] * h["slope"][:, None, None, :]) ** 2
    r2 = d2.sum(-1)
    joint = np.where(e(h["rough"]), _matern(r2), np.exp(-r2 / 2))
    on = (h["slope"] > 0) * 1.0
    single = np.where(e(h["rough"])[..., None], _matern(d2), np.exp(-d2 / 2))
    alone = np.einsum("sabj,sj->sab", single, on) / e(on.sum(-1))
    P = (X[:, None] * Z[None])[None] * (h["main"] ** 2)[:, None, None, :]
    line, sq = P.sum(-1), (P * P).sum(-1)
    poly = line + e(h["cross"]) ** 2 * (line**2 - sq) / 2 + e(h["square"]) ** 2 * sq
    return e(h["smooth"]) ** 2 * np.where(e(h["additive"]), alone, joint) + e(h["poly"]) * poly


def gp_average(X, y, Xnew, draws: int = 2000, keep: int = 60, rng=None):
    """Bayesian averaging: many Gaussian processes from the prior, weighted by the data.

    This is what the network imitates, for the part of its prior that has no bends. The mean
    and the size of the function are integrated over with wide priors.
    """
    X, y, Xnew, c, s = _standard(X, y, Xnew)
    rng = rng or np.random.default_rng(0)
    z, n = (y - c) / s, len(y)
    h = _draw(X.shape[1], draws, rng)
    size = np.exp(rng.normal(0.1, 0.5, draws)) ** 2
    A = np.vstack([X, Xnew])
    probe = np.random.default_rng(1).uniform(-1, 1, (40, X.shape[1]))
    scale = np.concatenate(
        [
            np.trace(_kernels(_part(h, i), probe, probe), axis1=1, axis2=2) / 40
            for i in _blocks(draws)
        ]
    )
    level = np.empty(draws)
    for i in _blocks(draws):
        K = _kernels(_part(h, i), X, X) * (size[i] / scale[i])[:, None, None]
        K = K + 4.0 + np.eye(n) * (h["noise"][i] ** 2 * size[i] + 1e-6)[:, None, None]
        L = np.linalg.cholesky(K)
        a = np.linalg.solve(L, np.broadcast_to(z[:, None], (len(K), n, 1)))[..., 0]
        level[i] = -0.5 * (a * a).sum(1) - np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
    w = np.exp(level - level.max())
    w /= w.sum()
    top = np.argsort(-w)[:keep]
    g = _part(h, top)
    K = _kernels(g, A, A) * (size[top] / scale[top])[:, None, None] + 4.0
    noise = g["noise"] ** 2 * size[top]
    M, V = np.empty((len(top), len(Xnew))), np.empty((len(top), len(Xnew)))
    for j in range(len(top)):
        Q = K[j]
        M[j], V[j], _ = _posterior(Q[:n, :n], noise[j] + 1e-6, Q[:n, n:], np.diag(Q)[n:], z)
    W = np.broadcast_to(w[top] / w[top].sum(), (len(Xnew), len(top)))
    return tuple(Mixture(W, M.T, np.sqrt(q).T).shifted(c, s) for q in (V, V + noise[:, None]))


def _part(h, i):
    return {k: v[i] for k, v in h.items()}


def _blocks(n, size=250):
    return [np.arange(a, min(n, a + size)) for a in range(0, n, size)]


# --- Response surface ---------------------------------------------------------------------


def _terms(X):
    k = X.shape[1]
    cols = [X[:, j] for j in range(k)]
    cols += [X[:, i] * X[:, j] for i in range(k) for j in range(i + 1, k)]
    cols += [X[:, j] ** 2 for j in range(k)]
    return np.stack(cols, 1)


def quadratic(X, y, Xnew):
    """Second-order polynomial, terms chosen one by one with the corrected Akaike criterion."""
    X, y, Xnew, c, s = _standard(X, y, Xnew)
    z, F, G, n = (y - c) / s, _terms(X), _terms(Xnew), len(y)
    chosen, best = [], np.inf

    def fit(cols):
        A = np.column_stack([np.ones(n), F[:, cols]])
        b, _, rank, _ = np.linalg.lstsq(A, z, rcond=None)
        rss = float(((z - A @ b) ** 2).sum())
        p = rank + 1
        score = n * np.log(rss / n + 1e-9) + 2 * p + 2 * p * (p + 1) / max(n - p - 1, 1e-9)
        return score if rank == A.shape[1] and n - p - 1 > 0 else np.inf, b, rss, A

    best = fit([])[0]
    while True:
        options = [(fit([*chosen, j])[0], j) for j in range(F.shape[1]) if j not in chosen]
        value, j = min(options, default=(np.inf, -1))
        if not value < best - 1e-9:
            break
        best, chosen = value, [*chosen, j]
    _, b, rss, A = fit(chosen)
    B = np.column_stack([np.ones(len(Xnew)), G[:, chosen]])
    noise = max(rss / (n - A.shape[1]), 1e-8)
    var = noise * np.einsum("ij,jk,ik->i", B, np.linalg.inv(A.T @ A), B)
    one, m = np.ones((len(B), 1)), (B @ b)[:, None]
    return tuple(Mixture(one, m, np.sqrt(q)[:, None]).shifted(c, s) for q in (var, var + noise))


SURROGATES = {
    "network": network,
    "gp_average": gp_average,
    "gp_penalised": gp_penalised,
    "gp_likelihood": gp_likelihood,
    "quadratic": quadratic,
}
