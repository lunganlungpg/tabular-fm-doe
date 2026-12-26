"""Worked examples. `python examples/run.py` rewrites results/ and assets/ (about 15 minutes).

--quick runs small versions and does not touch the stored files.
"""

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import figstyle as fs
import numpy as np
from scipy.stats import qmc

import priorfit as P

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

RUNS = (6, 12) if QUICK else (6, 10, 15, 20, 30)


# --- Published test functions on [-1, 1]^k --------------------------------------------------


def _to(x, lo, hi):
    return lo + (x + 1) / 2 * (hi - lo)


def branin(X):
    a, b = _to(X[:, 0], -5, 10), _to(X[:, 1], 0, 15)
    return (
        (b - 5.1 / (4 * np.pi**2) * a**2 + 5 / np.pi * a - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a)
        + 10
    )


def camel(X):
    a, b = 2 * X[:, 0], X[:, 1]
    return (4 - 2.1 * a**2 + a**4 / 3) * a**2 + a * b + (4 * b**2 - 4) * b**2


def ishigami(X):
    a, b, c = (np.pi * X).T
    return np.sin(a) + 7 * np.sin(b) ** 2 + 0.1 * c**4 * np.sin(a)


H = dict(
    a=np.array([1, 1.2, 3, 3.2]),
    A3=np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]]),
    P3=1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]]),
    A6=np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]]),
    P6=1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                        [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]]),
)  # fmt: skip


def hartmann(X):
    k = X.shape[1]
    d = ((X + 1) / 2)[:, None] - H[f"P{k}"]
    return -(H["a"] * np.exp(-(H[f"A{k}"] * d**2).sum(-1))).sum(-1)


def circuit(X):
    """Midpoint voltage of an output transformerless circuit (Ben-Ari and Steinberg 2007)."""
    lo, hi = np.array([50, 25, 0.5, 1.2, 0.25, 50]), np.array([150, 70, 3, 2.5, 1.2, 300])
    b1, b2, f, c1, c2, beta = _to(X, lo, hi).T
    v, q = 12 * b2 / (b1 + b2), beta * (c2 + 9)
    return ((v + 0.74) * q + 11.35 * f) / (q + f) + 0.74 * f * q / ((q + f) * c1)


TESTS = {
    "Branin": (branin, 2), "Camel": (camel, 2), "Ishigami": (ishigami, 3),
    "Hartmann 3": (hartmann, 3), "Circuit": (circuit, 6), "Hartmann 6": (hartmann, 6),
}  # fmt: skip


def hypercube(n, k, rng):
    return 2 * qmc.LatinHypercube(k, rng=rng).random(n) - 1


# --- 1. Accuracy ----------------------------------------------------------------------------


def one_test(job):
    name, n, rep = job
    f, k = TESTS[name]
    rng = np.random.default_rng([rep, n, list(TESTS).index(name)])
    grid = np.random.default_rng(99).uniform(-1, 1, (2000, k))
    c, s = f(grid).mean(), f(grid).std()
    X, new = hypercube(n, k, rng), rng.uniform(-1, 1, (200, k))
    y = (f(X) - c) / s + 0.1 * rng.normal(size=n)
    true = (f(new) - c) / s
    seen = true + 0.1 * rng.normal(size=200)
    out = []
    for m, surrogate in P.SURROGATES.items():
        t = time.perf_counter()
        a, b = surrogate(X, y, new)
        t = time.perf_counter() - t
        inside = (b.quantile(0.05) < seen) & (seen < b.quantile(0.95))
        out.append(dict(function=name, runs=n, method=m, rmse=np.sqrt(np.mean((a.mean - true) ** 2)),
                        log_density=np.maximum(b.logpdf(seen), -50).mean(), coverage_90=inside.mean(), seconds=t))  # fmt: skip
    return out


def summary(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        pick = lambda q: np.array([r[q] for r in rs])  # noqa: B023, E731
        out.append(dict(zip(keys, g)) | dict(rmse=float(pick("rmse").mean()), log_density=float(pick("log_density").mean()),
                   log_density_median=float(np.median(pick("log_density"))), coverage_90=float(pick("coverage_90").mean()),
                   milliseconds=float(1000 * np.median(pick("seconds")))))  # fmt: skip
    return out


# --- 2. Finding the best setting --------------------------------------------------------------


def one_search(job):
    name, method, rep, steps = job
    f, k = TESTS[name]
    rng = np.random.default_rng([rep, 5, list(TESTS).index(name)])
    grid = 2 * qmc.Sobol(k, seed=1).random(4096) - 1
    s, low = f(grid).std(), BEST[name]
    n0 = k + 3
    X = hypercube(n0, k, rng)
    y = f(X) / s + 0.1 * rng.normal(size=n0)
    regret = [f(X).min() / s - low / s]
    for _ in range(steps):
        if method == "random":
            x = rng.uniform(-1, 1, (1, k))
        else:
            x, _ = P.suggest(X, y, maximise=False, surrogate=P.SURROGATES[method], rng=rng)
        X, y = np.vstack([X, x]), np.append(y, f(x) / s + 0.1 * rng.normal())
        regret.append(f(X).min() / s - low / s)
    return name, method, regret


BEST = {"Branin": 0.397887, "Camel": -1.031628, "Hartmann 3": -3.86278, "Hartmann 6": -3.32237}


# --- 3. Which factors matter? -----------------------------------------------------------------


def one_screen(job):
    """Six factors, two or three of them active, with an interaction and a curved effect."""
    n, rep = job
    rng = np.random.default_rng([rep, n, 77])
    active = rng.permutation(6)[: rng.integers(2, 4)]
    b = rng.choice([-1, 1], len(active)) * rng.uniform(0.5, 1.5, len(active))

    def f(X):
        A = X[:, active]
        return A @ b + rng_c * A[:, 0] * A[:, 1] + rng_q * A[:, 0] ** 2

    rng_c, rng_q = rng.normal(0, 1, 2)
    X = hypercube(n, 6, rng)
    y = f(X) + 0.3 * rng.normal(size=n)
    out = {}
    for m in ("network", "gp_penalised", "gp_likelihood", "quadratic"):
        v = P.importance(X, y, P.SURROGATES[m], size=128, rng=0)
        on, off = v[active], np.delete(v, active)
        out[m] = float(np.mean((on[:, None] > off) + 0.5 * (on[:, None] == off)))
    return n, out


def main():
    warnings.filterwarnings("ignore", message="outside the range")
    reps = 2 if QUICK else 20
    with ProcessPoolExecutor(2) as pool:
        jobs = [
            (f, n, r)
            for f in (list(TESTS)[:2] if QUICK else TESTS)
            for n in RUNS
            for r in range(reps)
        ]
        rows = [r for q in pool.map(one_test, jobs, chunksize=4) for r in q]
        by_runs, by_function = (
            summary(rows, ("runs", "method")),
            summary(rows, ("function", "method")),
        )
        fs.table("accuracy", by_runs, 4)
        fs.table("accuracy_by_function", by_function, 4)

        steps, reps = (2, 2) if QUICK else (15, 20)
        methods = ("network", "gp_penalised", "gp_likelihood", "random")
        names = list(BEST)[:1] if QUICK else list(BEST)
        jobs = [(f, m, r, steps) for f in names for m in methods for r in range(reps)]
        found = {}
        for f, m, g in pool.map(one_search, jobs, chunksize=2):
            found.setdefault((f, m), []).append(g)
        search = [dict(function=f, method=m, start=float(np.median(np.array(g)[:, 0])), after_5=float(np.median(np.array(g)[:, min(5, steps)])),
                       after_10=float(np.median(np.array(g)[:, min(10, steps)])), after_15=float(np.median(np.array(g)[:, -1]))) for (f, m), g in found.items()]  # fmt: skip
        fs.table("search", search, 3)

        screens = {}
        for n, r in pool.map(
            one_screen,
            [
                (n, r)
                for n in ((10,) if QUICK else (8, 10, 12, 16, 24))
                for r in range(4 if QUICK else 150)
            ],
            chunksize=5,
        ):
            for m, v in r.items():
                screens.setdefault((n, m), []).append(v)
        fs.table(
            "screening",
            [
                dict(runs=n, method=m, right_order=float(np.mean(v)))
                for (n, m), v in screens.items()
            ],
            3,
        )
    if not QUICK:
        draw(by_runs)


def draw(by_runs):
    color = {
        "network": fs.BLUE,
        "gp_average": fs.GREEN,
        "gp_penalised": fs.ORANGE,
        "gp_likelihood": fs.GREY,
        "quadratic": "#8a63b5",
    }
    label = {"network": "network", "gp_average": "averaged processes", "gp_penalised": "process, mild priors",
             "gp_likelihood": "process, max. likelihood", "quadratic": "quadratic model"}  # fmt: skip
    fig, ax = fs.plt.subplots(1, 3, figsize=(12.5, 3.9))
    x = np.linspace(-1, 1, 201)
    X = np.array([-0.9, -0.35, 0.2, 0.75])
    y = np.array([1.1, 1.75, 2.5, 3.05])
    for m in ("gp_likelihood", "network"):
        t, _ = P.SURROGATES[m](X[:, None], y, x[:, None])
        ax[0].plot(x, t.mean, color=color[m], label=label[m])
        ax[0].fill_between(x, t.quantile(0.05), t.quantile(0.95), color=color[m], alpha=0.18, lw=0)
    ax[0].plot(X, y, "o", color="#191919", ms=6)
    ax[0].set(xlabel="factor, coded", ylabel="response", title="Four runs: mean and 90 % band")
    ax[0].legend(fontsize=8, loc="lower right")
    for m in label:
        r = [q for q in by_runs if q["method"] == m]
        n = [q["runs"] for q in r]
        ax[1].plot(
            n, [max(q["log_density"], -4.2) for q in r], "o-", color=color[m], label=label[m], ms=5
        )
        ax[2].plot(n, [100 * q["coverage_90"] for q in r], "o-", color=color[m], ms=5)
    ax[1].set(
        xlabel="runs", ylabel="mean log density", title="Six test functions", ylim=(-4.2, 0.6)
    )
    for r in by_runs:
        if r["log_density"] < -4.2:
            ax[1].text(
                r["runs"] + 0.4, -4.1, f"{r['log_density']:.1f}", fontsize=8, color="#191919"
            )
    ax[1].legend(fontsize=7.5, loc="lower right")
    ax[2].axhline(90, color="#191919", lw=1, ls=":")
    ax[2].set(xlabel="runs", ylabel="% inside the 90 % band", title="Coverage", ylim=(40, 100))
    fs.save(fig, "surrogates")


if __name__ == "__main__":
    main()
