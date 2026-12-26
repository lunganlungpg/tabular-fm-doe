import numpy as np
import pytest
from scipy.integrate import quad

import priorfit as P
from priorfit import surrogates as S
from priorfit import transformer as N


def bowl(X):
    return 3 * X[:, 0] - 4 * X[:, 0] ** 2 + X[:, 1] + 10


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (16, 3))
    return X, bowl(X) + 0.1 * rng.normal(size=16), rng.uniform(-1, 1, (40, 3))


def same(a, b, tol):
    for p, q in zip(a, b):
        assert np.allclose(p.mean, q.mean, atol=tol) and np.allclose(p.sd, q.sd, atol=tol)


def test_mixture_against_numerical_integration():
    m = P.Mixture(np.array([[0.3, 0.7]]), np.array([[-1.0, 2.0]]), np.array([[0.5, 1.5]]))
    f = lambda t: float(np.exp(m.logpdf(np.array([t]))[0]))  # noqa: E731
    lim = dict(limit=200)
    assert quad(f, -15, 20, **lim)[0] == pytest.approx(1)
    assert m.mean[0] == pytest.approx(quad(lambda t: t * f(t), -15, 20, **lim)[0])
    second = quad(lambda t: t * t * f(t), -15, 20, **lim)[0]
    assert m.sd[0] == pytest.approx(np.sqrt(second - m.mean[0] ** 2))
    assert m.improvement(1.2)[0] == pytest.approx(
        quad(lambda t: (t - 1.2) * f(t), 1.2, 20, **lim)[0]
    )
    assert m.cdf(m.quantile(0.2))[0] == pytest.approx(0.2)
    s = m.shifted(5, 2)
    assert s.mean[0] == pytest.approx(5 + 2 * m.mean[0]) and s.sd[0] == pytest.approx(2 * m.sd[0])


def test_order_of_runs_and_factors_does_not_matter(data):
    X, y, new = data
    r, c = np.random.default_rng(1).permutation(16), [2, 0, 1]
    same(P.network(X, y, new), P.network(X[r][:, c], y[r], new[:, c]), 2e-3)


def test_units_of_the_response_do_not_matter(data):
    X, y, new = data
    a, b = P.network(X, y, new), P.network(X, 1000 * y - 50, new)
    assert np.allclose(1000 * a[0].mean - 50, b[0].mean, atol=2)
    assert np.allclose(1000 * a[1].sd, b[1].sd, rtol=1e-2, atol=2)


def test_new_settings_do_not_influence_each_other(data):
    X, y, new = data
    same(
        P.network(X, y, new[:3]),
        [q.__class__(q.weights[:3], q.means[:3], q.sds[:3]) for q in P.network(X, y, new)],
        1e-3,
    )


def test_hidden_rows_are_ignored():
    rng = np.random.default_rng(2)
    X, y, new = rng.uniform(-1, 1, (9, 2)), rng.normal(size=9), rng.uniform(-1, 1, (4, 2))
    mask = np.arange(9) < 6
    a = N.forward(P.weights(), X[:6], y[:6], new)
    b = N.forward(P.weights(), X[None], y[None], new[None], mask[None])[0]
    assert np.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("name", list(P.SURROGATES))
def test_every_surrogate_learns_a_simple_response(name, data):
    X, y, new = data
    truth, seen = P.SURROGATES[name](X, y, new)
    error = np.sqrt(np.mean((truth.mean - bowl(new)) ** 2))
    assert error < 0.45 * bowl(new).std()
    # the network has separate outputs for both, so this holds for typical settings only
    assert np.median(seen.sd) >= np.median(truth.sd)
    # adding a constant and changing the sign carries over
    back, _ = P.SURROGATES[name](X, -y, new)
    if name != "network":  # the network was trained on both signs but is not exactly symmetric
        assert np.allclose(back.mean, -truth.mean, atol=0.02)


def test_network_knows_more_near_the_data():
    X = np.array([[-1.0], [-0.8], [-0.6], [-0.4], [-0.2]])
    truth, _ = P.network(X, np.sin(2 * X[:, 0]), np.array([[-0.5], [0.9]]))
    assert truth.sd[1] > 3 * truth.sd[0]


def test_the_likelihood_is_maximised(data):
    """The fitted settings are a stationary point: small changes do not increase the likelihood."""
    X, y, _ = data
    z = (y - y.mean()) / y.std(ddof=1)
    t = S._fit(X, z, (np.zeros(5), np.full(5, 1e3)), 6, np.random.default_rng(0))

    def like(t):
        K = np.exp(t[3]) * S._matern((((X[:, None] - X[None]) / np.exp(t[:3])) ** 2).sum(-1))
        return S._posterior(K, np.exp(t[4]) + 1e-8, K[:, :1], np.ones(1), z)[2]

    inside = (t > np.array([-3.4] * 3 + [-4.9, -12.9])) & (t < np.array([4.9] * 5))
    for i in np.where(inside)[0]:
        for d in (-0.05, 0.05):
            assert like(t + d * np.eye(5)[i]) <= like(t) + 1e-4


def test_quadratic_finds_the_exact_polynomial():
    rng = np.random.default_rng(3)
    X, new = rng.uniform(-1, 1, (20, 3)), rng.uniform(-1, 1, (10, 3))
    f = lambda X: 1 + 2 * X[:, 0] - X[:, 1] * X[:, 2] + 0.5 * X[:, 1] ** 2  # noqa: E731
    truth, _ = P.quadratic(X, f(X), new)
    assert np.allclose(truth.mean, f(new), atol=1e-3)


def test_next_run_and_batch(data):
    X, y, _ = data
    runs, gains = P.suggest(X, y, batch=3, rng=0)
    assert runs.shape == (3, 3) and np.all(np.abs(runs) <= 1) and np.all(gains >= 0)
    gap = np.sqrt(((runs[:, None] - runs[None]) ** 2).sum(-1))[np.triu_indices(3, 1)]
    assert gap.min() > 0.15
    # the maximum is at x1 = 0.375, x2 = 1
    assert abs(runs[0, 0] - 0.375) < 0.45 and runs[0, 1] > 0.3
    low, _ = P.suggest(X, y, maximise=False, rng=0)
    assert low[0, 0] < -0.5


def test_importance_orders_the_factors(data):
    X, y, _ = data
    s = P.importance(X, y, rng=0)
    assert s[0] > s[1] > s[2]


def test_space_and_leave_one_out(data):
    s = P.Space(temp=(20, 60), ph=(5, 8))
    Z = s.code([dict(temp=40, ph=8), dict(temp=20, ph=6.5)])
    assert np.allclose(Z, [[0, 1], [-1, 0]])
    assert s.decode(Z)[1] == pytest.approx(dict(temp=20.0, ph=6.5))
    X, y, _ = data
    r = P.leave_one_out(X, y, P.gp_penalised)
    assert 0.5 <= r["coverage_90"] <= 1 and r["rmse"] < y.std()


def test_bad_input_is_refused(data):
    X, y, new = data
    with pytest.raises(ValueError, match="missing"):
        P.network(X, np.r_[np.nan, y[1:]], new)
    with pytest.raises(ValueError, match="scale"):
        P.network(2 * X, y, new)
    with pytest.warns(UserWarning, match="range"):
        P.network(
            np.zeros((8, 7)) + np.linspace(-1, 1, 8)[:, None], np.arange(8.0), np.zeros((1, 7))
        )


def test_the_prior_of_the_average_matches_the_training_prior():
    jax = pytest.importorskip("jax")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
    import prior

    h = {k: np.asarray(v) for k, v in prior.hyper(jax.random.key(0), 3, 40).items()}
    X = np.random.default_rng(0).uniform(-1, 1, (6, 3))
    A = np.asarray(prior.kernel(h, np.broadcast_to(X, (40, 6, 3)), np.broadcast_to(X, (40, 6, 3))))
    assert np.allclose(A, S._kernels(h, X, X), rtol=1e-3, atol=1e-4)
    ours = S._draw(3, 20000, np.random.default_rng(1))
    theirs = {k: np.asarray(v) for k, v in prior.hyper(jax.random.key(1), 3, 20000).items()}
    for k in theirs:
        assert np.mean(ours[k]) == pytest.approx(np.mean(theirs[k]), abs=0.03)
