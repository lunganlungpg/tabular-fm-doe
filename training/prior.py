"""The prior: random response functions of the kinds that designed experiments meet.

Given its hyperparameters every function is a Gaussian process, so it is drawn by a Cholesky
factor; some are then bent by a monotone curve. All in jax, for whole batches.
"""

import jax
import jax.numpy as jnp

RUNS, NEW = 30, 24


def hyper(key, k, S):
    """Hyperparameters of S random functions of k factors in [-1, 1]."""
    a = jax.random.split(key, 10)

    def u(i, shape=(S, 1), lo=0.0, hi=1.0):
        return jax.random.uniform(a[i], shape, minval=lo, maxval=hi)

    active = u(0, (S, k)) > u(1, hi=0.6)
    active = active.at[jnp.arange(S), jax.random.randint(a[2], (S,), 0, k)].set(True)
    kind = jax.random.choice(
        a[3], 3, (S,), p=jnp.array([0.45, 0.25, 0.3])
    )  # smooth, quadratic, both
    length = jnp.exp(0.2 + 0.7 * jax.random.normal(a[4], (S, k)))
    size = jnp.exp(0.5 * jax.random.normal(a[5], (S, k)))
    return dict(
        slope=active / length,
        rough=u(6)[:, 0] < 0.5,
        smooth=jnp.select([kind == 0, kind == 1], [1.0, 0.0], u(7, (S,), 0.05, 0.6)),
        poly=jnp.where(kind == 0, 0.0, 1.0),
        main=active * size,
        cross=u(8, (S,), 0.0, 0.8),
        square=u(9, (S,), 0.0, 1.0),
        additive=jax.random.uniform(jax.random.fold_in(key, 1), (S,)) < 0.2,
    )


def kernel(h, X, Z):
    """Covariances of the function values at X (..., a, k) and Z (..., b, k)."""
    e = lambda q: q[..., None, None]  # noqa: E731
    D = (X[..., :, None, :] - Z[..., None, :, :]) * h["slope"][..., None, None, :]
    d2 = D * D
    m52 = lambda q: (1 + jnp.sqrt(5 * q + 1e-12) + 5 * q / 3) * jnp.exp(-jnp.sqrt(5 * q + 1e-12))  # noqa: E731
    r2 = d2.sum(-1)
    joint = jnp.where(e(h["rough"]), m52(r2), jnp.exp(-r2 / 2))
    single = jnp.where(e(h["rough"])[..., None], m52(d2), jnp.exp(-d2 / 2))
    on = (h["slope"] > 0) * 1.0
    alone = (single * on[..., None, None, :]).sum(-1) / jnp.maximum(e(on.sum(-1)), 1)
    smooth = jnp.where(e(h["additive"]), alone, joint)
    P = X[..., :, None, :] * Z[..., None, :, :] * (h["main"] ** 2)[..., None, None, :]
    Q = P * P
    line, sq = P.sum(-1), Q.sum(-1)
    poly = line + e(h["cross"]) ** 2 * (line**2 - sq) / 2 + e(h["square"]) ** 2 * sq
    return e(h["smooth"]) ** 2 * smooth + e(h["poly"]) * poly


def places(key, k, S, count):
    """Settings: spread out, on the levels -1, 0, 1, on two levels, or crowded around a point."""
    a = jax.random.split(key, 5)
    U = jax.random.uniform(a[0], (S, count, k), minval=-1, maxval=1)
    kind = jax.random.choice(a[1], 4, (S,), p=jnp.array([0.45, 0.2, 0.1, 0.25]))[:, None, None]
    centre = jax.random.uniform(a[2], (S, 1, k), minval=-1, maxval=1)
    near = jnp.clip(centre + 0.25 * jax.random.normal(a[3], U.shape), -1, 1)
    crowd = jnp.where(jax.random.uniform(a[4], (S, count, 1)) < 0.4, near, U)
    return jnp.select(
        [kind == 0, kind == 1, kind == 2], [U, jnp.round(1.5 * U), jnp.sign(U)], crowd
    )


def tasks(key, k, S):
    """S data sets: runs X, y with a mask, and new settings with true and observed responses."""
    a = jax.random.split(key, 9)
    h = hyper(a[0], k, S)
    X = places(a[1], k, S, RUNS)
    N = jax.random.uniform(a[2], (S, NEW, k), minval=-1, maxval=1)
    N = N.at[:, NEW // 2 :].set(places(a[3], k, S, NEW - NEW // 2))
    A = jnp.concatenate([X, N], 1)
    C = kernel(h, A, A)
    v = jnp.trace(C, axis1=-2, axis2=-1)[:, None, None] / A.shape[1]
    L = jnp.linalg.cholesky(C / v + 1e-5 * jnp.eye(A.shape[1]))
    f = (L @ jax.random.normal(a[4], (S, A.shape[1], 1)))[..., 0]
    f = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-6)
    bend = jax.random.uniform(a[5], (S, 1), minval=0.3, maxval=1.2)
    way = jax.random.choice(a[6], 4, (S, 1), p=jnp.array([0.7, 0.1, 0.1, 0.1]))
    f = jnp.select(
        [way == 0, way == 1, way == 2],
        [f, jnp.exp(bend * f), -jnp.exp(-bend * f)],
        jnp.tanh(2 * bend * f),
    )
    f = (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-6)
    z = jax.random.normal(a[7], (S, A.shape[1] + 1))
    noise = jnp.exp(jax.random.uniform(a[8], (S, 1), minval=jnp.log(0.01), maxval=jnp.log(1.2)))
    y = f + noise * z[:, 1:]
    n = jax.random.randint(jax.random.fold_in(key, 7), (S,), 4, RUNS + 1)
    mask = jnp.arange(RUNS) < n[:, None]
    c = (y[:, :RUNS] * mask).sum(1, keepdims=True) / n[:, None]
    s = jnp.sqrt((((y[:, :RUNS] - c) ** 2) * mask).sum(1, keepdims=True) / (n[:, None] - 1)) + 1e-3
    return X, (y[:, :RUNS] - c) / s * mask, mask, N, (f[:, RUNS:] - c) / s, (y[:, RUNS:] - c) / s
