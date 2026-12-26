"""The network: a small transformer over the cells of a table.

Every cell (run, factor) and every response is a token. Attention runs first between the cells
of one run, then between the runs of one column, where only finished runs may be looked at.
So the prediction does not depend on the order of the runs or of the factors, and one set of
weights serves tables with any number of factors. `xp` is numpy or jax.numpy.
"""

import numpy as np

WIDTH, HEADS, LAYERS, PARTS = 64, 4, 5, 4  # PARTS: normal components of the predictive mixture
GROW = 2  # width of the hidden layer / WIDTH


def shapes() -> dict[str, tuple[int, ...]]:
    d = WIDTH
    out = {"cell": (3, d), "answer": (4, d), "open": (3, d), "head": (d, 6 * PARTS), "last": (d,)}
    for i in range(LAYERS):
        out |= {f"{i}.{a}.{m}": (d, d) for a in ("cells", "runs") for m in "qkvo"}
        out |= {f"{i}.{a}.norm": (d,) for a in ("cells", "runs", "mlp")}
        out |= {f"{i}.mlp.a": (d, GROW * d), f"{i}.mlp.b": (GROW * d, d), f"{i}.mlp.c": (GROW * d,)}
    return out


def _norm(x, scale, xp):
    return x * scale / xp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def _attend(q, k, v, o, x, memory, mask, xp):
    """x: (..., a, d) looks at memory: (..., b, d); mask: (..., 1, 1, b) is False for hidden rows."""
    h = WIDTH // HEADS
    split = lambda z: xp.swapaxes(z.reshape(*z.shape[:-1], HEADS, h), -2, -3)  # noqa: E731
    Q, K, V = split(x @ q), split(memory @ k), split(memory @ v)
    s = Q @ xp.swapaxes(K, -1, -2) / h**0.5
    if mask is not None:
        s = xp.where(mask, s, -1e9)
    s = s - s.max(-1, keepdims=True)
    w = xp.exp(s)
    out = xp.swapaxes((w / w.sum(-1, keepdims=True)) @ V, -2, -3)
    return out.reshape(*x.shape) @ o


def forward(p, X, y, Xnew, mask=None, xp=np):
    """X (..., n, k), y (..., n) standardised, Xnew (..., m, k), mask (..., n): run exists.

    Returns raw outputs (..., m, 6 * PARTS): weights, means and log sds of two mixtures, the
    first for the true response, the second for a new observation.
    """
    n, k = X.shape[-2:]
    count = xp.full(y.shape[:-1], float(n)) if mask is None else mask.sum(-1) * 1.0
    size = xp.log(count)[..., None] / 3
    Z = xp.concatenate([X, Xnew], -2)
    cells = xp.stack([Z, Z * Z, xp.ones_like(Z)], -1) @ p["cell"]
    one = xp.ones_like(y)
    known = xp.stack([y, one, size * one, one * k / 6], -1) @ p["answer"]
    blank = xp.ones_like(Xnew[..., 0])
    unknown = xp.stack([blank, size * blank, blank * k / 6], -1) @ p["open"]
    t = xp.concatenate([cells, xp.concatenate([known, unknown], -2)[..., None, :]], -2)
    see = None if mask is None else mask[..., None, None, None, :]
    for i in range(LAYERS):
        g = lambda a: [p[f"{i}.{a}.{m}"] for m in "qkvo"]  # noqa: B023, E731
        z = _norm(t, p[f"{i}.cells.norm"], xp)
        t = t + _attend(*g("cells"), z, z, None, xp)
        z = xp.swapaxes(_norm(t, p[f"{i}.runs.norm"], xp), -2, -3)
        t = t + xp.swapaxes(_attend(*g("runs"), z, z[..., :n, :], see, xp), -2, -3)
        z = _norm(t, p[f"{i}.mlp.norm"], xp)
        a = z @ p[f"{i}.mlp.a"] + p[f"{i}.mlp.c"]
        t = t + xp.maximum(a, 0) @ p[f"{i}.mlp.b"]
    return _norm(t[..., n:, -1, :], p["last"], xp) @ p["head"]


def mixtures(raw, xp=np):
    """Raw outputs to (weights, means, sds) for the true response and for an observation."""
    out = []
    for h in (0, 1):
        r = raw[..., 3 * PARTS * h : 3 * PARTS * (h + 1)]
        a, m, s = r[..., :PARTS], r[..., PARTS : 2 * PARTS], r[..., 2 * PARTS :]
        w = xp.exp(a - a.max(-1, keepdims=True))
        out.append((w / w.sum(-1, keepdims=True), m, xp.exp(xp.clip(s, -5, 3))))
    return out
