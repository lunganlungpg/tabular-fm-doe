"""Train the network on random functions. About 90 minutes on two processor cores.

python training/train.py --steps 20000   writes src/priorfit/weights.npz
"""

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training")]

from prior import tasks  # noqa: E402

from priorfit import transformer as N  # noqa: E402


def start(key):
    out = {}
    for i, (name, s) in enumerate(N.shapes().items()):
        k = jax.random.fold_in(key, i)
        if name.endswith(("norm", "last")):
            out[name] = jnp.ones(s)
        elif name.endswith("mlp.c"):
            out[name] = jnp.zeros(s)
        else:
            small = 0.3 if name.endswith((".o", "mlp.b", "head")) else 1.0
            out[name] = small * jax.random.normal(k, s) / s[0] ** 0.5
    return out


def loss(p, batch):
    X, y, mask, new, f, t = batch
    total = 0.0
    for (w, m, s), goal in zip(N.mixtures(N.forward(p, X, y, new, mask, jnp), jnp), (f, t)):
        z = (goal[..., None] - m) / s
        lp = jnp.log(w + 1e-12) - z * z / 2 - jnp.log(s) - 0.9189385
        total = total - jnp.maximum(jax.nn.logsumexp(lp, -1), -8).mean() / 2
    return total


@partial(jax.jit, static_argnums=(4, 5))
def step(p, m, v, i, k, batch, key, rate):
    value, g = jax.value_and_grad(loss)(p, tasks(key, k, batch))
    norm = jnp.sqrt(sum((x * x).sum() for x in g.values()))
    g = {n: x * jnp.minimum(1, 1 / norm) for n, x in g.items()}
    m = {n: 0.9 * m[n] + 0.1 * g[n] for n in p}
    v = {n: 0.999 * v[n] + 0.001 * g[n] ** 2 for n in p}
    a, b = 1 - 0.9**i, 1 - 0.999**i
    p = {n: p[n] - rate * (m[n] / a) / (jnp.sqrt(v[n] / b) + 1e-8) for n in p}
    return p, m, v, value


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=20000)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--rate", type=float, default=1.5e-3)
    a.add_argument("--out", default=str(ROOT / "src/priorfit/weights.npz"))
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    key = jax.random.key(a.seed)
    p = start(jax.random.fold_in(key, 1))
    print(sum(x.size for x in p.values()), "weights", flush=True)
    m = {n: jnp.zeros_like(x) for n, x in p.items()}
    v, mean = dict(m), dict(p)
    rng, begin, recent = np.random.default_rng(a.seed), time.time(), []
    for i in range(1, a.steps + 1):
        rate = a.rate * min(1, i / 500) * (0.5 + 0.5 * np.cos(np.pi * i / a.steps)) + 1e-6
        k = int(rng.integers(1, 7))
        p, m, v, value = step(p, m, v, i, k, a.batch, jax.random.fold_in(key, 1000 + i), rate)
        mean = {n: 0.998 * mean[n] + 0.002 * p[n] for n in p}
        recent.append(float(value))
        if i % 250 == 0:
            print(i, round(np.mean(recent[-250:]), 4), round(time.time() - begin), "s", flush=True)
        if i % 2000 == 0 or i == a.steps:
            np.savez_compressed(a.out, **{n: np.asarray(x, np.float16) for n, x in mean.items()})


if __name__ == "__main__":
    main()
