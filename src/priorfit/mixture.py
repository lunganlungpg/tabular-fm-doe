"""Predictive distributions as mixtures of normal distributions."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, ndtr


@dataclass
class Mixture:
    """weights, means, sds: (..., parts). One mixture for every new setting."""

    weights: np.ndarray
    means: np.ndarray
    sds: np.ndarray

    def shifted(self, centre: float, scale: float) -> "Mixture":
        return Mixture(self.weights, centre + scale * self.means, abs(scale) * self.sds)

    @property
    def mean(self) -> np.ndarray:
        return (self.weights * self.means).sum(-1)

    @property
    def sd(self) -> np.ndarray:
        second = (self.weights * (self.means**2 + self.sds**2)).sum(-1)
        return np.sqrt(np.maximum(second - self.mean**2, 0))

    def logpdf(self, y) -> np.ndarray:
        z = (np.asarray(y, float)[..., None] - self.means) / self.sds
        return logsumexp(-z * z / 2 - np.log(self.sds) - 0.5 * np.log(2 * np.pi), -1, self.weights)

    def cdf(self, y) -> np.ndarray:
        z = (np.asarray(y, float)[..., None] - self.means) / self.sds
        return (self.weights * ndtr(z)).sum(-1)

    def quantile(self, q: float) -> np.ndarray:
        """By bisection between the outermost components."""
        lo, hi = (self.means - 9 * self.sds).min(-1), (self.means + 9 * self.sds).max(-1)
        for _ in range(60):
            mid = (lo + hi) / 2
            below = self.cdf(mid) < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return (lo + hi) / 2

    def improvement(self, best: float) -> np.ndarray:
        """Expected amount by which the response exceeds `best`."""
        z = (self.means - best) / self.sds
        part = (self.means - best) * ndtr(z) + self.sds * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        return (self.weights * part).sum(-1)
