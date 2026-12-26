"""priorfit: a pre-trained in-context surrogate for experiments with few runs."""

from .doe import Space, candidates, importance, leave_one_out, suggest, tabpfn
from .mixture import Mixture
from .surrogates import (
    SURROGATES,
    gp_average,
    gp_likelihood,
    gp_penalised,
    network,
    quadratic,
    weights,
)

__all__ = [
    "SURROGATES",
    "Mixture",
    "Space",
    "candidates",
    "gp_average",
    "gp_likelihood",
    "gp_penalised",
    "importance",
    "leave_one_out",
    "network",
    "quadratic",
    "suggest",
    "tabpfn",
    "weights",
]
__version__ = "0.1.0"
