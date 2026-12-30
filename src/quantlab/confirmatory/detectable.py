"""The smallest gain that a test period could see, and whether a question is worth a verdict."""

import numpy as np
from scipy.special import ndtri, stdtrit

from quantlab.evaluation.comparison import ordinates

ALPHA, POWER = 0.05, 0.8


def factor(many: int, tests: int = 1) -> float:
    """How much larger a gain has to be than if the noise were known. `tests`: the first step of Holm for so many."""
    degrees = 2 * many
    asked = stdtrit(degrees, 1 - ALPHA / tests / 2) + stdtrit(degrees, POWER)
    return float(asked / (ndtri(1 - ALPHA / 2) + ndtri(POWER)))


def detectable(noise: float, sessions: int, tests: int = 1) -> float:
    """In the unit of `noise`, the long-run deviation of the gain of one date.

    It adds two quantiles of the Student t, the usual approximation. The exact chance of seeing a gain of this size is
    some points below `POWER`: `docs/metodo/evaluacion.md` gives it.
    """
    normal = float(ndtri(1 - ALPHA / 2) + ndtri(POWER))
    return factor(ordinates(sessions), tests) * normal * noise / float(np.sqrt(sessions))
