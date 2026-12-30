"""The smallest gain that a test period could see, and whether a question is worth a verdict."""

import numpy as np
from scipy.special import nctdtrinc, ndtri, stdtrit

from quantlab.evaluation.comparison import ordinates

ALPHA, POWER = 0.05, 0.8
KNOWN = float(ndtri(1 - ALPHA / 2) + ndtri(POWER))  # standard errors that a gain needs when nobody estimates the noise


def factor(many: int, tests: int = 1) -> float:
    """How much larger a gain has to be than if the noise were known. `tests`: the first step of Holm for so many.

    With the noise estimated from `many` ordinates, a statistic that has a real gain behind follows a noncentral
    Student t. Adding two quantiles of the central one falls short: 1.73 instead of 1.79 with four and twelve tests.
    """
    degrees = 2 * many
    limit = stdtrit(degrees, 1 - ALPHA / tests / 2)
    return float(nctdtrinc(degrees, 1 - POWER, limit)) / KNOWN


def detectable(noise: float, sessions: int, tests: int = 1) -> float:
    """In the unit of `noise`, the long-run deviation of the gain of one date."""
    return factor(ordinates(sessions), tests) * KNOWN * noise / float(np.sqrt(sessions))
