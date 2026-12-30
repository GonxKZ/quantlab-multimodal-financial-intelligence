"""Differences of losses whose truth is known."""

from collections.abc import Callable

import numpy as np
import pytest
from scipy.signal import lfilter

from quantlab.contracts.panel import Matrix


@pytest.fixture(scope="session")
def equal_models() -> Callable[..., Matrix]:
    """[times, sessions] differences of QLIKE between two forecasts that are equally good.

    Each one has a level of its own that is wrong and comes back slowly: with a persistence of 0.98, half of it stays
    after 34 sessions. It is the generator of the study that chose the test, seeds included, so its numbers come back.
    """

    def build(times: int, sessions: int, persistence: float) -> Matrix:
        rng = np.random.default_rng([int(100 * persistence), 1, sessions])
        warm = 300
        length = sessions + 1 + warm
        log = np.zeros((length, times))
        news = rng.standard_normal((length, times)) * 0.5
        week, month = log[17:22].sum(0), log[:22].sum(0)
        for t in range(22, length):
            log[t] = 0.35 * log[t - 1] + 0.07 * week + (0.25 / 22) * month + news[t]
            week, month = week + log[t] - log[t - 5], month + log[t] - log[t - 22]

        def wrong_level() -> Matrix:
            shocks = rng.standard_normal((sessions, times))
            shocks[0] *= 0.25
            shocks[1:] *= 0.25 * np.sqrt(1 - persistence**2)
            return np.asarray(lfilter([1.0], [1.0, -persistence], shocks, axis=0), np.float64)

        one, other = wrong_level(), wrong_level()
        said = 0.9 * log[warm : warm + sessions]
        came = np.exp(log[warm + 1 : warm + 1 + sessions])
        return ((came * np.exp(-said - one) + one) - (came * np.exp(-said - other) + other)).T

    return build
