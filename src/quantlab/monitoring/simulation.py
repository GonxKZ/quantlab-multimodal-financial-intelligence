"""How long the detector takes with a known fault. Whoever changes a threshold looks here before."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm

from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.panel import Matrix
from quantlab.monitoring.calibration import Detector, places


def delays(
    horizons: Sequence[int],
    threshold: float,
    *,
    series: int,
    sessions: int,
    seed: int,
    width: float = 1.0,
    shift: float = 0.0,
    before: int = 0,
) -> Matrix:
    """[S] sessions from the fault to the alarm in each invented series, infinite in the ones without an alarm.

    The daily returns are independent normals. The model knows them for `before` sessions and then believes that their
    deviation is `width` times the real one, or does not see that they rise `shift` deviations a day. A series with an
    alarm before the fault does not count and is NaN.
    """
    daily = np.random.default_rng(seed).standard_normal((before + sessions, series))
    daily[before:] += shift
    path = np.concatenate([np.zeros((1, series)), daily.cumsum(0)])
    quantiles = np.asarray(norm.ppf(LEVELS))
    detectors = {horizon: Detector(horizon, series) for horizon in horizons}
    found = np.full(series, np.inf)
    for now in range(1, before + sessions + 1):
        for horizon, detector in detectors.items():
            if (origin := now - horizon) >= 0:
                believed = np.sqrt(horizon) * (width if origin >= before else 1.0)
                detector.see(places(path[now] - path[origin], np.tile(believed * quantiles, (series, 1))))
        rings = np.max([detector.alone for detector in detectors.values()], 0) >= threshold
        found = np.where(np.isinf(found) & rings, now, found)
    return np.where(found <= before, np.nan, found - before)
