"""How long the detector takes with a known fault. Whoever changes a threshold looks here before."""

from collections.abc import Sequence
from typing import Final

import numpy as np
from scipy.stats import norm

from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Matrix
from quantlab.monitoring.calibration import Detector, places

YEAR: Final = 252
FAULTS: Final = (  # what breaks, and with which width and shift
    ("nothing", 1.0, 0.0),
    ("the volatility is 30 % short", 0.7, 0.0),
    ("the volatility is 15 % short", 0.85, 0.0),
    ("the volatility is 30 % long", 1.3, 0.0),
    ("the returns rise a quarter of a deviation a day", 1.0, 0.25),
)


class Delay(Strict):
    """What happens in invented series of one asset where something breaks after a year of good service."""

    fault: str
    in_a_year: float  # share of the series with an alarm within a year of the fault; with none, they are false
    in_four: float
    median: float | None  # sessions until the alarm; None when half of the series had none in four years
    ninety: float | None  # what nine out of ten do not pass


def table(horizons: Sequence[int], threshold: float, series: int = 500, seed: int = 0) -> tuple[Delay, ...]:
    """How long these thresholds take with each known fault."""
    found: list[Delay] = []
    for fault, width, shift in FAULTS:
        waits = delays(
            horizons, threshold, series=series, sessions=4 * YEAR, seed=seed, width=width, shift=shift, before=YEAR
        )
        waits = waits[~np.isnan(waits)]
        half, most = (float(np.quantile(waits, share, method="higher")) for share in (0.5, 0.9))
        found.append(
            Delay(
                fault=fault,
                in_a_year=float((waits <= YEAR).mean()),
                in_four=float(np.isfinite(waits).mean()),
                median=half if np.isfinite(half) else None,
                ninety=most if np.isfinite(most) else None,
            )
        )
    return tuple(found)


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
