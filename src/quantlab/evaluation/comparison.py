"""Whether two methods differ, on one series: the mean over assets of a difference of losses, date by date.

Assets move together, so a date counts once however many there are. The series depends on its own past, because
volatility comes in spells and horizons overlap, and a level that is wrong for weeks makes the usual test of Diebold
and Mariano see a winner in half of the comparisons between equals. The one that decides here takes the noise from the
slowest part of the series.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.special import stdtr, stdtrit

from quantlab.contracts.panel import Matrix

# Giacomini and Rossi (2010), table 1: two-sided limits at 5 %, by the share of the dates that each window has
LIMITS: Final = {0.1: 3.393, 0.2: 3.179, 0.3: 3.012, 0.4: 2.890, 0.5: 2.779}


@dataclass(frozen=True, slots=True)
class Comparison:
    """A mean, or a coefficient, and what is not known about it. Negative: the candidate loses less."""

    mean: float
    noise: float  # long-run deviation of the series: the error of the mean is this over the root of the dates
    sessions: int
    degrees: float  # of the Student t that the statistic is compared with

    @property
    def statistic(self) -> float:
        if self.mean == 0 == self.noise:
            return 0.0  # the same forecast twice
        with np.errstate(divide="ignore"):
            return float(np.sqrt(self.sessions) * np.float64(self.mean) / self.noise)

    @property
    def p(self) -> float:
        """Of a difference this large to either side when there is none."""
        return float(2 * stdtr(self.degrees, -abs(self.statistic)))

    @property
    def p_better(self) -> float:
        """Of an advantage of the candidate this large when it has none."""
        return float(stdtr(self.degrees, self.statistic))

    def interval(self, level: float) -> tuple[float, float]:
        reach = float(stdtrit(self.degrees, (1 + level) / 2)) * self.noise / np.sqrt(max(self.sessions, 1))
        return self.mean - reach, self.mean + reach


def ordinates(sessions: int) -> int:
    """How much of the periodogram is used: the fourth root of the dates.

    The article uses the third one, which gives twice the false alarms with a bias that lasts weeks.
    """
    many = 1
    while (many + 1) ** 4 <= sessions:
        many += 1
    return many


def coroneo_iacone(series: Matrix, many: int | None = None) -> Comparison:
    """Coroneo and Iacone (2020), https://eprints.whiterose.ac.uk/155897/15/jae.2756.pdf, with fixed smoothing."""
    sessions = len(series)
    many = ordinates(sessions) if many is None else many
    mean = float(series.mean()) if sessions else np.nan
    return Comparison(mean, _long_run(series, many), sessions, 2 * many)


def _long_run(series: Matrix, many: int) -> float:
    """Square root of two pi times the mean of the first ordinates of the periodogram."""
    if len(series) <= 2 * many:
        return np.nan
    power = np.abs(np.fft.rfft(series - series.mean())) ** 2 / len(series)
    return float(np.sqrt(power[1 : many + 1].mean()))


def diebold_mariano(series: Matrix, horizon: int) -> Comparison:
    """With the correction of Harvey, Leybourne and Newbold (1997). Its variance may be negative: then, no answer."""
    sessions, centred = len(series), series - series.mean()
    variance = float(centred @ centred + 2 * sum(centred[j:] @ centred[:-j] for j in range(1, horizon))) / sessions
    small = (sessions + 1 - 2 * horizon + horizon * (horizon - 1) / sessions) / sessions
    noise = np.sqrt(variance / small) if variance > 0 and small > 0 else np.nan
    return Comparison(float(series.mean()), float(noise), sessions, sessions - 1)


def on_state(series: Matrix, state: Matrix, many: int | None = None) -> Comparison:
    """Coefficient of the series on a state that was known at each origin. NaN: it was not known, and does not count.

    Its error comes from the slowest part of (state - mean) * residual, because a state changes seldom.
    """
    known = np.isfinite(state)
    d, s = series[known], state[known]
    many = ordinates(len(d)) if many is None else many
    if not len(d) or np.ptp(s) == 0:
        return Comparison(np.nan, np.nan, len(d), 2 * many)
    centred = s - s.mean()
    spread = float(np.mean(centred**2))
    slope = float(np.mean(centred * d)) / spread
    residual = d - d.mean() - slope * centred
    return Comparison(slope, _long_run(centred * residual, many) / spread, len(d), 2 * many)


def fluctuation(series: Matrix, share: float) -> tuple[Matrix, float]:
    """Giacomini and Rossi (2010): the mean of each window over the noise of all the dates, and its limit at 5 %.

    A mean of six years may come from three months. Beyond the limit, one of the two was better for a while.
    """
    if share not in LIMITS:
        raise ValueError(f"there are limits for a share of {', '.join(map(str, LIMITS))}, not {share}")
    window = round(share * len(series))
    total = np.concatenate([[0.0], series.cumsum()])
    found = coroneo_iacone(series)
    return (total[window:] - total[:-window]) / (found.noise * np.sqrt(window)), LIMITS[share]


def holm(p: Matrix) -> Matrix:
    """Corrected p-values that limit the chance of any false finding in the family."""
    order = np.argsort(p)
    left = len(p) - np.arange(len(p))
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(left * p[order]), 1)
    return out


def benjamini_yekutieli(p: Matrix) -> Matrix:
    """Corrected p-values that limit the share of false findings among the findings, whatever ties them."""
    order, place = np.argsort(p)[::-1], np.arange(len(p), 0, -1)
    harmonic = (1 / np.arange(1, len(p) + 1)).sum()
    out = np.empty(len(p))
    out[order] = np.minimum(np.minimum.accumulate(harmonic * len(p) / place * p[order]), 1)
    return out
