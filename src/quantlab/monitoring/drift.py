"""How much the variables of the last sessions look like the ones before. It explains an alarm and never gives one.

In a market the volatility comes in runs, so two months do not look like the two years before them, also when nothing
is broken: with the lines of the manuals, 0.1 and 0.2, somebody would be called every month.
"""

import warnings
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, ks_2samp

from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Mask, Matrix, Panel
from quantlab.monitoring.rules import Drift

BINS: Final = 10
RAREST: Final = 1e-4  # share of an empty bin, whose logarithm would be infinite


class Shift(Strict):
    name: str  # the return, the variance or a feature that the version reads
    psi: float  # population stability index
    ks_p: float  # p-value of Kolmogorov and Smirnov


def limit(rules: Drift) -> float:
    """What the index passes one time out of twenty between two samples of the same, by their sizes."""
    return float(chi2.ppf(0.95, BINS - 1) * (1 / rules.recent + 1 / rules.before))


def psi(recent: Matrix, before: Matrix) -> float:
    """Distance between two samples over the tenths of the older one."""
    edges = np.quantile(before, np.linspace(0, 1, BINS + 1)[1:-1])
    now, then = (
        np.maximum(np.bincount(np.searchsorted(edges, sample), minlength=BINS) / len(sample), RAREST)
        for sample in (recent, before)
    )
    return float(((now - then) * np.log(now / then)).sum())


def shifts(panel: Panel, watched: Mask, row: int, rules: Drift) -> tuple[Shift, ...]:
    """Each variable up to one close, the one that has moved most first. Nothing while there are few sessions.

    There is one number per session, the mean of the assets that are watched: they move together, and one by one they
    would pass for many more observations than there are.
    """
    start = row + 1 - rules.recent - rules.before
    if start < 0:
        return ()
    here = slice(start, row + 1)
    there = np.where(watched[here], 1.0, np.nan)
    variables: dict[str, NDArray[np.floating]] = {
        "return": panel.returns,
        "variance": panel.variance,
        **panel.features,
    }
    found: list[Shift] = []
    for name, values in variables.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a session where nobody has it is a session less
            daily = np.nanmean(values[here] * there, axis=1, dtype=np.float64)
        recent, before = (part[np.isfinite(part)] for part in (daily[-rules.recent :], daily[: rules.before]))
        if 2 * len(recent) >= rules.recent and 2 * len(before) >= rules.before:
            found.append(Shift(name=name, psi=psi(recent, before), ks_p=float(ks_2samp(recent, before).pvalue)))
    return tuple(sorted(found, key=lambda shift: -shift.psi))
