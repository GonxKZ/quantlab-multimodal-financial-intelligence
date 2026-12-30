"""One difference between two methods, from the daily losses that are published.

Whoever has the files of `results/` works out the same numbers without any data. A gain is positive when the candidate
loses less, as a share of what the reference loses.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import polars as pl

from quantlab.contracts.panel import Mask, Matrix
from quantlab.errors import UnknownNameError
from quantlab.evaluation.comparison import Comparison, coroneo_iacone, diebold_mariano, on_state

type Metric = Literal["qlike", "squared_error", "fz0", "quantile_loss"]
type Quantity = Literal["variance", "return", "tail", "distribution"]

DECIDES: Final[Mapping[Quantity, Metric]] = {
    "variance": "qlike",
    "return": "squared_error",
    "tail": "fz0",
    "distribution": "quantile_loss",
}
# Loss of the reference that a gain is a share of. FZ0 may be zero or negative, so its differences stay as they are.
SCALES: Final[Mapping[Metric, str | None]] = {
    "qlike": "relative_qlike",
    "squared_error": "squared_error",
    "quantile_loss": "quantile_loss",
    "fz0": None,
}


@dataclass(frozen=True, slots=True)
class Pair:
    """The daily losses of two methods over one horizon, on the sessions where both have one."""

    there: Mask  # sessions of the table that are left
    difference: Matrix  # candidate minus reference, on those
    scale: float


@dataclass(frozen=True, slots=True)
class Answer:
    difference: Comparison  # daily loss of the candidate minus the one of the reference, or its slope on a state
    scale: float
    usual: Comparison  # Diebold and Mariano, on the same sessions: published, and it decides nothing

    @property
    def gain(self) -> float:
        return -self.difference.mean / self.scale

    @property
    def noise(self) -> float:
        """What the plan calls c: the long-run deviation of the gain of one session."""
        return self.difference.noise / self.scale

    def interval(self, level: float) -> tuple[float, float]:
        low, high = self.difference.interval(level)
        return -high / self.scale, -low / self.scale


def pair(
    candidate: pl.DataFrame, reference: pl.DataFrame, metric: Metric, horizon: int, *, flagged: bool = True
) -> Pair:
    """Both tables have the same sessions. `flagged` keeps the rows with a defect, as the contrasts of the plan do."""
    end = "" if flagged else "_unflagged"
    mine, other = (_column(table, f"{metric}_{horizon}{end}") for table in (candidate, reference))
    there, share = np.isfinite(mine) & np.isfinite(other), SCALES[metric]
    scale = float(np.nanmean(_column(reference, f"{share}_{horizon}{end}")[there])) if share else 1.0
    return Pair(there, (mine - other)[there], scale)


def compare(
    candidate: pl.DataFrame,
    reference: pl.DataFrame,
    metric: Metric,
    horizon: int,
    state: Matrix | None = None,
    *,
    flagged: bool = True,
) -> Answer:
    """With a `state`, one number per session of the tables, it asks how much more it gains while that is one."""
    both = pair(candidate, reference, metric, horizon, flagged=flagged)
    d = both.difference
    difference = coroneo_iacone(d) if state is None else on_state(d, state[both.there])
    return Answer(difference, both.scale, diebold_mariano(d, horizon))


def nested(candidate: pl.DataFrame, reference: pl.DataFrame, horizon: int) -> Comparison:
    """Clark and West (2007), for a candidate that contains the reference and has to estimate what it adds.

    It asks whether that information helps, not whether the forecast is better. It is read to one side: `p_better`.
    """
    mine, other = _column(candidate, f"nested_squared_error_{horizon}"), _column(reference, f"squared_error_{horizon}")
    there = np.isfinite(mine) & np.isfinite(other)
    return coroneo_iacone((mine - other)[there])


def state_of(days: pl.DataFrame) -> Matrix:
    """Whether the market was agitated at each session of `days.csv`; NaN where nobody could know it yet."""
    return _column(days, "high_volatility")


def _column(table: pl.DataFrame, name: str) -> Matrix:
    if name not in table.columns:
        raise UnknownNameError(f"there is no '{name}' in these daily losses: they have {', '.join(table.columns)}")
    return table[name].cast(pl.Float64).to_numpy()
