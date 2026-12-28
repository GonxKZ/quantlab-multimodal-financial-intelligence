"""One container for what every model says, whatever its family."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import Compact, Rows

LEVELS: Final = (0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99)
DECILES: Final = LEVELS[3:12]  # the only levels that every pretrained model gives
ALPHAS: Final = LEVELS[:2]  # expected shortfall


class Cleanliness(StrEnum):
    """Whether a model could have read the days that it is asked to predict."""

    BUILT = "A"  # synthetic data only, or fitted here on data before the origin
    PUBLISHED = "B1"  # the origin is later than the day when these exact weights were published
    DECLARED = "B2"  # the origin is later than the last date of every source that its authors declare
    EXPOSED = "C"


@dataclass(frozen=True, slots=True)
class Forecast:
    """Axes: origin, asset, horizon. A field is None when the method does not give that quantity; NaN when it abstains.

    `variance` is a mean, never a median: QLIKE is only fair with means. Who gives a density says how heavy its tails
    are with `degrees`; without it there is no likelihood to score.
    """

    origins: Rows  # [O] rows of the panel, increasing
    horizons: tuple[int, ...]  # [H]
    cleanliness: NDArray[np.str_]  # [O] values of `Cleanliness`
    variance: Compact | None = None  # [O, N, H] expected total variance over the horizon
    mean: Compact | None = None  # [O, N, H] expected return over the horizon
    degrees: Compact | None = None  # [O, N, H] of the Student t with that mean and variance; inf is a normal
    quantiles: Compact | None = None  # [O, N, H, 15] of that return, at LEVELS
    shortfall: Compact | None = None  # [O, N, H, 2] mean return below the quantiles at ALPHAS


FIELDS: Final = ("variance", "mean", "degrees", "quantiles", "shortfall")


def together(parts: Sequence[Forecast], name: str) -> list[Compact] | None:
    """One field of every part, or None when no part has it. That only some have it is an error."""
    values: list[Compact | None] = [getattr(part, name) for part in parts]
    present = [value for value in values if value is not None]
    if present and len(present) != len(values):
        raise ValueError(f"some parts give '{name}' and others do not")
    return present or None


def concatenate(parts: Sequence[Forecast]) -> Forecast:
    """Join blocks of one walk-forward, or two spans, in the order of their origins."""

    def join(name: str) -> Compact | None:
        blocks = together(parts, name)
        return None if blocks is None else np.concatenate(blocks)

    origins = np.concatenate([part.origins for part in parts])
    if len({part.horizons for part in parts}) != 1 or np.any(np.diff(origins) <= 0):
        raise ValueError("blocks must share horizons and follow one another")
    return Forecast(
        origins=origins,
        horizons=parts[0].horizons,
        cleanliness=np.concatenate([part.cleanliness for part in parts]),
        variance=join("variance"),
        mean=join("mean"),
        degrees=join("degrees"),
        quantiles=join("quantiles"),
        shortfall=join("shortfall"),
    )
