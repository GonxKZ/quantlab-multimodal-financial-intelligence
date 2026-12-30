"""Ask each distribution for a level that moves: lower while the promised one is passed too often, and back.

Adaptive conformal inference (Gibbs and Candes, 2021, https://arxiv.org/abs/2106.00170), one level at a time:

    level(t + 1) = level(t) + rate * (promised - 1{outcome below the quantile that was said})

It corrects the coverage and not the comparison, so its results are published next to the others and decide nothing.
A forecast without quantiles is left as it is: `filtered_history` goes before.
"""

from dataclasses import replace
from typing import Final

import numpy as np
from scipy.special import ndtri

from quantlab.contracts.components import Step, StepSpec
from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Compact, Matrix, Panel, future_return
from quantlab.postprocess._resolved import resolved

PROMISED: Final[Matrix] = np.asarray(LEVELS)
PLACES: Final[Matrix] = np.asarray(ndtri(LEVELS), np.float64)
FURTHEST = 0.001  # nothing is asked beyond one in a thousand: fifteen quantiles say nothing about it


class Params(Strict):
    rate: float = 0.005


def create(params: Params) -> Step:
    def step(forecast: Forecast, panel: Panel) -> Forecast:
        if forecast.quantiles is None:
            return forecast
        outcome = np.stack([future_return(panel, h).value[forecast.origins] for h in forecast.horizons], -1)
        ended = np.stack([resolved(forecast.origins, h) for h in forecast.horizons], -1)
        said = np.empty_like(forecast.quantiles)
        asked = np.tile(PROMISED, (*said.shape[1:3], 1))  # [N, H, 15]
        learned = np.zeros(len(forecast.horizons), np.int64)  # outcomes that the levels of each horizon have seen
        for origin in range(len(said)):
            for k, end in enumerate(ended[origin]):
                for past in range(learned[k], end):
                    known = np.isfinite(outcome[past, :, k, None]) & np.isfinite(said[past, :, k])
                    mistake = PROMISED - (outcome[past, :, k, None] < said[past, :, k])
                    asked[:, k] += params.rate * np.where(known, mistake, 0.0)
                    np.clip(asked[:, k], FURTHEST, 1 - FURTHEST, out=asked[:, k])
                learned[k] = end
            said[origin] = np.sort(_read(forecast.quantiles[origin], asked), -1)
        return replace(forecast, quantiles=said, shortfall=_moved(forecast, said))

    return step


def _read(quantiles: Compact, asked: Matrix) -> Compact:
    """The quantiles at other levels: a line between two of them, in the units where a normal is a line."""
    place = np.asarray(ndtri(asked), np.float64)
    low = np.clip(np.searchsorted(PLACES, place, side="right") - 1, 0, len(PLACES) - 2)
    share = (place - PLACES[low]) / (PLACES[low + 1] - PLACES[low])
    below, above = (np.take_along_axis(quantiles, k, -1).astype(np.float64) for k in (low, low + 1))
    return (below + share * (above - below)).astype(np.float32)


def _moved(forecast: Forecast, said: Compact) -> Compact | None:
    """The mean loss beyond a quantile keeps its proportion to it."""
    if forecast.shortfall is None or forecast.quantiles is None:
        return forecast.shortfall
    before, after = forecast.quantiles[..., : len(ALPHAS)], said[..., : len(ALPHAS)]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((before < 0) & (after < 0), forecast.shortfall * (after / before), np.nan).astype(np.float32)


SPEC = StepSpec(params=Params, create=create)
