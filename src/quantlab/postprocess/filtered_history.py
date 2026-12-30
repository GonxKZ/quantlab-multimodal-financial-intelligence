"""A distribution for who only gives a variance: the shape that its last residuals had, with the size of today.

Filtered historical simulation (Barone-Adesi, Giannopoulos and Vosper, 1999). A residual is the return of the horizon
over the square root of the variance that was said for it, so a wrong but constant level changes nothing.
"""

from dataclasses import replace

import numpy as np

from quantlab.contracts.components import Step, StepSpec
from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Compact, Mask, Matrix, Panel, Rows, future_return
from quantlab.postprocess._resolved import resolved, with_class


class Params(Strict):
    last: int = 1000  # origins that count
    least: int = 200  # residuals among them; with fewer, the mean of the shapes of the class


def create(params: Params) -> Step:
    def step(forecast: Forecast, panel: Panel) -> Forecast:
        if forecast.variance is None:
            return forecast
        found: list[Matrix] = []
        for k, horizon in enumerate(forecast.horizons):
            with np.errstate(invalid="ignore", divide="ignore"):
                scale = np.sqrt(forecast.variance[..., k].astype(np.float64))
                residual = (future_return(panel, horizon).value[forecast.origins] / scale).astype(np.float32)
            residual[~np.isfinite(residual)] = np.nan
            asked = panel.members[forecast.origins] | np.isfinite(scale)
            shape = _shapes(residual, asked, resolved(forecast.origins, horizon), params)
            found.append(with_class(shape, panel, forecast.origins) * scale[..., None])
        whole = np.stack(found, 2).astype(np.float32)
        return replace(forecast, quantiles=whole[..., : len(LEVELS)], shortfall=whole[..., len(LEVELS) :])

    return step


def _shapes(residual: Compact, asked: Mask, ended: Rows, params: Params) -> Matrix:
    """[O, N, 17] quantiles at LEVELS of the last residuals, and the mean of the ones below each of ALPHAS."""
    shapes = np.full((*residual.shape, len(LEVELS) + len(ALPHAS)), np.nan)
    by_asset = np.ascontiguousarray(residual.T)
    for origin, end in enumerate(ended):
        if end < params.least:
            continue
        recent = by_asset[asked[origin], max(end - params.last, 0) : end]
        shapes[origin, asked[origin]] = _shape(recent, params.least)
    return shapes


def _shape(recent: Compact, least: int) -> Matrix:
    """[N, 17] of the residuals [N, L] of one origin. The quantiles are the ones of `numpy.quantile`."""
    ordered = np.sort(recent, axis=1).astype(np.float64)  # what is not a number goes last
    many = np.isfinite(recent).sum(1)
    place = np.maximum(many - 1, 0)[:, None] * np.asarray(LEVELS)
    low = np.floor(place).astype(np.int64)
    high = np.minimum(low + 1, np.maximum(many - 1, 0)[:, None])
    below = np.take_along_axis(ordered, low, 1)
    quantiles = below + (place - low) * (np.take_along_axis(ordered, high, 1) - below)
    tails = low[:, : len(ALPHAS)]
    total = ordered[:, : int(tails.max()) + 1].cumsum(1)
    shortfall = np.take_along_axis(total, tails, 1) / (tails + 1)
    whole = np.concatenate([quantiles, shortfall], 1)
    return np.where(many[:, None] >= least, whole, np.nan)


SPEC = StepSpec(params=Params, create=create)
