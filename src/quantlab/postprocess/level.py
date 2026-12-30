"""Multiply each variance by the mean of what came over what was said, in the last forecasts already resolved.

The variance of a day comes from its range and is lower than the one of the returns, so whoever does not learn from it
starts with the level of something else. A method that gives no variance is left as it is.
"""

from dataclasses import replace

import numpy as np

from quantlab.contracts.components import Step, StepSpec
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Compact, Matrix, Panel, Rows
from quantlab.postprocess._resolved import ended_variance, resolved, with_class


class Params(Strict):
    last: int = 250  # origins that count
    least: int = 200  # outcomes among them; with fewer, the mean of the class


def create(params: Params) -> Step:
    def step(forecast: Forecast, panel: Panel) -> Forecast:
        if forecast.variance is None:
            return forecast
        levels = [
            _levels(forecast.variance[..., k], ended_variance(panel, horizon), forecast.origins, horizon, params)
            for k, horizon in enumerate(forecast.horizons)
        ]
        level = np.stack([with_class(each[..., None], panel, forecast.origins)[..., 0] for each in levels], -1)
        return replace(forecast, variance=(forecast.variance * level).astype(np.float32))

    return step


def _levels(said: Compact, ended: Matrix, origins: Rows, horizon: int, params: Params) -> Matrix:
    """[O, N] of each asset with its own past, NaN with too little."""
    inside = origins + horizon < len(ended)
    ratio = np.full(said.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio[inside] = ended[origins[inside] + horizon] / said[inside]
    there = np.isfinite(ratio)
    pad = np.zeros((1, said.shape[1]))
    total = np.concatenate([pad, np.where(there, ratio, 0.0).cumsum(0)])
    count = np.concatenate([pad, there.cumsum(0)])
    end = resolved(origins, horizon)
    start = np.maximum(end - params.last, 0)
    seen = count[end] - count[start]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(seen >= params.least, (total[end] - total[start]) / seen, np.nan)


SPEC = StepSpec(params=Params, create=create)
