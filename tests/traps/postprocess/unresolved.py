"""Trap: a level correction that uses each outcome one session before it is known."""

from dataclasses import replace

import numpy as np

from quantlab.contracts.components import Step, StepSpec
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Panel, future_variance


class Params(Strict):
    last: int = 250
    least: int = 20


def create(params: Params) -> Step:
    def step(forecast: Forecast, panel: Panel) -> Forecast:
        assert forecast.variance is not None
        corrected, origins = forecast.variance.astype(np.float64), forecast.origins
        for k, horizon in enumerate(forecast.horizons):
            ratio = future_variance(panel, horizon).value[origins] / forecast.variance[..., k]
            for i, now in enumerate(origins):
                known = (origins + horizon - 1 <= now) & (origins > now - params.last - horizon)  # one too early
                count = np.isfinite(ratio[known]).sum(0)
                average = np.nansum(ratio[known], 0) / np.maximum(count, 1)
                corrected[i, :, k] *= np.where(count >= params.least, average, np.nan)
        return replace(forecast, variance=corrected.astype(np.float32))

    return step


SPEC = StepSpec(params=Params, create=create)
