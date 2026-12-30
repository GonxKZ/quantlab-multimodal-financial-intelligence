"""Quantiles of a normal around the variance of the method, for the rehearsal of the service. It is not a model.

`width` spoils them on purpose: with 0.7 the method believes that the market moves 30 % less than it says.
"""

from dataclasses import replace

import numpy as np
from scipy.stats import norm

from quantlab.contracts.components import Step, StepSpec
from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Panel


class Params(Strict):
    width: float = 1.0


def create(params: Params) -> Step:
    def step(forecast: Forecast, panel: Panel) -> Forecast:
        if forecast.variance is None:
            raise ValueError("the spread comes from the variance, and this method does not give it")
        deviation = params.width * np.sqrt(forecast.variance)[..., None]
        # mean of a normal below its own quantile, in deviations
        below = np.asarray(norm.pdf(norm.ppf(ALPHAS)), np.float64) / np.asarray(ALPHAS)
        return replace(
            forecast,
            quantiles=(deviation * np.asarray(norm.ppf(LEVELS))).astype(np.float32),
            shortfall=(-deviation * below).astype(np.float32),
        )

    return step


SPEC = StepSpec(params=Params, create=create)
