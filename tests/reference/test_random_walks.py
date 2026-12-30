"""The references that estimate nothing, or an average: their answers can be written by hand."""

from dataclasses import replace

import numpy as np

from quantlab import models
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Panel

LAST, H = 999, np.asarray(HORIZONS)


def said(name: str, panel: Panel, origin: int) -> Forecast:
    model = models.get(f"reference.{name}").build({}, Runtime())
    model.fit(panel.until(LAST), FitWindow(100, LAST), HORIZONS, 0)
    return model.predict(panel, np.array([origin]))


def test_zero_expects_no_return(prices: Panel) -> None:
    forecast = said("zero", prices, 1050)
    assert forecast.variance is None
    assert forecast.mean is not None
    assert not forecast.mean.any()


def test_mean_expects_the_average_return_of_the_window(prices: Panel) -> None:
    forecast = said("mean", prices, 1050)
    assert forecast.mean is not None
    average = prices.returns[100 : LAST + 1].mean(0)
    np.testing.assert_allclose(forecast.mean[0], average[:, None] * H, rtol=1e-5)


def test_last_value_repeats_the_last_month(prices: Panel) -> None:
    forecast = said("last_value", prices, 1050)
    assert forecast.variance is not None
    month = prices.variance[1029:1051].mean(0)
    np.testing.assert_allclose(forecast.variance[0], month[:, None] * H, rtol=1e-5)


def test_har_stays_inside_what_the_window_has_seen(prices: Panel) -> None:
    """A regression in levels can expect less than nothing after a violent month."""
    for factor in (1e4, 0):
        variance = prices.variance.copy()
        variance[LAST + 1 :] *= factor
        forecast = said("har", replace(prices, variance=variance), 1049)
        assert forecast.variance is not None
        day = forecast.variance[0, :, 0]
        assert (day <= prices.variance[100 : LAST + 1].max(0) * (1 + 1e-6)).all()
        assert (day > 0).all()
