"""The order comes back from a series that has one, and the forecast is the one of `statsmodels`."""

from collections import Counter
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import lfilter
from statsmodels.tsa.arima.model import ARIMA

from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, AssetKind, Matrix, Panel
from quantlab.models.reference.arima import Arima, Params

type Build = Callable[..., Panel]

LAST = 999
CASES = {
    (0, 0): ([], []),
    (1, 0): ([0.5], []),
    (0, 1): ([], [0.5]),
    (2, 0): ([0.4, -0.4], []),
    (0, 2): ([], [0.4, 0.5]),
    (1, 1): ([0.7], [0.4]),
}


def simulated(order: tuple[int, int], count: int, length: int = 1000) -> Matrix:
    """[length, count] daily returns of one per cent, with an average of five hundredths."""
    ar, ma = CASES[order]
    shocks = np.random.default_rng(7).standard_normal((count, length + 200))
    moves = np.asarray(lfilter(np.r_[1, ma], np.r_[1, -np.asarray(ar)], shocks), np.float64)
    return 0.0005 + 0.01 * moves[:, 200:].T


@pytest.mark.parametrize("order", CASES, ids=str)
def test_the_order_is_recovered(panel_of: Build, order: tuple[int, int]) -> None:
    """AIC adds a term that is not there in one series out of a few, and never leaves out one that weighs."""
    returns = simulated(order, 60)
    model = Arima(Params(), Runtime())
    report = model.fit(panel_of(np.full_like(returns, 1e-4), returns), FitWindow(0, LAST), HORIZONS, 0)
    orders = Counter(report.details["orders"])
    right = orders[f"{order[0]},{order[1]}"]
    assert right == max(orders.values())
    assert right >= 0.5 * orders.total()


@pytest.mark.parametrize("order", [(1, 0), (0, 2), (1, 1)], ids=str)
def test_the_forecast_is_the_one_of_statsmodels(panel_of: Build, order: tuple[int, int]) -> None:
    returns = simulated(order, 3, 1040)
    panel = panel_of(np.full_like(returns, 1e-4), returns)
    model = Arima(Params(), Runtime())
    model.fit(panel.until(LAST), FitWindow(0, LAST), HORIZONS, 0)
    said = model.predict(panel, np.array([LAST, 1030])).mean
    assert said is not None
    for n in range(3):
        ar, ma = np.split(model.weights[n], 2)
        for row, origin in enumerate((LAST, 1030)):
            theirs = ARIMA(returns[: origin + 1, n], order=(2, 0, 2), trend="c", enforce_stationarity=False)
            path = theirs.filter([model.average[n], *ar, *ma, 1e-4]).forecast(max(HORIZONS))
            np.testing.assert_allclose(said[row, n], [path[:h].sum() for h in HORIZONS], rtol=1e-4, atol=1e-8)


def test_the_weights_are_the_most_likely_ones(panel_of: Build) -> None:
    returns = simulated((1, 0), 1)
    model = Arima(Params(most=1), Runtime())
    model.fit(panel_of(np.full_like(returns, 1e-4), returns), FitWindow(0, LAST), HORIZONS, 0)
    theirs = ARIMA(100 * returns[:, 0], order=(1, 0, 0), trend="c").fit()
    assert model.weights[0, 0] == pytest.approx(theirs.params[1], abs=2e-3)


def test_only_the_largest_companies_and_the_funds_have_a_forecast(panel_of: Build) -> None:
    returns = simulated((1, 0), 6)
    panel = panel_of(np.full_like(returns, 1e-4), returns)
    panel = replace(panel, kinds=(AssetKind.STOCK,) * 5 + (AssetKind.ETF,))
    panel.rank[:, 1] = 0  # out of the universe
    model = Arima(Params(places=3), Runtime())
    model.fit(panel, FitWindow(0, LAST), HORIZONS, 0)
    said = model.predict(panel, np.array([LAST])).mean
    assert said is not None
    assert np.isfinite(said[0]).all(1).tolist() == [True, False, True, False, False, True]


def test_a_session_without_a_price_does_not_move_the_forecast(panel_of: Build) -> None:
    returns = simulated((1, 0), 1, 1002)
    returns[1000] = np.nan
    panel = panel_of(np.full_like(returns, 1e-4), returns)
    model = Arima(Params(), Runtime())
    model.fit(panel.until(LAST), FitWindow(0, LAST), HORIZONS, 0)
    said = model.predict(panel, np.array([999, 1000, 1001])).mean
    assert said is not None
    np.testing.assert_array_equal(said[0], said[1])
    assert (said[1] != said[2]).all()
