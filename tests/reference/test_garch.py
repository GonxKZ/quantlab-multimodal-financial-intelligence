"""Between two fits the coefficients stay, and the variance follows the prices as the kernel would."""

from dataclasses import replace

import numpy as np
import pytest

from quantlab import _native
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Panel
from quantlab.models.reference.garch import Garch, Params

LAST = 999


def fitted(panel: Panel, **options: bool | int) -> Garch:
    model = Garch(Params.model_validate(options), Runtime())
    model.fit(panel.until(LAST), FitWindow(0, LAST), HORIZONS, 0)
    return model


@pytest.mark.parametrize("tilted", [False, True])
def test_a_forecast_is_the_recursion_written_by_hand(prices: Panel, *, tilted: bool) -> None:
    model = fitted(prices, tilted=tilted)
    origin = LAST + 40
    said = model.predict(prices, np.array([LAST, origin]))
    assert said.variance is not None
    assert said.degrees is not None
    for n, (omega, gain, loss, beta, nu) in enumerate(model.coefficients):
        variance = _native.fit_windows(prices.returns[None, : LAST + 1, n], tilted)[0, 6]
        assert said.variance[0, n, 0] == pytest.approx(variance, rel=1e-5)
        for today in prices.returns[LAST + 1 : origin + 1, n]:
            variance = omega + (loss if today < 0 else gain) * today**2 + beta * variance
        path = [variance]
        for _ in range(20):
            path.append(omega + ((gain + loss) / 2 + beta) * path[-1])
        np.testing.assert_allclose(said.variance[1, n], [sum(path[:h]) for h in HORIZONS], rtol=1e-5)
        np.testing.assert_allclose(said.degrees[1, n], nu, rtol=1e-6)


def test_only_gjr_tells_a_fall_from_a_rise(prices: Panel) -> None:
    for tilted in (False, True):
        gain, loss = fitted(prices, tilted=tilted).coefficients[:, 1:3].T
        assert np.array_equal(gain, loss) is not tilted


def test_a_session_without_a_price_moves_the_variance_as_expected(prices: Panel) -> None:
    model = fitted(prices)
    returns = prices.returns.copy()
    returns[LAST + 1] = np.nan
    omega, gain, loss, beta, _ = model.coefficients.T
    said = model.predict(replace(prices, returns=returns), np.array([LAST, LAST + 1])).variance
    assert said is not None
    np.testing.assert_allclose(said[1, :, 0], omega + ((gain + loss) / 2 + beta) * said[0, :, 0], rtol=1e-5)


@pytest.mark.parametrize(("sessions", "learns"), [(500, True), (499, False)])
def test_five_hundred_returns_are_the_least(prices: Panel, sessions: int, *, learns: bool) -> None:
    returns = prices.returns.copy()
    returns[: LAST + 1 - sessions, 3] = np.nan
    assert np.isfinite(fitted(replace(prices, returns=returns)).coefficients[3]).all() == learns


def test_it_says_nothing_of_a_price_that_hardly_ever_moves(prices: Panel) -> None:
    """The likelihood of a series full of zeros grows without limit: whatever it answered would be an accident."""
    returns = prices.returns.copy()
    returns[np.arange(len(returns)) % 5 > 0, 1] = 0
    said = fitted(replace(prices, returns=returns)).predict(prices, np.array([LAST]))
    assert said.variance is not None
    assert np.isnan(said.variance[0, 1]).all()
    assert np.isfinite(np.delete(said.variance[0], 1, 0)).all()


def test_a_panel_without_the_last_session_seen_is_refused(prices: Panel) -> None:
    model = fitted(prices)
    with pytest.raises(ValueError, match="has seen"):
        model.predict(prices, np.array([LAST - 1]))
