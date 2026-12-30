"""From a variance to a distribution, with the shape that the last residuals had."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from quantlab import postprocess
from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.panel import HORIZONS, AssetKind, Matrix, Panel, future_return

LENGTH, LAST, LEAST = 1300, 1000, 200


@pytest.fixture
def returns() -> Matrix:
    """[1300, 4] heavy tails, a day in thirty without a price, and a company that arrives at 1000."""
    rng = np.random.default_rng(2)
    found = 0.01 * rng.standard_t(4, (LENGTH, 4)) * [1, 1.5, 2, 1]
    found = np.where(rng.random(found.shape) < 1 / 30, np.nan, found)
    found[:1000, 3] = np.nan
    return found


def by_hand(forecast: Forecast, panel: Panel, now: int, k: int) -> Matrix:
    """[N, 17] quantiles and mean of what is below, in units of the volatility; NaN for who has too few."""
    horizon, seen = forecast.horizons[k], panel.until(now)
    assert forecast.variance is not None
    known = [i for i, row in enumerate(forecast.origins) if row + horizon <= now][-LAST:]
    outcome = future_return(seen, horizon).value[forecast.origins[known]]
    residual = outcome / np.sqrt(forecast.variance[known, :, k])
    found = np.full((len(panel.assets), len(LEVELS) + len(ALPHAS)), np.nan)
    for n in range(len(panel.assets)):
        mine = residual[np.isfinite(residual[:, n]), n]
        if len(mine) >= LEAST:
            quantiles = np.quantile(mine, LEVELS)
            found[n] = [*quantiles, *(mine[mine <= quantiles[j]].mean() for j in range(len(ALPHAS)))]
    return found


@pytest.mark.parametrize("now", [260, 900, 1299])
def test_the_shape_is_the_one_of_the_last_resolved_residuals(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix, now: int
) -> None:
    panel, origins = make_panel(np.square(returns), returns), np.arange(10, LENGTH)
    variance = np.random.default_rng(3).lognormal(-9, 0.4, (len(origins), 4, 3))
    said = postprocess.get("filtered_history").build({})(make_forecast(origins, variance=variance), panel)
    assert said.quantiles is not None
    assert said.shortfall is not None
    at = now - 10
    for k in range(len(HORIZONS)):
        shape = by_hand(said, panel, now, k)
        shape = np.where(np.isfinite(shape), shape, np.nanmean(shape, 0))
        expected = shape * np.sqrt(variance[at, :, k])[:, None]
        np.testing.assert_allclose(said.quantiles[at, :, k], expected[:, :15], rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(said.shortfall[at, :, k], expected[:, 15:], rtol=1e-4)
    assert (said.shortfall[at] <= said.quantiles[at, ..., :2]).all()


def test_nobody_has_a_tail_before_two_hundred_outcomes(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast]
) -> None:
    returns = np.random.default_rng(4).normal(0, 0.01, (260, 2))
    panel, origins = make_panel(np.square(returns), returns), np.arange(260)
    said = postprocess.get("filtered_history").build({})(
        make_forecast(origins, variance=np.full((260, 2, 3), 1e-4)), panel
    )
    assert said.quantiles is not None
    assert said.shortfall is not None
    for k, horizon in enumerate(HORIZONS):
        first = LEAST - 1 + horizon
        assert np.isnan(said.quantiles[:first, :, k]).all()
        assert np.isfinite(said.quantiles[first:, :, k]).all()
        assert np.isfinite(said.shortfall[first:, :, k]).all()


def test_a_newcomer_takes_the_shape_of_the_members_of_its_class(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast]
) -> None:
    """Columns: two companies, a new one, one that is not in the universe yet and moves ten times more, and a fund."""
    rng = np.random.default_rng(5)
    returns = rng.normal(0, 0.01, (700, 5)) * [1, 3, 1, 10, 1]
    returns[:600, 2] = np.nan
    member = np.ones(returns.shape)
    member[:, 3] = 0
    kinds = [AssetKind.STOCK] * 4 + [AssetKind.ETF]
    panel = make_panel(np.square(returns), returns, member=member, kinds=kinds)
    said = postprocess.get("filtered_history").build({})(
        make_forecast(np.arange(700), variance=np.full((700, 5, 3), 1e-4)), panel
    )
    assert said.quantiles is not None
    assert said.shortfall is not None
    np.testing.assert_allclose(said.quantiles[650, 2], said.quantiles[650, :2].mean(0), rtol=1e-5)
    np.testing.assert_allclose(said.shortfall[650, 2], said.shortfall[650, :2].mean(0), rtol=1e-5)


def test_it_only_uses_outcomes_that_were_known(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    """The company of the first column stops trading three sessions before the day of the cut."""
    now = 1100
    returns[now - 3 :, 0] = np.nan
    panel, step = make_panel(np.square(returns), returns), postprocess.get("filtered_history").build({})
    whole = make_forecast(np.arange(LENGTH), variance=np.full((LENGTH, 4, 3), 1e-4))
    assert whole.variance is not None
    short = replace(
        whole,
        origins=whole.origins[: now + 1],
        cleanliness=whole.cleanliness[: now + 1],
        variance=whole.variance[: now + 1],
    )
    before, after = step(short, panel.until(now)), step(whole, panel)
    assert before.quantiles is not None
    assert after.quantiles is not None
    assert before.shortfall is not None
    assert after.shortfall is not None
    np.testing.assert_allclose(before.quantiles, after.quantiles[: now + 1], rtol=1e-6)
    np.testing.assert_allclose(before.shortfall, after.shortfall[: now + 1], rtol=1e-6)


def test_a_method_without_a_variance_has_no_residuals(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    said = make_forecast(np.arange(LENGTH), mean=np.zeros((LENGTH, 4, 3)))
    assert postprocess.get("filtered_history").build({})(said, make_panel(np.square(returns), returns)) is said
