"""The correction of the level: what each asset was missing on average in what is already known."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from quantlab import postprocess
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import HORIZONS, AssetKind, Matrix, Panel, future_variance

STOCK, ETF = AssetKind.STOCK, AssetKind.ETF
LAST, LEAST = 250, 200


@pytest.fixture
def market() -> Matrix:
    """[700, 5] variances that cluster, with a day in twenty without a price."""
    rng = np.random.default_rng(0)
    level = np.exp(np.cumsum(rng.normal(0, 0.05, (700, 5)), 0) - 9)
    return np.where(rng.random(level.shape) < 0.05, np.nan, level * rng.chisquare(3, level.shape) / 3)


def level_by_hand(forecast: Forecast, panel: Panel, now: int, k: int) -> Matrix:
    """[N] the mean ratio seen from one origin, with the panel cut there; NaN for who has too few."""
    horizon, seen = forecast.horizons[k], panel.until(now)
    assert forecast.variance is not None
    known = [i for i, row in enumerate(forecast.origins) if row + horizon <= now][-LAST:]
    if not known:
        return np.full(len(panel.assets), np.nan)
    outcome = future_variance(seen, horizon).value[forecast.origins[known]]
    ratio = outcome / forecast.variance[known, :, k]
    enough = np.isfinite(ratio).sum(0) >= LEAST
    return np.asarray([np.nanmean(ratio[:, n]) if enough[n] else np.nan for n in range(ratio.shape[1])])


@pytest.mark.parametrize("now", [240, 262, 460, 699])
def test_the_level_is_the_mean_ratio_of_the_last_resolved_forecasts(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], market: Matrix, now: int
) -> None:
    panel, origins = make_panel(market), np.arange(20, 700)
    said = make_forecast(origins, variance=np.random.default_rng(1).lognormal(-9, 0.3, (680, 5, 3)))
    corrected = postprocess.get("level").build({})(said, panel)
    assert said.variance is not None
    assert corrected.variance is not None
    at = now - 20
    for k in range(len(HORIZONS)):
        own = level_by_hand(said, panel, now, k)
        expected = said.variance[at, :, k] * np.where(np.isfinite(own), own, np.nanmean(own))
        np.testing.assert_allclose(corrected.variance[at, :, k], expected, rtol=1e-6)


def test_nobody_has_a_level_before_two_hundred_outcomes(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast]
) -> None:
    panel, origins = make_panel(np.full((300, 2), 2e-4)), np.arange(300)
    said = make_forecast(origins, variance=np.full((300, 2, 3), 1e-4) * [1, 5, 21])
    corrected = postprocess.get("level").build({})(said, panel).variance
    assert corrected is not None
    for k, horizon in enumerate(HORIZONS):
        first = LEAST - 1 + horizon  # the outcome of origin 199 is known then
        assert np.isnan(corrected[:first, :, k]).all()
        np.testing.assert_allclose(corrected[first:, :, k], 2e-4 * horizon, rtol=1e-6)


def test_who_has_just_arrived_takes_the_mean_of_its_class_among_the_members_of_that_day(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast]
) -> None:
    """Columns: two old companies, a new one, one that will enter the universe later, and two funds."""
    variance = np.tile(np.asarray([2.0, 4.0, 3.0, 900.0, 7.0, 7.0]) * 1e-4, (600, 1))
    variance[:450, 2] = np.nan
    variance[:450, 5] = np.nan
    member = np.ones(variance.shape)
    member[:, 3] = 0
    panel = make_panel(variance, member=member, kinds=[STOCK, STOCK, STOCK, STOCK, ETF, ETF])
    said = make_forecast(np.arange(600), variance=np.full((600, 6, 3), 1e-4) * [1, 5, 21])
    corrected = postprocess.get("level").build({})(said, panel).variance
    assert corrected is not None
    np.testing.assert_allclose(corrected[500, :, 0], np.asarray([2, 4, 3, 900, 7, 7]) * 1e-4, rtol=1e-6)
    np.testing.assert_allclose(corrected[500, 2], 3e-4 * np.asarray(HORIZONS), rtol=1e-6)


def test_the_end_of_a_company_is_not_news_before_it_is_known(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], market: Matrix
) -> None:
    """A few prices count as a whole horizon only for who is gone, and nobody knows that yet.

    The company is still in the universe of that quarter, so its mistake would reach the newcomer in the last column.
    """
    ends, now = 500, 504
    market[ends + 1 :, 0] = np.nan
    market[:450, 4] = np.nan
    panel, origins = make_panel(market), np.arange(700)
    said = make_forecast(origins, variance=np.full((700, 5, 3), 1e-4) * [1, 5, 21])
    step = postprocess.get("level").build({})
    assert said.variance is not None
    short = replace(said, origins=origins[: now + 1], cleanliness=said.cleanliness[: now + 1])
    short = replace(short, variance=said.variance[: now + 1])
    before, after = step(short, panel.until(now)).variance, step(said, panel).variance
    assert before is not None
    assert after is not None
    np.testing.assert_allclose(before[now], after[now], rtol=1e-6)


def test_a_method_without_a_variance_stays_as_it_is(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], market: Matrix
) -> None:
    said = make_forecast(np.arange(700), mean=np.zeros((700, 5, 3)))
    assert postprocess.get("level").build({})(said, make_panel(market)) is said
