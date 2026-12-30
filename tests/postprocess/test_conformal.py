"""The adaptive level of Gibbs and Candes: ask for a wider quantile while the promised one fails too often."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from quantlab import postprocess
from quantlab.contracts.forecasts import LEVELS, Forecast
from quantlab.contracts.panel import Matrix, Panel

RATE = 0.005
LENGTH = 1500


@pytest.fixture
def returns() -> Matrix:
    return np.random.default_rng(6).normal(0, 0.01, (LENGTH, 3))


def normal(length: int, width: int, volatility: float, horizons: tuple[int, ...]) -> Matrix:
    """[O, N, H, 15] quantiles of who believes that the daily volatility is `volatility`."""
    scale = volatility * np.sqrt(horizons)
    return np.broadcast_to(scale[:, None] * ndtri(LEVELS), (length, width, len(horizons), len(LEVELS)))


@pytest.mark.parametrize("horizon", [1, 5])
def test_the_level_moves_with_each_mistake_when_it_is_known(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix, horizon: int
) -> None:
    """The recursion written out for one asset and one level. A normal is read between two levels without error."""
    panel, k, scale = make_panel(np.square(returns), returns), 2, 0.009 * np.sqrt(horizon)
    said = make_forecast(
        np.arange(LENGTH), horizons=(horizon,), quantiles=normal(LENGTH, 3, 0.009, (horizon,)).astype(np.float32)
    )
    corrected = postprocess.get("conformal").build({})(said, panel).quantiles
    assert corrected is not None
    level, expected = LEVELS[k], np.empty(400)
    for now in range(400):
        if now >= horizon:
            total = returns[now - horizon + 1 : now + 1, 1].sum()  # what the forecast of `horizon` sessions ago said
            level += RATE * (LEVELS[k] - (total < expected[now - horizon]))
            assert 0.001 < level < 0.5  # inside the limits, which have their own test
        expected[now] = scale * ndtri(level)
    np.testing.assert_allclose(corrected[:400, 1, 0, k], expected, rtol=1e-5)


def test_who_promised_too_little_ends_with_the_right_coverage(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    panel = make_panel(np.square(returns), returns)
    said = make_forecast(np.arange(LENGTH), quantiles=normal(LENGTH, 3, 0.007, (1, 5, 21)).astype(np.float32))
    corrected = postprocess.get("conformal").build({})(said, panel).quantiles
    assert said.quantiles is not None
    assert corrected is not None
    truth = returns[501:, :, None]
    before, after = (np.mean(truth < q[500:-1, :, 0]) for q in (said.quantiles[..., [2]], corrected[..., [2]]))
    assert before > 0.10  # 5 % of a normal with a volatility 30 % too low
    assert after == pytest.approx(0.05, abs=0.01)


def test_the_expected_shortfall_moves_with_its_quantile_and_nothing_crosses(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    quantiles = normal(LENGTH, 3, 0.007, (1, 5, 21)).astype(np.float32)
    said = make_forecast(np.arange(LENGTH), quantiles=quantiles, shortfall=1.2 * quantiles[..., :2])
    corrected = postprocess.get("conformal").build({})(said, make_panel(np.square(returns), returns))
    assert corrected.quantiles is not None
    assert corrected.shortfall is not None
    np.testing.assert_allclose(corrected.shortfall, 1.2 * corrected.quantiles[..., :2], rtol=1e-5)
    assert (np.diff(corrected.quantiles, axis=-1) >= 0).all()


def test_the_level_waits_for_the_outcome(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    now, panel = 700, make_panel(np.square(returns), returns)
    whole = make_forecast(np.arange(LENGTH), quantiles=normal(LENGTH, 3, 0.007, (1, 5, 21)).astype(np.float32))
    assert whole.quantiles is not None
    short = replace(
        whole,
        origins=whole.origins[: now + 1],
        cleanliness=whole.cleanliness[: now + 1],
        quantiles=whole.quantiles[: now + 1],
    )
    step = postprocess.get("conformal").build({})
    before, after = step(short, panel.until(now)).quantiles, step(whole, panel).quantiles
    assert before is not None
    assert after is not None
    np.testing.assert_array_equal(before, after[: now + 1])


def test_an_asset_without_an_outcome_keeps_its_level_and_without_quantiles_there_is_nothing_to_correct(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    returns[:, 1] = np.nan
    panel, step = make_panel(np.square(returns), returns), postprocess.get("conformal").build({})
    said = make_forecast(np.arange(LENGTH), quantiles=normal(LENGTH, 3, 0.007, (1, 5, 21)).astype(np.float32))
    assert said.quantiles is not None
    corrected = step(said, panel).quantiles
    assert corrected is not None
    np.testing.assert_allclose(corrected[:, 1], said.quantiles[:, 1], rtol=1e-6)
    bare = make_forecast(np.arange(LENGTH), variance=np.ones((LENGTH, 3, 3)))
    assert step(bare, panel) is bare


def test_a_very_wrong_promise_stays_inside_what_can_be_read(
    make_panel: Callable[..., Panel], make_forecast: Callable[..., Forecast], returns: Matrix
) -> None:
    """With a tenth of the volatility almost every day is a mistake, and no level goes beyond one in a thousand."""
    panel = make_panel(np.square(returns), returns)
    quantiles = normal(LENGTH, 3, 0.0005, (1, 5, 21)).astype(np.float32)
    corrected = postprocess.get("conformal").build({})(make_forecast(np.arange(LENGTH), quantiles=quantiles), panel)
    assert corrected.quantiles is not None
    assert np.isfinite(corrected.quantiles).all()
    lowest = corrected.quantiles[..., 0, 0].min() / 0.0005
    assert ndtr(lowest) == pytest.approx(0.001, rel=0.01)
