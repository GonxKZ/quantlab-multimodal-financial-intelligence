"""The regression of every asset at once is the same as one by one, and each option does what its name says."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Compact, Panel, future_variance
from quantlab.evaluation.losses import relative_qlike
from quantlab.models.reference.log_har import LogHar, Params

type Build = Callable[..., Panel]

LAST = 999


def fitted(panel: Panel, params: Params, last: int = LAST) -> LogHar:
    model = LogHar(params, Runtime())
    model.fit(panel.until(last), FitWindow(0, last), HORIZONS, 0)
    return model


def said(model: LogHar, panel: Panel, *origins: int) -> Compact:
    variance = model.predict(panel, np.asarray(origins)).variance
    assert variance is not None
    return variance


def test_each_asset_gets_the_same_regression_alone_or_in_company(panel_of: Build) -> None:
    rng = np.random.default_rng(0)
    variance = np.exp(rng.normal(-9, 1, (700, 4)))
    variance[:, 1] = 1e-4  # never moves: its averages are the same number
    variance[:500, 2] = np.nan  # too short: 200 sessions
    together = fitted(panel_of(variance), Params(), 699)
    for column in range(4):
        alone = fitted(panel_of(variance[:, [column]]), Params(), 699)
        np.testing.assert_allclose(together.beta[column], alone.beta[0], rtol=1e-6)
    assert np.isfinite(together.beta[[0, 1, 3]]).all()
    assert np.isnan(together.beta[2]).all()
    np.testing.assert_allclose(said(together, panel_of(variance), 699)[0, 1], 1e-4 * np.array(HORIZONS), rtol=1e-3)


@pytest.mark.parametrize("options", [{}, {"falls": True, "market": True}])
def test_a_fit_by_qlike_scores_better_where_it_learned(prices: Panel, options: dict[str, bool]) -> None:
    rows = np.arange(21, LAST - 21)
    truth = np.stack([future_variance(prices, h).value[rows] for h in HORIZONS], -1)
    loss = {
        by: relative_qlike(truth, said(fitted(prices, Params(loss=by, **options)), prices, *rows)).mean((0, 1))
        for by in ("squares", "qlike")
    }
    assert (loss["qlike"] < loss["squares"]).all()


def test_the_iterated_forecast_repeats_the_regression_of_one_session(prices: Panel) -> None:
    model = fitted(prices, Params(iterated=True))
    given, direct = said(model, prices, 1040), said(fitted(prices, Params()), prices, 1040)
    np.testing.assert_allclose(given[..., 0], direct[..., 0], rtol=1e-6)
    for n in range(len(prices.assets)):
        past = prices.variance[:1041, n].tolist()
        *beta, half = model.beta[n, 0]
        for _ in range(21):
            averages = [max(np.mean(past[-k:]), model.floor[n]) for k in (1, 5, 22)]
            past.append(float(np.exp(np.clip(np.dot(beta, [1, *np.log(averages)]) + half, *model.bounds[n, 0]))))
        np.testing.assert_allclose(given[0, n], [sum(past[1041:][:h]) for h in HORIZONS], rtol=1e-5)


def test_with_falls_the_sign_of_a_move_matters(prices: Panel) -> None:
    """In a market where a fall doubles the variance of the next sessions, a rise of the same size does not."""
    rng = np.random.default_rng(5)
    sign = np.where(rng.random(prices.returns.shape) < 0.5, -1.0, 1.0)
    returns = sign * np.sqrt(prices.variance)
    fallen = np.minimum(returns, 0) ** 2
    recent = np.stack([np.roll(fallen, k, 0) for k in range(1, 6)]).mean(0) / prices.variance.mean(0)
    panel = replace(prices, variance=prices.variance * (0.3 + recent), returns=returns)
    turned = panel.returns.copy()
    turned[1036:1041] = np.abs(turned[1036:1041])
    down = turned.copy()
    down[1036:1041] *= -1
    for options, matters in (({}, False), ({"falls": True}, True), ({"falls": True, "iterated": True}, True)):
        model = fitted(panel, Params.model_validate(options))
        up, less = (said(model, replace(panel, returns=each), 1040) for each in (turned, down))
        assert (less > up * 1.05).all() if matters else np.array_equal(up, less)


@pytest.mark.parametrize("iterated", [False, True])
def test_the_market_is_whoever_is_in_the_universe_that_day(prices: Panel, *, iterated: bool) -> None:
    model = fitted(prices, Params(market=True, iterated=iterated))
    before = said(model, prices, 1040)
    louder = prices.variance.copy()
    louder[1019:1041, 5] *= 50
    assert not np.isclose(said(model, replace(prices, variance=louder), 1040)[0, :5], before[0, :5], rtol=1e-3).any()
    left = prices.rank.copy()
    left[1019:, 5] = 0
    quiet = [said(model, replace(prices, variance=each, rank=left), 1040)[0, :5] for each in (prices.variance, louder)]
    np.testing.assert_array_equal(*quiet)
