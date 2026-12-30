"""Coverage tests against `arch` and `statsmodels`, and their exact behaviour when the model is right or wrong."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest
from arch.univariate import backtest
from scipy import stats

from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.panel import Matrix
from quantlab.evaluation import calibration
from quantlab.evaluation.calibration import christoffersen, dynamic_quantile, kupiec

sm: Any = import_module("statsmodels.api")  # it has no types


@pytest.fixture(scope="module")
def returns() -> Matrix:
    """The series of the study that found out which sign `arch` expects: 1000 days of a Student t with variance one."""
    return np.random.default_rng(1).standard_t(5, 1000) * np.sqrt(3 / 5)


def test_arch_expects_a_loss_and_we_a_return(returns: Matrix) -> None:
    """With the sign of ours, `arch` counts the days without an excess and says nothing about it."""
    quantile = np.full(1000, -2.2)
    passed = (returns < quantile).astype(np.float64)
    ours = kupiec(passed, 0.01)
    assert passed.sum() == 17
    assert ours.statistic == pytest.approx(4.091, abs=1e-3)
    assert ours.p == pytest.approx(0.0431, abs=1e-4)
    right, wrong = (backtest.kupiec_pof(returns, sign * quantile, 0.01) for sign in (-1, 1))
    assert ours.statistic == pytest.approx(float(right.stat), rel=1e-9)
    assert int(np.sum(backtest.var_exceptions(returns, quantile))) == 982
    assert float(wrong.stat) > 8000


@pytest.mark.parametrize("quantile", [-2.2, -1.5, -9.0])
def test_kupiec_and_christoffersen_are_the_ones_of_arch(returns: Matrix, quantile: float) -> None:
    passed = (returns < quantile).astype(np.float64)
    loss = np.full(1000, -quantile)
    apart, together = christoffersen(passed, 0.01)
    expected = backtest.christoffersen_independence(returns, loss)
    both = backtest.christoffersen_conditional_coverage(returns, loss, 0.01)
    assert apart.statistic == pytest.approx(float(expected.stat), abs=1e-9)
    assert (together.statistic, together.p) == pytest.approx((float(both.stat), float(both.pval)), abs=1e-9)


def test_the_dynamic_quantile_is_a_regression(returns: Matrix) -> None:
    quantile = -2 - 0.3 * np.abs(np.roll(returns, 1))
    hit = (returns < quantile) - 0.025
    lags = np.column_stack([hit[4 - j : 1000 - j] for j in range(1, 5)])
    x = np.column_stack([np.ones(996), quantile[4:], lags])
    fitted = sm.OLS(hit[4:], x).fit().fittedvalues
    expected = float(hit[4:] @ fitted) / (0.025 * 0.975)
    found = dynamic_quantile((returns < quantile).astype(np.float64), quantile, 0.025)
    assert found.statistic == pytest.approx(expected, rel=1e-9)
    assert found.p == pytest.approx(stats.chi2.sf(expected, 6), rel=1e-9)


def test_a_hole_joins_no_days(returns: Matrix) -> None:
    """An asset that was out for a quarter: its last day before it and the first one after it are not neighbours."""
    passed = np.zeros(400)
    passed[[99, 300]] = 1
    whole, _ = christoffersen(np.delete(passed, slice(100, 300)), 0.01)
    passed[100:300] = np.nan
    apart, _ = christoffersen(passed, 0.01)
    assert whole.statistic > 5  # two excesses in a row
    assert apart.statistic < 1
    quantile = np.full(400, -2.0) - 0.01 * returns[:400]
    assert np.isfinite(dynamic_quantile(passed, quantile, 0.01).p)


@pytest.mark.parametrize(
    ("alpha", "sessions", "accepted", "false_alarm", "half_more", "double"),
    [
        (0.01, 250, (1, 6), 0.09476, 0.10760, 0.24273),
        (0.01, 487, (2, 9), 0.07100, 0.20567, 0.51069),
        (0.01, 1519, (9, 23), 0.05482, 0.42722, 0.90005),
        (0.025, 250, (3, 11), 0.07440, 0.23564, 0.59871),
        (0.025, 487, (7, 19), 0.06249, 0.37196, 0.84387),
        (0.025, 1519, (27, 50), 0.04825, 0.80734, 0.99922),
    ],
)
def test_kupiec_accepts_what_was_calculated(
    alpha: float, sessions: int, accepted: tuple[int, int], false_alarm: float, half_more: float, double: float
) -> None:
    """Exact, from the binomial distribution: with few days it lets a model with twice the excesses through."""

    def with_excesses(many: int) -> float:
        passed = np.zeros(sessions)
        passed[:many] = 1
        return kupiec(passed, alpha).p

    low, high = accepted
    kept = [many for many in range(sessions // 5) if with_excesses(many) >= 0.05]
    assert (kept[0], kept[-1]) == (low, high)
    for real, expected in ((alpha, false_alarm), (1.5 * alpha, half_more), (2 * alpha, double)):
        inside = stats.binom.cdf(high, sessions, real) - stats.binom.cdf(low - 1, sessions, real)
        assert 1 - inside == pytest.approx(expected, abs=1e-5)


def test_the_shortfall_test_is_zero_for_a_right_model_and_negative_for_a_short_one() -> None:
    """The limit of Acerbi and Szekely for 250 days at 2.5 % is -0.7: one right model in twenty is below it."""
    alpha, days, times = 0.025, 250, 20_000
    y = np.random.default_rng(2).standard_normal((times, days))
    quantile = float(stats.norm.ppf(alpha))
    shortfall = -float(stats.norm.pdf(quantile)) / alpha
    right = np.asarray([calibration.shortfall_test(d, d < quantile, np.full(days, shortfall), alpha) for d in y[:4000]])
    assert right.mean() == pytest.approx(0, abs=0.02)
    assert np.mean(right < -0.7) == pytest.approx(0.05, abs=0.01)
    short = [calibration.shortfall_test(d, d < 0.8 * quantile, np.full(days, 0.8 * shortfall), alpha) for d in y[:1000]]
    assert np.mean(short) < -0.7


def test_the_share_of_a_central_interval_is_read_between_two_levels() -> None:
    """There is no quantile at 25 %: it is halfway between the ones at 20 % and 30 %."""
    quantiles = np.tile(stats.norm.ppf(LEVELS), (1, 1))
    low, high = calibration.central(quantiles, 0.5)
    assert low[0] == pytest.approx((stats.norm.ppf(0.2) + stats.norm.ppf(0.3)) / 2)
    assert high[0] == pytest.approx(-low[0])
    for share, level in ((0.8, 0.1), (0.9, 0.05), (0.98, 0.01)):
        low, high = calibration.central(quantiles, share)
        assert (low[0], high[0]) == pytest.approx((stats.norm.ppf(level), -stats.norm.ppf(level)))
    with pytest.raises(ValueError, match=r"0\.99"):
        calibration.central(quantiles, 0.99)


def test_every_outcome_has_a_place_and_a_right_distribution_fills_them_as_promised() -> None:
    quantiles = np.tile(stats.norm.ppf(LEVELS), (100_000, 1))
    outcome = np.random.default_rng(3).standard_normal(100_000)
    place = calibration.places(outcome, quantiles)
    assert len(calibration.MASSES) == 16
    assert calibration.MASSES.sum() == pytest.approx(1)
    np.testing.assert_allclose(np.bincount(place, minlength=16) / 100_000, calibration.MASSES, atol=0.005)
    assert calibration.places(np.asarray([-9.0, 0.0, 9.0]), quantiles[:3]).tolist() == [0, 7, 15]


def test_the_probability_of_a_limit_is_read_from_the_quantiles() -> None:
    quantiles = np.tile(0.02 * stats.norm.ppf(LEVELS), (5, 1))
    limit = 0.02 * np.asarray([-3.0, -1.0, 0.0, 0.7, 2.9])
    np.testing.assert_allclose(calibration.probability_below(limit, quantiles), stats.norm.cdf(limit / 0.02), rtol=1e-6)
    flat = np.zeros((1, 15))
    assert calibration.probability_below(np.asarray([0.1]), flat)[0] == pytest.approx(1)
    assert calibration.probability_below(np.asarray([-0.1]), flat)[0] == pytest.approx(0)
    assert np.isnan(calibration.probability_below(np.asarray([np.nan]), quantiles[:1])).all()


def test_the_groups_of_a_reliability_diagram_say_what_was_promised_and_what_came() -> None:
    probability = np.asarray([0.004, 0.006, 0.04, 0.041, 0.9])
    happened = np.asarray([False, False, True, False, True], np.bool_)
    groups = calibration.reliability(probability, happened, (0.0, 0.01, 0.05, 1.0))
    assert [(g.rows, g.promised, g.came) for g in groups] == [
        (2, pytest.approx(0.005), 0),
        (2, pytest.approx(0.0405), 0.5),
        (1, 0.9, 1),
    ]
