"""What each rule holds, and that none of them needs to know what comes next."""

from collections.abc import Callable

import numpy as np
import pytest

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.panel import Compact, Mask, Matrix
from quantlab.errors import UserError
from quantlab.portfolio.costs import Rules
from quantlab.portfolio.rules import FOLLOWERS, Outlook, buy_and_hold, calendar, equal_weights, outlook

RULES = Rules(every=5, horizon=5, volatility=0.10, most=1.0)
NAN = np.nan


def said(rows: int = 30, assets: int = 3, **given: Compact) -> Forecast:
    """Horizons of 1 and 5 sessions, from row 10 on."""
    origins = np.arange(10, 10 + rows)
    return Forecast(origins, (1, 5), np.full(rows, Cleanliness.BUILT.value), **given)


def test_decisions_follow_a_calendar_and_leave_one_session_to_execute_them() -> None:
    assert calendar(10, 21, 5).tolist() == [10, 15, 20]
    assert calendar(10, 20, 5).tolist() == [10, 15]  # nothing opens after the last close
    assert calendar(10, 11, 5).tolist() == [10]


def test_an_outlook_is_what_was_said_at_those_closes_for_one_session() -> None:
    variance = np.arange(30 * 3 * 2, dtype=np.float32).reshape(30, 3, 2)
    seen = outlook(said(variance=variance, mean=-variance), np.array([10, 15]), 5)
    assert seen.variance is not None
    assert seen.mean is not None
    np.testing.assert_allclose(seen.variance, variance[[0, 5], :, 1] / 5)
    np.testing.assert_allclose(seen.mean, -variance[[0, 5], :, 1] / 5)
    silent = outlook(said(), np.array([10]), 1)
    assert (silent.variance, silent.mean) == (None, None)


@pytest.mark.parametrize(
    ("dates", "horizon", "message"),
    [([10], 21, "21 sessions ahead"), ([9], 5, "first decision"), ([12, 40], 5, "last decision")],
)
def test_a_method_that_does_not_reach_is_refused(dates: list[int], horizon: int, message: str) -> None:
    with pytest.raises(UserError, match=message):
        outlook(said(), np.asarray(dates), horizon)


def test_the_exposure_to_the_market_falls_when_more_volatility_is_expected() -> None:
    yearly = np.array([[0.05, 1.0, 1.0], [0.20, 1.0, 1.0], [0.40, 1.0, 1.0], [NAN, 1.0, 1.0], [0.0, 1.0, 1.0]])
    seen = Outlook(variance=yearly**2 / 252, mean=None)
    weights = FOLLOWERS["volatility_target"](seen, np.ones((5, 3), np.bool_), 0, RULES)
    assert weights is not None
    np.testing.assert_allclose(weights[:, 0], [1, 0.5, 0.25, NAN, 1])  # it never borrows, and silence changes nothing
    np.testing.assert_allclose(weights[[0, 1, 2, 4], 1:], 0)
    assert np.isnan(weights[3]).all()


def test_twice_the_variance_is_half_the_weight() -> None:
    variance = np.array([[1.0, 2.0, 4.0], [1.0, NAN, 1.0], [1.0, 0.0, 1.0], [NAN, NAN, NAN]])
    there = np.array([[True] * 3, [True] * 3, [True] * 3, [True] * 3])
    weights = FOLLOWERS["inverse_variance"](Outlook(variance, None), there, 0, RULES)
    assert weights is not None
    np.testing.assert_allclose(weights, [[4 / 7, 2 / 7, 1 / 7], [0.5, 0, 0.5], [0.5, 0, 0.5], [NAN] * 3])
    outside = FOLLOWERS["inverse_variance"](Outlook(variance, None), there & [True, True, False], 0, RULES)
    assert outside is not None
    np.testing.assert_allclose(outside[0], [2 / 3, 1 / 3, 0])


def test_the_sign_buys_what_should_rise_and_sells_what_should_fall() -> None:
    mean = np.array([[0.1, -0.2, 0.0], [NAN, 0.1, 0.1], [NAN, NAN, NAN]])
    weights = FOLLOWERS["return_sign"](Outlook(None, mean), np.ones((3, 3), np.bool_), 0, RULES)
    assert weights is not None
    np.testing.assert_allclose(weights, [[1 / 3, -1 / 3, 0], [0, 0.5, 0.5], [NAN] * 3])


def test_the_two_portfolios_that_follow_nobody() -> None:
    there = np.array([[True, True, False], [False, False, False]])
    np.testing.assert_allclose(equal_weights(there), [[0.5, 0.5, 0], [NAN] * 3])
    np.testing.assert_allclose(buy_and_hold(there, 1), [[0, 1, 0], [0, 1, 0]])


@pytest.mark.parametrize("rule", FOLLOWERS.values(), ids=FOLLOWERS)
def test_a_method_that_does_not_say_what_a_rule_needs_has_no_portfolio(
    rule: Callable[[Outlook, Mask, int, Rules], Matrix | None],
) -> None:
    assert rule(Outlook(None, None), np.ones((2, 3), np.bool_), 0, RULES) is None


@pytest.mark.parametrize("rule", FOLLOWERS.values(), ids=FOLLOWERS)
def test_a_decision_does_not_read_the_next_ones(
    rule: Callable[[Outlook, Mask, int, Rules], Matrix | None],
) -> None:
    rng = np.random.default_rng(0)
    numbers, there = rng.normal(0, 1, (8, 3)), rng.random((8, 3)) > 0.2
    whole = rule(Outlook(numbers**2, numbers), there, 0, RULES)
    cut = rule(Outlook(numbers[:5] ** 2, numbers[:5]), there[:5], 0, RULES)
    assert whole is not None
    assert cut is not None
    np.testing.assert_array_equal(whole[:5], cut)
    assert (np.nan_to_num(np.abs(whole)).sum(1) <= 1 + 1e-12).all()  # nobody borrows to buy
