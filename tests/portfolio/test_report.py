"""From forecasts to what is published: every number of the report comes from the accounts of the engine."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quantlab.config import read
from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.panel import Mask, Panel
from quantlab.errors import UserError
from quantlab.portfolio.costs import Assumptions, cases, interest
from quantlab.portfolio.report import Comparison, Departure, Portfolio, Stage, compare
from quantlab.portfolio.rules import buy_and_hold, calendar, equal_weights
from quantlab.portfolio.text import text
from quantlab.rolling import smooth

FILE = Path(__file__).parents[2] / "configs/portfolio/default.toml"
FIRST, LAST = 400, 700  # rows of the panel: S002 goes bankrupt between them


@pytest.fixture(scope="module")
def assumptions() -> Assumptions:
    return read(FILE, Assumptions)


@pytest.fixture(scope="module")
def assets(small_panel: Panel) -> Mask:
    return small_panel.members & (small_panel.rank <= 5)


def forecast(panel: Panel, decay: float, first: int = FIRST) -> Forecast:
    """The variance of an average, and a return that repeats the last one."""
    origins = np.arange(first, len(panel.sessions))
    ahead = np.array([1, 5])
    return Forecast(
        origins=origins,
        horizons=(1, 5),
        cleanliness=np.full(len(origins), Cleanliness.BUILT.value),
        variance=(smooth(panel.variance, decay)[origins][..., None] * ahead).astype(np.float32),
        mean=(np.nan_to_num(panel.returns)[origins][..., None] * ahead).astype(np.float32),
    )


def bankrupt(panel: Panel) -> Departure:
    column = panel.assets.index("S002")
    return Departure(int(np.flatnonzero(np.isfinite(panel.returns[:, column]))[-1]) + 1, column, "bankrupt")


type Run = Callable[..., Comparison]


@pytest.fixture(scope="module")
def comparison(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> Comparison:
    said = {"fast": forecast(small_panel, 0.8), "slow": forecast(small_panel, 0.97)}
    return compare(small_panel, said, assets, [bankrupt(small_panel)], assumptions, FIRST, LAST)


def of(comparison: Comparison, rule: str, method: str | None = None) -> Portfolio:
    return next(each for each in comparison.portfolios if (each.rule, each.method) == (rule, method))


def test_each_rule_follows_each_method_beside_the_two_that_follow_none(comparison: Comparison) -> None:
    assert [(each.rule, each.method) for each in comparison.portfolios] == [
        ("buy_and_hold", None),
        ("equal_weights", None),
        *(
            (rule, name)
            for rule in ("volatility_target", "inverse_variance", "return_sign")
            for name in ("fast", "slow")
        ),
    ]
    assert (comparison.sessions, comparison.decisions, comparison.tried) == (300, 60, 6)
    assert comparison.silent == ()


def test_the_net_result_is_the_gross_one_less_the_costs(comparison: Comparison) -> None:
    for portfolio in comparison.portfolios:
        assert len(portfolio.outcomes) == len(cases(comparison.assumptions))
        for outcome in portfolio.outcomes:
            assert outcome.net == pytest.approx(outcome.gross - sum(outcome.costs.values()), abs=1e-12)
            assert min(outcome.costs.values()) >= 0
            if outcome.case.impact == 0:
                assert outcome.costs["impact"] == 0


def test_the_same_portfolio_pays_more_with_dearer_costs(comparison: Comparison) -> None:
    for portfolio in comparison.portfolios:
        paid = {(each.case.impact, each.case.spread): sum(each.costs.values()) for each in portfolio.outcomes[:9]}
        assert len(paid) == 9
        for (impact, spread), cost in paid.items():
            assert cost >= max(paid[i, s] for i, s in paid if i <= impact and s <= spread) * (1 - 1e-6)


def test_the_numbers_are_the_ones_of_the_accounts(
    comparison: Comparison, small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    dates = calendar(FIRST, LAST, assumptions.rules.every)
    weights = np.full((LAST - FIRST + 1, len(small_panel.assets)), np.nan)
    known = assets[dates] & np.isfinite(small_panel.variance[dates])
    weights[dates - FIRST] = equal_weights(known)
    stage = Stage.of(small_panel, [bankrupt(small_panel)], assumptions, FIRST, LAST)
    ledger = stage.play(weights, cases(assumptions)[0])
    found = of(comparison, "equal_weights")
    returns = ledger.value[1:] / ledger.value[:-1] - 1
    main = found.outcomes[0]
    assert main.net == pytest.approx(252 * returns.mean())
    assert main.final == pytest.approx(ledger.value[-1] / assumptions.capital)
    assert main.traded == pytest.approx(252 * (np.abs(ledger.orders).sum(1)[1:] / ledger.value[:-1]).mean())
    assert main.unfilled == pytest.approx(1 - np.abs(ledger.orders).sum() / ledger.asked.sum())
    excess = returns - interest(assumptions, small_panel.sessions[FIRST : LAST + 1])[1:]
    assert found.sharpe is not None
    assert found.sharpe.value == pytest.approx(np.sqrt(252) * excess.mean() / excess.std())
    assert found.sharpe.low < found.sharpe.value < found.sharpe.high
    assert found.sharpe.deflated is None  # it is not an attempt: it was there to compare


def test_the_costs_that_leave_nothing_leave_nothing(
    comparison: Comparison, small_panel: Panel, assumptions: Assumptions
) -> None:
    weights = np.full((LAST - FIRST + 1, len(small_panel.assets)), np.nan)
    dates = calendar(FIRST, LAST, assumptions.rules.every) - FIRST
    weights[dates] = buy_and_hold(np.ones((len(dates), len(small_panel.assets)), np.bool_), small_panel.market)
    stage, main = Stage.of(small_panel, [], assumptions, FIRST, LAST), cases(assumptions)[0]
    multiplier = stage.break_even(weights, main)
    assert multiplier is not None
    assert multiplier == pytest.approx(of(comparison, "buy_and_hold").break_even)
    assert stage.play(weights, main, multiplier).value[-1] / assumptions.capital == pytest.approx(1, abs=1e-9)
    assert stage.play(weights, main, 1.01 * multiplier).value[-1] < assumptions.capital


def test_who_loses_before_paying_has_no_break_even(small_panel: Panel, assumptions: Assumptions) -> None:
    down = replace(small_panel, returns=small_panel.returns - 0.01, overnight=small_panel.overnight - 0.01)
    stage, main = Stage.of(down, [], assumptions, FIRST, LAST), cases(assumptions)[0]
    weights = np.full((LAST - FIRST + 1, len(small_panel.assets)), np.nan)
    assert stage.break_even(weights, main) is None  # it only has cash: it earns something and never pays
    weights[0] = 0
    weights[0, small_panel.market] = 1
    assert stage.break_even(weights, main) is None
    weights[0, small_panel.market] = -1  # selling short does win here, and the loan is one more cost
    multiplier = stage.break_even(weights, main)
    assert multiplier is not None
    assert stage.play(weights, main, multiplier).value[-1] == pytest.approx(assumptions.capital, rel=1e-9)


def test_the_report_tells_what_changes_when_a_bankruptcy_leaves_nothing(comparison: Comparison) -> None:
    found = of(comparison, "equal_weights")
    main, all_lost = found.outcomes[0], next(each for each in found.outcomes if each.case.bankrupt == 1)
    assert main.departures < 0
    assert all_lost.departures / main.departures == pytest.approx(1 / 0.55, rel=0.05)
    assert all_lost.net < main.net
    untouched = of(comparison, "buy_and_hold")
    assert len({each.net for each in untouched.outcomes if (each.case.impact, each.case.spread) == (0.9, 1)}) == 1
    (gone,) = comparison.gone
    assert (gone.asset, gone.symbol, gone.reason) == ("S002", "CCC", "bankrupt")
    said = text(comparison)
    assert "S002 (bankrupt)" in said
    assert "loses 100 % and not 55 %" in said
    change = next(line for line in said.splitlines()[::-1] if line.startswith("equal_weights")).split()[-1]
    assert float(change) == pytest.approx(100 * (all_lost.net - main.net), abs=0.005)


@pytest.mark.parametrize(("reason", "main", "other"), [("bought", 0, 0), ("unexplained", 0, -0.55)])
def test_the_other_two_ways_of_leaving(
    small_panel: Panel, assets: Mask, assumptions: Assumptions, reason: str, main: float, other: float
) -> None:
    left = bankrupt(small_panel)
    gone = [Departure(left.row, left.column, "bought" if reason == "bought" else "unexplained")]
    said = {"slow": forecast(small_panel, 0.97)}
    found = of(compare(small_panel, said, assets, gone, assumptions, FIRST, LAST), "equal_weights")
    lost = next(each for each in found.outcomes if each.case.unexplained == 0.55)
    assert found.outcomes[0].departures == main
    assert (lost.departures < 0) == (other < 0)


def test_what_does_not_fit_is_in_the_report(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> None:
    said = {"slow": forecast(small_panel, 0.97)}
    small = compare(small_panel, said, assets, [], assumptions.model_copy(update={"capital": 1e4}), FIRST, LAST)
    large = compare(small_panel, said, assets, [], assumptions.model_copy(update={"capital": 1e9}), FIRST, LAST)
    for one, other in zip(small.portfolios, large.portfolios, strict=True):
        assert one.outcomes[0].unfilled < 0.05
        assert other.outcomes[0].unfilled > 0.9
        line = next(line for line in text(large).splitlines()[::-1] if line.startswith(other.rule))
        assert f"{100 * other.outcomes[0].unfilled:.1f}" in line


def test_cutting_the_panel_changes_nothing_that_was_already_decided(
    small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    """The whole way, from the panel and the forecasts to the value of each close."""
    day = 560
    whole = compare(small_panel, {"slow": forecast(small_panel, 0.97)}, assets, [], assumptions, FIRST, day)
    cut = small_panel.until(day)
    alone = compare(cut, {"slow": forecast(cut, 0.97)}, assets[: day + 1], [], assumptions, FIRST, day)
    assert whole.portfolios == alone.portfolios


def test_a_method_without_returns_has_no_portfolio_of_their_sign(
    small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    said = {"calm": replace(forecast(small_panel, 0.97), mean=None)}
    found = compare(small_panel, said, assets, [], assumptions, FIRST, LAST)
    assert "return_sign" not in {each.rule for each in found.portfolios}
    assert found.silent == ("return_sign: calm does not forecast what it needs",)
    assert "Not simulated, return_sign: calm" in text(found)


def test_every_portfolio_chooses_among_what_all_the_methods_know(
    small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    whole, silent = forecast(small_panel, 0.97), forecast(small_panel, 0.8)
    assert silent.variance is not None
    column = small_panel.assets.index("S001")
    silent.variance[:, column] = np.nan
    both = compare(small_panel, {"a": whole, "b": silent}, assets, [], assumptions, FIRST, LAST)
    without = assets.copy()
    without[:, column] = False
    alone = compare(small_panel, {"a": whole}, without, [], assumptions, FIRST, LAST)
    assert of(both, "equal_weights") == of(alone, "equal_weights")
    assert of(both, "inverse_variance", "a").outcomes == of(alone, "inverse_variance", "a").outcomes


def test_a_method_that_starts_late_is_told_by_its_name(
    small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    late = {"late": forecast(small_panel, 0.97, first=FIRST + 1)}
    with pytest.raises(UserError, match=r"^late: "):
        compare(small_panel, late, assets, [], assumptions, FIRST, LAST)


def test_one_attempt_has_no_luck_and_no_choice(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> None:
    said = {"calm": replace(forecast(small_panel, 0.97), variance=None)}
    found = compare(small_panel, said, assets, [], assumptions, FIRST, LAST)
    assert (found.tried, found.luck, found.overfitting) == (1, None, None)
    ratio = of(found, "return_sign", "calm").sharpe
    assert ratio is not None
    assert ratio.deflated is not None  # the chance of being above zero


def test_the_best_rule_is_judged_with_all_the_attempts(comparison: Comparison) -> None:
    assert comparison.luck is not None
    assert comparison.luck > 0
    assert comparison.overfitting is not None
    assert 0 <= comparison.overfitting <= 1
    followers = [each.sharpe for each in comparison.portfolios if each.method]
    for ratio in followers:
        assert ratio is not None
        assert ratio.deflated is not None
        assert (ratio.deflated > 0.5) == (ratio.value > comparison.luck)
    assert "coarse" in text(comparison)


def test_what_is_published_reads_back_the_same(comparison: Comparison) -> None:
    assert Comparison.model_validate_json(comparison.model_dump_json()) == comparison
