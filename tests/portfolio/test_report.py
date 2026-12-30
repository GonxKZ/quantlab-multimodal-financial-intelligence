"""From forecasts to what is published: every number of the report comes from the accounts of the engine."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quantlab.config import read
from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.panel import Mask, Matrix, Panel
from quantlab.errors import UserError
from quantlab.portfolio.costs import Assumptions, cases, interest
from quantlab.portfolio.report import Comparison, Departure, Outcome, Portfolio, Reason, Stage, compare
from quantlab.portfolio.rules import calendar, equal_weights
from quantlab.portfolio.text import text
from quantlab.provenance import modules
from quantlab.rolling import smooth

FILE = Path(__file__).parents[2] / "configs/portfolio/default.toml"
FIRST, LAST = 400, 700  # rows of the panel: S002 stops trading at 567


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


def left(panel: Panel, reason: Reason = "bankrupt") -> Departure:
    """The company of the invented market that stops trading."""
    column = panel.assets.index("S002")
    return Departure(int(np.flatnonzero(np.isfinite(panel.returns[:, column]))[-1]) + 1, column, reason)


@pytest.fixture(scope="module")
def comparison(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> Comparison:
    said = {"fast": forecast(small_panel, 0.8), "slow": forecast(small_panel, 0.97)}
    return compare(small_panel, said, assets, [left(small_panel)], assumptions, FIRST, LAST)


def of(comparison: Comparison, rule: str, method: str | None = None) -> Portfolio:
    return next(each for each in comparison.portfolios if (each.rule, each.method) == (rule, method))


def net(outcome: Outcome) -> float:
    assert outcome.growth is not None
    return outcome.growth.net


def sessions(weights: Matrix, every: int) -> Matrix:
    """The weights of each decision in its session, and nothing in the others."""
    spread = np.full((LAST - FIRST + 1, weights.shape[1]), np.nan)
    spread[calendar(FIRST, LAST, every) - FIRST] = weights
    return spread


def always(panel: Panel, weight: float) -> Matrix:
    """The same part of the money in the fund of the market at every close."""
    weights = np.zeros((LAST - FIRST + 1, len(panel.assets)))
    weights[:, panel.market] = weight
    return weights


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


def test_the_net_growth_is_the_gross_one_less_the_costs_and_the_one_of_the_money(comparison: Comparison) -> None:
    for portfolio in comparison.portfolios:
        assert [each.case for each in portfolio.outcomes] == list(cases(comparison.assumptions))
        for outcome in portfolio.outcomes:
            growth = outcome.growth
            assert growth is not None
            assert list(growth.costs) == ["commission", "spread", "impact", "loan"]
            assert min(growth.costs.values()) >= 0
            assert growth.net == pytest.approx(growth.gross - sum(growth.costs.values()), abs=1e-12)
            assert growth.net == pytest.approx(252 / 300 * math.log(outcome.final), abs=1e-12)
            assert (growth.costs["impact"] == 0) == (outcome.case.impact == 0)
            assert (growth.costs["loan"] > 0) == (portfolio.rule == "return_sign")  # the only one that sells short


def test_dearer_costs_leave_less(comparison: Comparison) -> None:
    for portfolio in comparison.portfolios:
        nets = {(each.case.impact, each.case.spread): net(each) for each in portfolio.outcomes[:9]}
        for (impact, spread), here in nets.items():
            assert all(here < other for (i, s), other in nets.items() if i <= impact and s <= spread and other != here)
        assert len(set(nets.values())) == 9


def test_the_numbers_are_the_ones_of_the_accounts(
    comparison: Comparison, small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    dates = calendar(FIRST, LAST, assumptions.rules.every)
    weights = sessions(equal_weights(assets[dates] & np.isfinite(small_panel.variance[dates])), assumptions.rules.every)
    stage = Stage.of(small_panel, [left(small_panel)], assumptions, FIRST, LAST)
    ledger = stage.play(weights, cases(assumptions)[0])
    main = of(comparison, "equal_weights").outcomes[0]
    assert main.final == pytest.approx(ledger.value[-1] / assumptions.capital)
    assert main.traded == pytest.approx(252 * (ledger.traded[1:] / ledger.value[:-1]).mean())
    assert main.unfilled == pytest.approx(1 - ledger.traded.sum() / ledger.asked.sum())
    cash = interest(assumptions, small_panel.sessions[FIRST : LAST + 1])[1:]
    excess = ledger.value[1:] / ledger.value[:-1] - 1 - cash
    ratio = main.sharpe
    assert ratio is not None
    assert ratio.value == pytest.approx(math.sqrt(252) * excess.mean() / excess.std())
    assert ratio.low < ratio.value < ratio.high
    assert ratio.deflated is None  # it is no attempt: it was there to compare


def test_every_cost_times_the_break_even_leaves_no_growth(
    comparison: Comparison, small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    said = {"fast": forecast(small_panel, 0.8), "slow": forecast(small_panel, 0.97)}
    checked = 0
    for portfolio in comparison.portfolios:
        times = portfolio.break_even
        if times is None:
            growth = portfolio.outcomes[0].growth
            assert growth is not None
            assert growth.gross < 0.01  # it had nothing to pay with
            continue
        dearer = assumptions.model_copy(
            update={
                "commission_bp": times * assumptions.commission_bp,
                "loan_bp": times * assumptions.loan_bp,
                "impact": (times * assumptions.impact[0],),
                "groups": tuple(
                    group.model_copy(update={"spread_bp": times * group.spread_bp}) for group in assumptions.groups
                ),
            }
        )
        again = compare(small_panel, said, assets, [left(small_panel)], dearer, FIRST, LAST)
        assert net(of(again, portfolio.rule, portfolio.method).outcomes[0]) == pytest.approx(0, abs=1e-9)
        checked += 1
    assert checked >= 2


def test_who_grows_nothing_before_paying_has_no_break_even(small_panel: Panel, assumptions: Assumptions) -> None:
    down = replace(small_panel, returns=small_panel.returns - 0.01, overnight=small_panel.overnight - 0.01)
    stage, main = Stage.of(down, [], assumptions, FIRST, LAST), cases(assumptions)[0]
    assert stage.break_even(always(down, 0), main) is None  # all in cash: it grows and never pays
    assert stage.break_even(always(down, 1), main) is None
    times = stage.break_even(always(down, -1), main)  # selling short does win here
    assert times is not None
    assert stage.play(always(down, -1), main, times).value[-1] == pytest.approx(assumptions.capital, rel=1e-9)


def test_the_report_tells_what_changes_when_a_bankruptcy_leaves_nothing(comparison: Comparison) -> None:
    (gone,) = comparison.gone
    assert (gone.asset, gone.symbol, gone.reason) == ("S002", "CCC", "bankrupt")
    lines = text(comparison).splitlines()
    assert "S002 (CCC)" in next(line for line in lines if "bankrupt" in line)
    table = lines[next(n for n, line in enumerate(lines) if "loses 100 % and not 55 %" in line) :]
    for portfolio in comparison.portfolios:
        main, worse = portfolio.outcomes[0], next(each for each in portfolio.outcomes if each.case.bankrupt == 1)
        change = 100 * (net(worse) - net(main))
        # only who held it loses more, and who sold it short gains more
        assert (change < 0) if portfolio.rule in ("equal_weights", "inverse_variance") else True
        assert (change == 0) if portfolio.rule in ("buy_and_hold", "volatility_target") else True
        line = next(line for line in table if line.split()[:-1] == [portfolio.rule, *filter(None, [portfolio.method])])
        assert float(line.split()[-1]) == pytest.approx(change, abs=0.005001)


def test_three_ways_of_leaving(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> None:
    """Bought at the last price, bankrupt, and without an explanation: what each one takes from who held it."""
    said = {"slow": forecast(small_panel, 0.97)}
    found = {
        reason: of(
            compare(small_panel, said, assets, [left(small_panel, reason)], assumptions, FIRST, LAST), "equal_weights"
        )
        for reason in ("bought", "bankrupt", "unexplained")
    }
    bought = net(found["bought"].outcomes[0])
    assert {net(each) for each in found["bought"].outcomes if (each.case.impact, each.case.spread) == (0.9, 1)} == {
        bought
    }
    assert net(found["unexplained"].outcomes[0]) == bought  # nobody knows, so the first case loses nothing
    lost = net(found["bankrupt"].outcomes[0])
    assert lost < bought - 0.01
    other = next(each for each in found["unexplained"].outcomes if each.case.unexplained == 0.55)
    assert net(other) == pytest.approx(lost, rel=1e-12)
    assert net(next(each for each in found["bankrupt"].outcomes if each.case.bankrupt == 1)) < lost - 0.01


def test_what_does_not_fit_is_in_the_report(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> None:
    said, gone = {"slow": forecast(small_panel, 0.97)}, [left(small_panel)]
    small, large = (
        compare(small_panel, said, assets, gone, assumptions.model_copy(update={"capital": money}), FIRST, LAST)
        for money in (1e4, 1e9)
    )
    for one, other in zip(small.portfolios, large.portfolios, strict=True):
        assert one.outcomes[0].unfilled < 0.05
        assert other.outcomes[0].unfilled > 0.8
        assert any(
            f"{100 * other.outcomes[0].unfilled:.1f}" in line.split()
            for line in text(large).splitlines()
            if line.startswith(other.rule)
        )


def test_who_cannot_pay_is_told_as_ruined(small_panel: Panel, assets: Mask, assumptions: Assumptions) -> None:
    absurd = assumptions.model_copy(update={"impact": (0.9, 1e6)})
    said = {"slow": forecast(small_panel, 0.97)}
    found = compare(small_panel, said, assets, [left(small_panel)], absurd, FIRST, LAST)
    for portfolio in found.portfolios:
        outcome = next(each for each in portfolio.outcomes if each.case.impact == 1e6)
        assert (outcome.growth, outcome.sharpe) == (None, None)
        assert outcome.final < 0
    assert "ruined" in text(found)
    found = compare(small_panel, said, assets, [], absurd.model_copy(update={"impact": (1e6,)}), FIRST, LAST)
    assert (found.tried, found.luck, found.overfitting) == (0, None, None)
    assert Comparison.model_validate_json(found.model_dump_json()) == found
    assert text(found).count("ruined") == 8 * len(found.portfolios)


def test_cutting_the_panel_changes_nothing_that_was_already_decided(
    small_panel: Panel, assets: Mask, assumptions: Assumptions
) -> None:
    """The whole way, from the panel and the forecasts to the report."""
    day, gone = 600, [left(small_panel)]
    whole = compare(small_panel, {"slow": forecast(small_panel, 0.97)}, assets, gone, assumptions, FIRST, day)
    cut = small_panel.until(day)
    alone = compare(cut, {"slow": forecast(cut, 0.97)}, assets[: day + 1], gone, assumptions, FIRST, day)
    assert whole == alone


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
    for one, other in zip(
        of(both, "inverse_variance", "a").outcomes, of(alone, "inverse_variance", "a").outcomes, strict=True
    ):
        assert (one.growth, one.traded) == (other.growth, other.traded)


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
    ratio = of(found, "return_sign", "calm").outcomes[0].sharpe
    assert ratio is not None
    assert ratio.deflated is not None
    assert (ratio.deflated > 0.5) == (ratio.value > 0)  # alone, it is the chance of being above the cash


def test_the_best_rule_is_judged_with_all_the_attempts(comparison: Comparison) -> None:
    assert comparison.luck is not None
    assert comparison.luck > 0
    assert comparison.overfitting is not None
    assert 0 <= comparison.overfitting <= 1
    for portfolio in comparison.portfolios:
        ratio = portfolio.outcomes[0].sharpe
        assert ratio is not None
        if portfolio.method is not None:
            assert ratio.deflated is not None
            assert (ratio.deflated > 0.5) == (ratio.value > comparison.luck)
    assert "rough" in text(comparison)


def test_what_is_published_reads_back_the_same(comparison: Comparison) -> None:
    assert Comparison.model_validate_json(comparison.model_dump_json()) == comparison


def test_the_package_knows_neither_the_tables_nor_who_speaks() -> None:
    """Whoever wants a simulation brings a panel, some forecasts and the list of who left."""
    needed = modules("quantlab.portfolio.text")
    assert {name.split(".")[1] for name in needed if "." in name} == {"contracts", "errors", "portfolio", "rolling"}
    assert "quantlab.contracts.tables" not in needed
