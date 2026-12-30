"""What the file of assumptions says, what it may not say, and what the engine is charged."""

import re
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from quantlab.config import read
from quantlab.contracts.panel import AssetKind, Panel
from quantlab.errors import ConfigError
from quantlab.portfolio.costs import Assumptions, Case, cases, charges
from quantlab.portfolio.engine import Market

FILE = Path(__file__).parents[2] / "configs/portfolio/default.toml"


@pytest.fixture(scope="module")
def assumptions() -> Assumptions:
    return read(FILE, Assumptions)


def test_the_published_file_has_a_source_for_each_group_and_the_cases_of_the_design(assumptions: Assumptions) -> None:
    assert assumptions.impact == (0.9, 0.0, 0.15)
    assert assumptions.spread == (1.0, 0.5, 2.0)
    assert assumptions.bankrupt == (0.55, 1.0)
    assert assumptions.largest_order == 0.025
    assert all(group.source.startswith("https://") for group in assumptions.groups)
    assert set(range(2008, 2027)) <= assumptions.interest.keys()  # every year that the study scores


def test_the_first_case_decides_and_the_others_change_one_thing_at_a_time(assumptions: Assumptions) -> None:
    main, *others = cases(assumptions)
    assert main == Case(impact=0.9, spread=1, bankrupt=0.55, unexplained=0)
    grid = [case for case in (main, *others) if (case.bankrupt, case.unexplained) == (0.55, 0)]
    assert {(case.impact, case.spread) for case in grid} == {(i, s) for i in (0, 0.15, 0.9) for s in (0.5, 1, 2)}
    assert len(grid) == 9
    assert [case for case in others if case not in grid] == [
        Case(impact=0.9, spread=1, bankrupt=1, unexplained=0),
        Case(impact=0.9, spread=1, bankrupt=0.55, unexplained=0.55),
    ]


def test_the_spread_depends_on_what_is_traded_and_on_the_kind(assumptions: Assumptions, small_panel: Panel) -> None:
    volume = np.array([[2e9, 2e9, 3e7, 6e6, 1e5, 0.0]])
    kinds = (AssetKind.ETF, *[AssetKind.STOCK] * 5)
    market = Market(*(np.ones((1, 6)),) * 2, np.ones((1, 6), np.bool_), volume, np.ones((1, 6)))
    day = small_panel.sessions[:1]
    charged = charges(assumptions, cases(assumptions)[0], market, kinds, day)
    np.testing.assert_allclose(charged.half_spread * 2e4, [[1, 3, 3, 10, 25, 25]])
    double = charges(assumptions, Case(impact=0, spread=2, bankrupt=0, unexplained=0), market, kinds, day)
    np.testing.assert_allclose(double.half_spread, 2 * charged.half_spread)
    assert double.impact == 0


def test_a_multiplier_reaches_every_cost_and_nothing_else(assumptions: Assumptions, small_panel: Panel) -> None:
    market = Market.of(small_panel)
    main = cases(assumptions)[0]
    once = charges(assumptions, main, market, small_panel.kinds, small_panel.sessions)
    three = charges(assumptions, main, market, small_panel.kinds, small_panel.sessions, multiplier=3)
    assert three.commission == pytest.approx(3 * once.commission)
    assert three.impact == pytest.approx(3 * once.impact)
    np.testing.assert_allclose(three.half_spread, 3 * once.half_spread)
    np.testing.assert_allclose(three.loan, 3 * once.loan)
    np.testing.assert_array_equal(three.interest, once.interest)
    assert three.largest == once.largest


def test_the_cash_earns_for_each_day_of_the_calendar_and_the_loan_too(small_panel: Panel) -> None:
    assumptions = read(FILE, Assumptions).model_copy(update={"interest": {2014: 3.6, 2015: 7.2}, "loan_bp": 36.0})
    days = np.array(["2014-12-30", "2014-12-31", "2015-01-02", "2015-01-05"], "datetime64[D]")
    ones = np.ones((4, 1))
    market = Market(ones, ones, ones > 0, ones, ones)
    charged = charges(assumptions, cases(assumptions)[0], market, (AssetKind.ETF,), days)
    np.testing.assert_allclose(charged.interest, [0, 0.0001, 0.0004, 0.0006])
    np.testing.assert_allclose(charged.loan, [0, 0.00001, 0.00002, 0.00003])


def test_a_year_without_interest_is_told_by_its_number(assumptions: Assumptions, small_panel: Panel) -> None:
    short = assumptions.model_copy(update={"interest": {2014: 0.09, 2016: 0.39}})
    with pytest.raises(ConfigError, match="2015"):
        charges(short, cases(short)[0], Market.of(small_panel), small_panel.kinds, small_panel.sessions)


def test_what_is_charged_does_not_look_ahead(assumptions: Assumptions, small_panel: Panel) -> None:
    cut = small_panel.until(500)
    main = cases(assumptions)[0]
    whole = charges(assumptions, main, Market.of(small_panel), small_panel.kinds, small_panel.sessions)
    before = charges(assumptions, main, Market.of(cut), cut.kinds, cut.sessions)
    for name in ("half_spread", "loan", "interest"):
        np.testing.assert_array_equal(getattr(whole, name)[:501], getattr(before, name))


@pytest.mark.parametrize(
    ("was", "becomes", "message"),
    [
        ("commission_bp = 1.7", "commission_bp = -1.7", "commission_bp"),
        ("commission_bp = 1.7", "commission_bp = nan", "commission_bp"),
        ("commission_bp = 1.7", 'commission_bp = "a lot"', "commission_bp"),
        ("commission_bp = 1.7", "", "commission_bp"),
        ("commission_bp = 1.7", "commission_bp = 1.7\ncomission_bp = 2", "comission_bp"),
        ("capital = 10_000_000", "capital = 0", "capital"),
        ("capital = 10_000_000", "capital = inf", "capital"),
        ("largest_order = 0.025", "largest_order = 2.5", "largest_order"),
        ("loan_bp = 25", "loan_bp = -25", "loan_bp"),
        ("impact = [0.9, 0.0, 0.15]", "impact = []", "impact"),
        ("impact = [0.9, 0.0, 0.15]", "impact = [0.9, -0.1]", "impact"),
        ("spread = [1.0, 0.5, 2.0]", "spread = [0.5, 1.0, 2.0]", "the first multiplier of the spread is 1"),
        ("bankrupt = [0.55, 1.0]", "bankrupt = [0.55, 1.5]", "bankrupt"),
        ("every = 5", "every = 0", "every"),
        ("volatility = 0.10", "volatility = 0", "volatility"),
        ("2015 = 0.13", "2015 = 1300", "interest"),
        ("2015 = 0.13", "last = 0.13", "interest"),
        ("traded = 0 ", "traded = 1 ", "no group takes"),
        ("spread_bp = 25", "spread_bp = -25", "spread_bp"),
        ('kind = "etf"', 'kind = "bond"', "kind"),
        ("[rules]", "[rules", "default.toml"),
    ],
)
def test_a_file_that_says_something_impossible_is_refused(tmp_path: Path, was: str, becomes: str, message: str) -> None:
    text = FILE.read_text(encoding="utf-8")
    assert text.count(was) >= 1
    wrong = tmp_path / "default.toml"
    wrong.write_text(text.replace(was, becomes, 1), encoding="utf-8")
    with pytest.raises(ConfigError, match=re.escape(message)):
        read(wrong, Assumptions)


def test_the_groups_do_not_depend_on_their_order(assumptions: Assumptions, small_panel: Panel) -> None:
    turned = assumptions.model_copy(update={"groups": assumptions.groups[::-1]})
    market, main = Market.of(small_panel), cases(assumptions)[0]
    market = replace(market, volume=market.volume * np.geomspace(1e-3, 1e3, len(small_panel.assets)))
    one, other = (
        charges(each, main, market, small_panel.kinds, small_panel.sessions).half_spread
        for each in (assumptions, turned)
    )
    np.testing.assert_array_equal(one, other)
    assert len(np.unique(one)) == 4
    assert date(2014, 1, 2) == small_panel.sessions[0].item()
