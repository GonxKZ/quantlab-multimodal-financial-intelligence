"""The accounts of the simulator: what it earns, what it pays, when it trades and how much."""

import importlib
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantlab.contracts.panel import Matrix, Panel
from quantlab.portfolio.engine import NOBODY, Charges, Exits, Ledger, Market, simulate

CAPITAL = 1e6
FREE = 0.0


@dataclass(frozen=True)
class Case:
    """Everything that one simulation reads."""

    market: Market
    weights: Matrix
    charges: Charges
    exits: Exits


def a_case(seed: int, length: int = 40, width: int = 4) -> Case:
    """Short sales, days without a price, volumes that are too small, exits and every cost, all at random."""
    rng = np.random.default_rng(seed)
    shape = (length, width)
    trades = rng.random(shape) > 0.1
    weights = rng.normal(0, 0.8, shape)
    weights[rng.random(length) < 0.4] = np.nan  # a close that decides nothing
    weights[rng.random(shape) < 0.1] = np.nan  # or nothing about one asset
    volume = np.exp(rng.normal(np.log(CAPITAL) + 2, 2, shape))
    volume[rng.random(shape) < 0.05] = 0
    leaving = rng.permutation(width)[: rng.integers(width + 1)]
    return Case(
        market=Market(
            night=np.where(trades, np.exp(rng.normal(0, 0.03, shape)), 1),
            day=np.where(trades, np.exp(rng.normal(0, 0.05, shape)), 1),
            trades=trades,
            volume=volume,
            deviation=rng.uniform(0.001, 0.08, shape),
        ),
        weights=weights,
        charges=Charges(
            commission=rng.uniform(0, 0.002),
            half_spread=rng.uniform(0, 0.003, shape),
            impact=rng.uniform(0, 1.5),
            loan=rng.uniform(0, 1e-3, length),
            interest=rng.uniform(-1e-5, 2e-4, length),
            largest=rng.uniform(0.001, 0.2),
        ),
        exits=Exits(
            row=rng.integers(1, length, len(leaving)),
            column=leaving.astype(np.int64),
            paid=rng.choice([1.0, 0.45, 0.0], len(leaving)),
        ),
    )


CASES = st.builds(a_case, st.integers(0, 2**32 - 1), st.integers(2, 40), st.integers(1, 6))


def still(length: int, width: int, **changes: Any) -> Market:
    """A market where no price moves and everything fits."""
    shape = (length, width)
    given: dict[str, Any] = {
        "night": np.ones(shape),
        "day": np.ones(shape),
        "trades": np.ones(shape, np.bool_),
        "volume": np.full(shape, 1e12),
        "deviation": np.full(shape, 0.01),
    }
    return Market(**given | changes)


def without_costs(length: int, width: int, **changes: Any) -> Charges:
    free = Charges(
        commission=FREE,
        half_spread=np.zeros((length, width)),
        impact=FREE,
        loan=np.zeros(length),
        interest=np.zeros(length),
        largest=1.0,
    )
    return replace(free, **changes)


def run(case: Case) -> tuple[Ledger, Matrix]:
    return simulate(case.market, case.weights, case.charges, case.exits, CAPITAL)


def one_by_one(case: Case, capital: float) -> tuple[list[float], list[list[float]], dict[str, list[float]]]:
    """The same portfolio written again from the formulas, with loose numbers and one asset after another."""
    market, charges, length, width = case.market, case.charges, *case.weights.shape
    held, cash, values, orders = [0.0] * width, capital, [capital], [[0.0] * width]
    paid = {name: [0.0] for name in ("commission", "spread", "impact", "loan")}
    out = {
        (int(t), int(i)): float(p) for t, i, p in zip(case.exits.row, case.exits.column, case.exits.paid, strict=True)
    }
    for t in range(1, length):
        borrowed = float(charges.loan[t]) * math.fsum(-h for h in held if h < 0)
        cash = cash * (1 + float(charges.interest[t])) - borrowed
        for i in range(width):
            if (t, i) in out:
                cash += held[i] * out[t, i]
                held[i] = 0.0
            else:
                held[i] *= float(market.night[t, i])
        worth = cash + math.fsum(held)
        done = [0.0] * width
        commission = spread = impact = 0.0
        for i in range(width):
            weight = float(case.weights[t - 1, i])
            if worth <= 0:
                wanted = -held[i]
            elif math.isnan(weight):
                continue
            else:
                wanted = weight * worth - held[i]
            volume = float(market.volume[t - 1, i])
            if not market.trades[t, i] or volume == 0:
                continue
            most = charges.largest * volume
            u = min(max(wanted, -most), most)
            commission += abs(u) * charges.commission
            spread += abs(u) * float(charges.half_spread[t - 1, i])
            impact += abs(u) * charges.impact * float(market.deviation[t - 1, i]) * math.sqrt(abs(u) / volume)
            held[i] += u
            done[i] = u
        cash -= math.fsum(done) + commission + spread + impact
        for i in range(width):
            held[i] *= float(market.day[t, i])
        values.append(cash + math.fsum(held))
        orders.append(done)
        for name, amount in (("commission", commission), ("spread", spread), ("impact", impact), ("loan", borrowed)):
            paid[name].append(amount)
    return values, orders, paid


@given(CASES)
@settings(max_examples=150, deadline=None)
def test_what_is_left_is_what_was_earned_less_what_was_paid(case: Case) -> None:
    ledger, orders = run(case)
    held, gained = np.zeros(case.weights.shape[1]), 0.0
    for t in range(1, len(case.weights)):
        cash = ledger.value[t - 1] - held.sum()
        gained += cash * case.charges.interest[t]
        leaves = case.exits.column[case.exits.row == t]
        move = case.market.night[t].copy()
        move[leaves] = case.exits.paid[case.exits.row == t]
        gained += (held * (move - 1)).sum()
        held = held * move
        held[leaves] = 0
        held = held + orders[t]
        gained += (held * (case.market.day[t] - 1)).sum()
        held = held * case.market.day[t]
    scale = CAPITAL + ledger.traded.sum()
    paid = sum(series.sum() for series in ledger.costs.values())
    assert abs(ledger.value[-1] - CAPITAL - (gained - paid)) < 1e-9 * scale
    assert abs(ledger.gains.sum() - gained) < 1e-9 * scale


@given(CASES)
@settings(max_examples=150, deadline=None)
def test_a_second_implementation_agrees(case: Case) -> None:
    (ledger, ordered), (values, orders, paid) = run(case), one_by_one(case, CAPITAL)
    scale = CAPITAL + np.abs(np.asarray(orders)).sum()
    np.testing.assert_allclose(ledger.value, values, rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(ordered, orders, rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(ledger.traded, np.abs(np.asarray(orders)).sum(1), rtol=0, atol=1e-10 * scale)
    assert ledger.costs.keys() == paid.keys()
    for name, series in paid.items():
        np.testing.assert_allclose(ledger.costs[name], series, rtol=0, atol=1e-10 * scale)


@given(CASES, st.data())
@settings(max_examples=150, deadline=None)
def test_nothing_later_changes_what_was_done(case: Case, data: st.DataObject) -> None:
    """The weights, volumes, deviations and spreads of a close are used at the next open, so they are later too."""
    day = data.draw(st.integers(0, len(case.weights) - 1))
    rng = np.random.default_rng(day)
    market, charges = case.market, case.charges

    def other(values: Matrix, first: int) -> Matrix:
        changed = values.copy()
        changed[first:] = rng.uniform(0.5, 1.5, changed[first:].shape) * (np.abs(np.nan_to_num(values)).max() + 1)
        return changed

    closed = market.trades.copy()
    closed[day + 1 :] = rng.random(closed[day + 1 :].shape) > 0.5
    later = Case(
        market=Market(
            night=other(market.night, day + 1),
            day=other(market.day, day + 1),
            trades=closed,
            volume=other(market.volume, day),
            deviation=other(market.deviation, day),
        ),
        weights=other(case.weights, day),
        charges=replace(
            charges,
            half_spread=other(charges.half_spread, day),
            loan=other(charges.loan[:, None], day + 1)[:, 0],
            interest=other(charges.interest[:, None], day + 1)[:, 0],
        ),
        exits=Exits(
            row=np.where(case.exits.row > day, np.minimum(case.exits.row + 1, len(case.weights) - 1), case.exits.row),
            column=case.exits.column,
            paid=np.where(case.exits.row > day, 0.123, case.exits.paid),
        ),
    )
    (before, done), (after, redone) = run(case), run(later)
    until = slice(0, day + 1)
    np.testing.assert_array_equal(done[until], redone[until])
    for name in ("value", "gains", "traded", "asked"):
        np.testing.assert_array_equal(getattr(before, name)[until], getattr(after, name)[until])
    for name, series in before.costs.items():
        np.testing.assert_array_equal(series[until], after.costs[name][until])


@given(CASES)
@settings(max_examples=150, deadline=None)
def test_no_order_passes_the_limit_and_what_does_not_fit_is_written_down(case: Case) -> None:
    ledger, orders = run(case)
    size = np.abs(orders)
    assert (size[1:] <= case.charges.largest * case.market.volume[:-1] * (1 + 1e-12)).all()
    assert not size[~case.market.trades].any()
    assert (ledger.asked - size.sum(1) >= -1e-9 * (1 + ledger.asked)).all()


def test_an_order_waits_for_the_next_open() -> None:
    """The price doubles in every night and in every session: only the moves after the order count."""
    weights = np.full((6, 1), np.nan)
    weights[2] = 1
    market = still(6, 1, night=np.full((6, 1), 2.0), day=np.full((6, 1), 2.0))
    ledger, orders = simulate(market, weights, without_costs(6, 1), NOBODY, CAPITAL)
    assert np.flatnonzero(orders[:, 0]).tolist() == [3]
    np.testing.assert_allclose(ledger.value / CAPITAL, [1, 1, 1, 2, 8, 32])


def test_an_order_that_does_not_fit_is_cut_and_the_rest_is_told() -> None:
    weights = np.full((4, 2), np.nan)
    weights[0] = [0.5, 0.5]
    market = still(4, 2, volume=np.full((4, 2), [1e6, 1e8]))
    ledger, orders = simulate(market, weights, without_costs(4, 2, largest=0.025), NOBODY, CAPITAL)
    np.testing.assert_allclose(orders[1], [25_000, 500_000])
    assert ledger.traded[1] == pytest.approx(525_000)
    assert ledger.asked[1] == pytest.approx(1_000_000)
    assert ledger.asked[2:].sum() == 0  # nobody insists before the next decision


def test_an_asset_without_a_price_keeps_its_value_and_cannot_be_sold() -> None:
    weights = np.array([[1.0], [0.0], [np.nan], [0.0], [np.nan]])
    trades = np.array([[True], [True], [False], [False], [True]])
    night = np.array([[1.0], [1.0], [1.0], [1.0], [0.8]])  # the first price after the gap holds the whole move
    ledger, orders = simulate(still(5, 1, trades=trades, night=night), weights, without_costs(5, 1), NOBODY, CAPITAL)
    np.testing.assert_allclose(ledger.value, CAPITAL * np.array([1, 1, 1, 1, 0.8]))
    np.testing.assert_allclose(orders[:, 0], CAPITAL * np.array([0, 1, 0, 0, -0.8]))
    np.testing.assert_allclose(ledger.asked, CAPITAL * np.array([0, 1, 1, 0, 0.8]))


@pytest.mark.parametrize(
    ("paid", "left"), [(1.0, 1.0), (0.45, 0.45), (0.0, 0.0)], ids=["bought", "bankrupt", "nothing"]
)
def test_who_stops_trading_pays_the_day_after_its_last_price(paid: float, left: float) -> None:
    """Bought at its last price, bankrupt with something for its owners, and bankrupt with nothing."""
    weights = np.full((5, 1), np.nan)
    weights[0] = 1
    trades = np.array([[True], [True], [True], [False], [False]])
    exits = Exits(row=np.array([3]), column=np.array([0]), paid=np.array([paid]))
    ledger, _ = simulate(still(5, 1, trades=trades), weights, without_costs(5, 1), exits, CAPITAL)
    np.testing.assert_allclose(ledger.value, CAPITAL * np.array([1, 1, 1, left, left]))
    np.testing.assert_allclose(ledger.gains, CAPITAL * np.array([0, 0, 0, left - 1, 0]))


def test_the_money_of_who_was_bought_is_invested_again() -> None:
    weights = np.array([[0.5, 0.5], [np.nan] * 2, [0.0, 1.0], [np.nan] * 2])
    trades = np.array([[True, True], [True, True], [False, True], [False, True]])
    exits = Exits(row=np.array([2]), column=np.array([0]), paid=np.array([1.0]))
    _, orders = simulate(still(4, 2, trades=trades), weights, without_costs(4, 2), exits, CAPITAL)
    np.testing.assert_allclose(orders[3], [0, 500_000])


def test_a_short_sale_gains_when_the_price_falls_and_pays_the_loan() -> None:
    weights = np.full((3, 1), np.nan)
    weights[0] = -1
    market = still(3, 1, night=np.array([[1.0], [1.0], [0.9]]))
    charges = without_costs(3, 1, loan=np.array([0, 0, 0.001]), interest=np.array([0, 0.5, 0.01]))
    ledger, _ = simulate(market, weights, charges, NOBODY, CAPITAL)
    # interest of the first night on the capital, and of the second on the capital and on what the sale brought
    assert ledger.value[1] == pytest.approx(1.5 * CAPITAL)
    assert ledger.costs["loan"][2] == pytest.approx(0.001 * 1.5 * CAPITAL)
    assert ledger.value[2] == pytest.approx(1.5 * CAPITAL * (1 + 0.1 + 2 * 0.01 - 0.001))


def test_who_owes_more_than_it_has_closes_everything_and_never_trades_again() -> None:
    weights = np.full((6, 1), -1.0)
    market = still(6, 1, night=np.array([[1.0], [1.0], [3.0], [1.0], [1.0], [1.0]]))
    ledger, orders = simulate(market, weights, without_costs(6, 1), NOBODY, CAPITAL)
    np.testing.assert_allclose(ledger.value, CAPITAL * np.array([1, 1, -1, -1, -1, -1]))
    np.testing.assert_allclose(orders[:, 0], CAPITAL * np.array([0, -1, 3, 0, 0, 0]))


def test_without_costs_and_with_fixed_weights_it_is_buying_and_holding(small_panel: Panel) -> None:
    start = 300
    whole = Market.of(small_panel).between(start, len(small_panel.sessions) - 1)
    length, width = whole.night.shape
    whole = replace(whole, volume=np.full((length, width), 1e15))
    free = without_costs(length, width)
    grown = np.exp(np.nancumsum(small_panel.returns[start + 1 :], 0))
    one = np.zeros((length, width))
    one[:, small_panel.market] = 1  # decided again at every close
    ledger, _ = simulate(whole, one, free, NOBODY, CAPITAL)
    first = np.exp(small_panel.overnight[start + 1, small_panel.market])  # the order arrives after the first night
    np.testing.assert_allclose(ledger.value[1:] / CAPITAL, grown[:, small_panel.market] / first, rtol=1e-12)
    several = np.full((length, width), np.nan)
    several[0] = 2 * np.arange(width) / (width * (width - 1))  # decided once, and they add up to one
    ledger, _ = simulate(whole, several, free, NOBODY, CAPITAL)
    after = grown / np.exp(small_panel.overnight[start + 1])
    held = np.where(np.isfinite(small_panel.overnight[start + 1]), several[0], 0)
    left = 1 - held.sum() + (np.nan_to_num(after) * held).sum(1)
    np.testing.assert_allclose(ledger.value[1:] / CAPITAL, left, rtol=1e-12)


def test_it_agrees_with_bt() -> None:
    """Weights of one close, executed at the next one, with a cost that is a share of what is traded."""
    bt: Any = importlib.import_module("bt")  # it has no types
    rng, length, width, fee = np.random.default_rng(3), 1000, 8, 0.0007
    moves = rng.normal(0, 0.006, (length, 1)) + rng.normal(0, 1, (length, width)) * rng.uniform(0.008, 0.03, width)
    prices = 100 * np.exp(np.cumsum(moves, 0))
    weights = np.full((length, width), np.nan)
    drawn = np.abs(rng.standard_normal((length // 5, width)))
    weights[::5] = 0.9 * drawn / drawn.sum(1, keepdims=True)
    night = np.vstack([np.ones((1, width)), prices[1:] / prices[:-1]])
    ours, _ = simulate(
        still(length, width, night=night), weights, without_costs(length, width, commission=fee), NOBODY, CAPITAL
    )

    def commission(quantity: float, price: float) -> float:
        return abs(quantity) * price * fee

    days = pd.bdate_range("2010-01-04", periods=length)
    table = pd.DataFrame(prices, days, [f"a{n}" for n in range(width)])
    target = pd.DataFrame(weights, days, table.columns).shift(1).dropna(how="all")
    orders = [bt.algos.RunOnDate(*target.index), bt.algos.WeighTarget(target), bt.algos.Rebalance()]
    test = bt.Backtest(
        bt.Strategy("ours", orders),
        table,
        initial_capital=CAPITAL,
        integer_positions=False,
        commissions=commission,
        progress_bar=False,
    )
    bt.run(test)
    theirs = test.strategy.values.loc[days].to_numpy()
    assert ours.value[-1] != pytest.approx(CAPITAL, rel=0.01)  # there is something to compare
    np.testing.assert_allclose(ours.value, theirs, rtol=5e-4)


def test_the_market_of_a_panel_knows_gaps_volumes_and_deviations(small_panel: Panel) -> None:
    market = Market.of(small_panel)
    gone = small_panel.assets.index("S002")
    last = int(np.flatnonzero(np.isfinite(small_panel.returns[:, gone]))[-1])
    assert market.trades[last, gone]
    assert not market.trades[last + 1 :, gone].any()
    assert (market.night[last + 1 :, gone] == 1).all()
    np.testing.assert_allclose(market.night * market.day, np.exp(np.nan_to_num(small_panel.returns)), rtol=1e-12)
    row = 400
    np.testing.assert_allclose(market.volume[row, 0], small_panel.dollar_volume[row - 20 : row + 1, 0].mean())
    np.testing.assert_allclose(market.deviation[row, 0] ** 2, small_panel.variance[row - 20 : row + 1, 0].mean())
    assert (market.volume[last + 21 :, gone] == 0).all()  # nobody trades it any more, so nothing fits
    assert np.isfinite(market.volume).all()
    assert np.isfinite(market.deviation).all()


def test_the_market_of_a_panel_does_not_look_ahead(small_panel: Panel) -> None:
    whole, cut = Market.of(small_panel), Market.of(small_panel.until(500))
    for name in ("night", "day", "trades", "volume", "deviation"):
        np.testing.assert_array_equal(getattr(whole, name)[:501], getattr(cut, name))
