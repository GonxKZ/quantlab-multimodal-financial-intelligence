"""A portfolio, session after session: what it holds, what it orders and what it pays.

Each session has five steps. The night moves the value of what is held, the cash earns interest, and who is short pays
for the shares that it borrowed. The weights of the last close become orders at the open. An order is cut to a share of
what the asset trades in a usual session. What fits pays its costs. The session moves the rest.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Self

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import Mask, Matrix, Panel, Rows
from quantlab.rolling import trailing

type Series = NDArray[np.float64]

USUAL: Final = 21  # sessions behind the volume and the deviation of a usual session


@dataclass(frozen=True, slots=True)
class Market:
    """How prices move, and what every close knew of how much an asset trades."""

    night: Matrix  # [T, N] the open over the last price before it, with dividends and splits; 1 when it is not known
    day: Matrix  # [T, N] the close over the open
    trades: Mask  # [T, N] both moves are known: without them there is no price to buy or to sell at
    volume: Matrix  # [T, N] dollars traded in a usual session; 0 when nothing can be ordered
    deviation: Matrix  # [T, N] standard deviation of the return of a usual session

    @classmethod
    def of(cls, panel: Panel) -> Self:
        trades = np.isfinite(panel.overnight) & np.isfinite(panel.returns)
        night = np.where(trades, panel.overnight, 0.0)
        day = np.where(trades, panel.returns - panel.overnight, 0.0)
        variance = trailing(panel.variance, USUAL, least=0.5)
        # a session without a price counts as one without volume: an order never relies on trades that nobody saw
        volume = trailing(np.nan_to_num(panel.dollar_volume), USUAL)
        priced = np.isfinite(variance) & np.isfinite(volume)
        return cls(
            night=np.exp(night),
            day=np.exp(day),
            trades=trades,
            volume=np.where(priced, volume, 0.0),
            deviation=np.sqrt(np.where(priced, variance, 0.0)),
        )

    def between(self, first: int, last: int) -> Self:
        """Both rows included."""
        rows = slice(first, last + 1)
        return type(self)(
            night=self.night[rows],
            day=self.day[rows],
            trades=self.trades[rows],
            volume=self.volume[rows],
            deviation=self.deviation[rows],
        )


@dataclass(frozen=True, slots=True)
class Charges:
    """What everything costs, as a share of the dollars that it falls on."""

    commission: float  # of an order
    half_spread: Matrix  # [T, N] of an order: from the middle price to the one that somebody offers, at each close
    impact: float  # deviations that an order as large as a usual session pays; a smaller one pays its square root
    loan: Series  # [T] of what is held short, for the days since the last close
    interest: Series  # [T] of the cash, for the same days
    largest: float  # order, as a share of `Market.volume`


@dataclass(frozen=True, slots=True)
class Exits:
    """Who stops trading, and what its owners receive of the last price."""

    row: Rows  # [E] first session without a price
    column: Rows  # [E]
    paid: Series  # [E] 1 for a company that is bought at its last price, 0 for one that leaves nothing


NOBODY: Final = Exits(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))


@dataclass(frozen=True, slots=True)
class Ledger:
    """One row per session. The first is the close of the first decision, and it only has the capital."""

    value: Series  # [T] of the whole portfolio at the close
    gains: Series  # [T] of prices, exits and interest, before any cost
    costs: Mapping[str, Series]  # commission, spread, impact and loan -> [T]
    traded: Series  # [T] dollars bought and sold
    asked: Series  # [T] dollars that the weights wanted to trade, whether they fitted or not


def simulate(market: Market, weights: Matrix, charges: Charges, exits: Exits, capital: float) -> tuple[Ledger, Matrix]:
    """The accounts, and [T, N] dollars of each order: bought at the open, or sold when they are negative.

    Row t of `weights` [T, N] is decided at that close and ordered at the next open. NaN leaves an asset as it is. What
    does not fit is not ordered again until the next decision.
    """
    length, width = weights.shape
    decided = np.isfinite(weights)
    decides = decided.any(1)
    value, gains, traded, asked = np.zeros(length), np.zeros(length), np.zeros(length), np.zeros(length)
    commission, spread, impact, loan = np.zeros(length), np.zeros(length), np.zeros(length), np.zeros(length)
    orders = np.zeros((length, width))
    held, cash = np.zeros(width), capital
    value[0] = capital
    for t in range(1, length):
        # the night
        interest = cash * charges.interest[t]
        loan[t] = charges.loan[t] * np.maximum(-held, 0).sum()
        cash += interest - loan[t]
        leaves = exits.row == t
        gone = exits.column[leaves]
        moved = held * market.night[t]
        moved[gone] = held[gone] * exits.paid[leaves]
        gains[t] = interest + (moved - held).sum()
        cash += moved[gone].sum()
        moved[gone] = 0
        held = moved
        worth = cash + held.sum()
        if decides[t - 1] or worth <= 0:
            # the order; who owes more than it has does not decide any more: everything is closed
            wanted = np.where(decided[t - 1], weights[t - 1] * worth - held, 0) if worth > 0 else -held
            # the limit
            volume = market.volume[t - 1]
            most = np.where(market.trades[t], charges.largest * volume, 0)
            order = np.clip(wanted, -most, most)
            # the payment
            size = np.abs(order)
            share = np.divide(size, volume, out=np.zeros(width), where=size > 0)
            commission[t] = charges.commission * size.sum()
            spread[t] = (charges.half_spread[t - 1] * size).sum()
            impact[t] = charges.impact * (market.deviation[t - 1] * size * np.sqrt(share)).sum()
            cash -= order.sum() + commission[t] + spread[t] + impact[t]
            held = held + order
            orders[t], traded[t], asked[t] = order, size.sum(), np.abs(wanted).sum()
        # the session
        moved = held * market.day[t]
        gains[t] += (moved - held).sum()
        held = moved
        value[t] = cash + held.sum()
    costs = {"commission": commission, "spread": spread, "impact": impact, "loan": loan}
    return Ledger(value=value, gains=gains, costs=costs, traded=traded, asked=asked), orders
