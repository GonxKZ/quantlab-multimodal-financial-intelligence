"""The portfolios of some forecasts beside the ones that follow none, and what is left of each one after paying.

It chooses no model and it is no proof of one: to forecast well and to earn money are two questions.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime
from math import sqrt
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import AssetKind, Days, Mask, Matrix, Panel, Rows
from quantlab.contracts.runs import Hardware, Method, SpanName
from quantlab.errors import UserError
from quantlab.portfolio.costs import Assumptions, Case, cases, charges, interest
from quantlab.portfolio.engine import Exits, Ledger, Market, Series, simulate
from quantlab.portfolio.rules import FOLLOWERS, YEAR, Outlook, buy_and_hold, calendar, equal_weights, outlook
from quantlab.portfolio.statistics import Shape, chance, luck, overfitting, shape

Reason = Literal["bought", "bankrupt", "unexplained"]
MANY = 2.0**40  # times the costs: a portfolio that can pay this pays nothing


@dataclass(frozen=True, slots=True)
class Departure:
    """A company that stopped trading, and what its last notices say."""

    row: int  # first session without a price
    column: int
    reason: Reason


class Outcome(Strict):
    """A portfolio in one case. Everything is per year and a share of what the portfolio is worth, session by session.

    The gross result less the four costs is the net one.
    """

    case: Case
    gross: float
    costs: dict[str, float]
    net: float
    departures: float  # part of the gross result that came with who stopped trading
    traded: float  # bought and sold
    unfilled: float  # share of all the orders that did not fit
    final: float  # value at the end, for each dollar of the start


class Ratio(Strict):
    """Of Sharpe, per year, with what the portfolio earns over its cash and after costs."""

    value: float
    low: float  # the interval has the true one 95 times out of 100
    high: float
    deflated: float | None  # chance that the true one is above the luck of all the attempts; None: it is not one


class Portfolio(Strict):
    rule: str
    method: str | None  # None: it follows no forecast
    outcomes: tuple[Outcome, ...]  # one per case, and the first one decides
    break_even: float | None  # times all of its costs that leave nothing; None: it loses before paying, or never pays
    sharpe: Ratio | None  # None: it never moved, or it lost everything


class Gone(Strict):
    asset: str
    symbol: str
    since: date
    reason: Reason


class Comparison(Strict):
    """What `quantlab portfolio` publishes, without who made it and when."""

    first: date  # close of the first decision
    last: date
    sessions: int
    decisions: int
    assumptions: Assumptions
    portfolios: tuple[Portfolio, ...]
    silent: tuple[str, ...]  # rules without a portfolio, and why
    gone: tuple[Gone, ...]  # who stopped trading while a portfolio could hold it
    tried: int  # portfolios that follow a forecast
    luck: float | None  # Sharpe ratio per year that the best of them would show without any value
    overfitting: float | None  # how often the best one of half of the sessions is not above the median in the others


class Published(Strict):
    """`results/portfolio/<span>.json`."""

    schema_version: Literal[1] = 1
    command: tuple[str, ...]
    commit: str | None
    clean_tree: bool
    lock_sha256: str | None
    started_at: datetime
    seconds: float
    hardware: Hardware
    protocol_sha256: str
    data_version: str
    tables: dict[str, str]
    span: SpanName
    methods: tuple[Method, ...]
    runs: tuple[str, ...]  # whose forecasts they follow
    comparison: Comparison


@dataclass(frozen=True, slots=True)
class Stage:
    """The sessions where every portfolio plays, with all but its weights."""

    market: Market
    kinds: tuple[AssetKind, ...]
    sessions: Days
    gone: tuple[Departure, ...]
    assumptions: Assumptions

    @classmethod
    def of(cls, panel: Panel, gone: Sequence[Departure], assumptions: Assumptions, first: int, last: int) -> "Stage":
        """From the close of the first decision to the last one. The volumes of before are already in the market."""
        whole, rows = Market.of(panel), slice(first, last + 1)
        return cls(
            market=Market(**{field.name: getattr(whole, field.name)[rows] for field in fields(Market)}),
            kinds=panel.kinds,
            sessions=panel.sessions[rows],
            gone=tuple(
                Departure(each.row - first, each.column, each.reason) for each in gone if first < each.row <= last
            ),
            assumptions=assumptions,
        )

    def play(self, weights: Matrix, case: Case, multiplier: float = 1.0) -> Ledger:
        lost = {"bought": 0.0, "bankrupt": case.bankrupt, "unexplained": case.unexplained}
        exits = Exits(
            row=np.asarray([each.row for each in self.gone], np.int64),
            column=np.asarray([each.column for each in self.gone], np.int64),
            paid=np.asarray([1 - lost[each.reason] for each in self.gone], np.float64),
        )
        charged = charges(self.assumptions, case, self.market, self.kinds, self.sessions, multiplier)
        return simulate(self.market, weights, charged, exits, self.assumptions.capital)

    def break_even(self, weights: Matrix, case: Case) -> float | None:
        """Every cost times this leaves the portfolio with the capital of the start."""

        def net(multiplier: float) -> float:
            return self.play(weights, case, multiplier).value[-1] / self.assumptions.capital - 1

        if net(0) <= 0:
            return None
        high = 1.0
        while net(high) > 0:
            high *= 2
            if high > MANY:
                return None
        return float(brentq(net, 0 if high == 1 else high / 2, high))

    def excess(self, ledger: Ledger) -> Series | None:
        """[T - 1] return of each session over the one of the cash. None when nothing is left at some close."""
        if (ledger.value <= 0).any():
            return None
        return ledger.value[1:] / ledger.value[:-1] - 1 - interest(self.assumptions, self.sessions)[1:]


def compare(
    panel: Panel,
    said: Mapping[str, Forecast],
    assets: Mask,
    gone: Sequence[Departure],
    assumptions: Assumptions,
    first: int,
    last: int,
) -> Comparison:
    """From the close `first` to the close `last`, both rows of the panel. `assets` [T, N] says what may be held."""
    dates = calendar(first, last, assumptions.rules.every)
    seen, shared = _seen(said, dates, assumptions.rules.horizon), assets[dates]
    for each in seen.values():
        for given in (each.variance, each.mean):
            shared = shared if given is None else shared & np.isfinite(given)  # every portfolio chooses among the same
    decided: list[tuple[str, str | None, Matrix]] = [
        ("buy_and_hold", None, buy_and_hold(shared, panel.market)),
        ("equal_weights", None, equal_weights(shared)),
    ]
    silent: list[str] = []
    for rule, follow in FOLLOWERS.items():
        for name, each in seen.items():
            weights = follow(each, shared, panel.market, assumptions.rules)
            if weights is None:
                silent.append(f"{rule}: {name} does not forecast what it needs")
            else:
                decided.append((rule, name, weights))
    stage, every = Stage.of(panel, gone, assumptions, first, last), cases(assumptions)
    played: list[tuple[list[Ledger], float | None]] = []
    for _, _, chosen in decided:
        weights = np.full(stage.market.night.shape, np.nan)
        weights[dates - first] = chosen
        played.append(([stage.play(weights, case) for case in every], stage.break_even(weights, every[0])))
    excess = [stage.excess(ledgers[0]) for ledgers, _ in played]
    shapes = [None if returns is None else shape(returns) for returns in excess]
    trials = [k for k, (_, name, _) in enumerate(decided) if name is not None and shapes[k] is not None]
    ratios = [found.sharpe for k in trials if (found := shapes[k]) is not None]
    best = luck(float(np.std(ratios, ddof=1)), len(ratios)) if len(ratios) > 1 else 0.0
    series = [returns for k in trials if (returns := excess[k]) is not None]
    return Comparison(
        first=stage.sessions[0].item(),
        last=stage.sessions[-1].item(),
        sessions=len(stage.sessions) - 1,
        decisions=len(dates),
        assumptions=assumptions,
        portfolios=tuple(
            Portfolio(
                rule=rule,
                method=name,
                outcomes=tuple(_outcome(*each, assumptions.capital) for each in zip(every, ledgers, strict=True)),
                break_even=break_even,
                sharpe=_ratio(found, None if name is None else best),
            )
            for (rule, name, _), (ledgers, break_even), found in zip(decided, played, shapes, strict=True)
        ),
        silent=tuple(silent),
        gone=tuple(
            Gone(
                asset=panel.assets[k],
                symbol=panel.symbols[k],
                since=stage.sessions[each.row].item(),
                reason=each.reason,
            )
            for each in stage.gone
            for k in [each.column]
            if shared[dates < first + each.row, k].any()
        ),
        tried=len(trials),
        luck=best * sqrt(YEAR) if len(ratios) > 1 else None,
        overfitting=overfitting(np.stack(series, 1)) if series else None,
    )


def _seen(said: Mapping[str, Forecast], dates: Rows, horizon: int) -> dict[str, Outlook]:
    seen: dict[str, Outlook] = {}
    for name, forecast in said.items():
        try:
            seen[name] = outlook(forecast, dates, horizon)
        except UserError as error:
            raise UserError(f"{name}: {error}") from error
    return seen


def _ratio(found: Shape | None, against: float | None) -> Ratio | None:
    if found is None:
        return None
    (low, high), year = found.interval(), sqrt(YEAR)
    deflated = None if against is None else chance(found, against)
    return Ratio(value=found.sharpe * year, low=low * year, high=high * year, deflated=deflated)


def _outcome(case: Case, ledger: Ledger, capital: float) -> Outcome:
    before = ledger.value[:-1]
    alive = before > 0

    def yearly(dollars: Series) -> float:
        return float(YEAR * (dollars[1:][alive] / before[alive]).mean())

    costs = {name: yearly(paid) for name, paid in ledger.costs.items()}
    gross, size, asked = yearly(ledger.gains), np.abs(ledger.orders).sum(1), float(ledger.asked.sum())
    return Outcome(
        case=case,
        gross=gross,
        costs=costs,
        net=gross - sum(costs.values()),
        departures=yearly(ledger.exits),
        traded=yearly(size),
        unfilled=1 - float(size.sum()) / asked if asked > 0 else 0.0,
        final=float(ledger.value[-1]) / capital,
    )
