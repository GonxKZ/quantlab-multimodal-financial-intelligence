"""The portfolios of some forecasts beside the ones that follow none, and what is left of each one after paying.

It chooses no model and it is no proof of one: to forecast well and to earn money are two questions.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import sqrt
from typing import Final, Literal, Self

import numpy as np
from scipy.optimize import brentq

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import AssetKind, Days, Mask, Matrix, Panel, Rows
from quantlab.contracts.runs import Hardware, Method, SpanName
from quantlab.errors import UserError
from quantlab.portfolio.costs import Assumptions, Case, cases, charges, interest
from quantlab.portfolio.engine import Exits, Ledger, Market, simulate
from quantlab.portfolio.rules import FOLLOWERS, YEAR, Outlook, buy_and_hold, calendar, equal_weights, outlook
from quantlab.portfolio.statistics import Shape, chance, luck, overfitting, shape

Reason = Literal["bought", "bankrupt", "unexplained"]
MANY: Final = 2.0**40  # times the costs: who can pay this pays nothing


@dataclass(frozen=True, slots=True)
class Departure:
    """A company that stopped trading, and what its last notices say."""

    row: int  # first session without a price
    column: int
    reason: Reason


class Growth(Strict):
    """Per year, and in logarithms like every return of the project, because then the parts add up."""

    gross: float  # 0.10 is 10.5 % more money after a year
    costs: dict[str, float]  # commission, spread, impact and loan
    net: float  # the gross one less the costs; with zero, the money of the end is the money of the start


class Ratio(Strict):
    """Of Sharpe, per year: what the portfolio earns over its cash after costs, for each unit of risk."""

    value: float
    low: float  # the interval holds the true one 95 times out of 100
    high: float
    skewness: float  # with the kurtosis and the sessions, all that a reader needs to count the attempts in another way
    kurtosis: float  # 3 for a normal
    deflated: float | None  # chance that the true one is above the luck of all the attempts; None: it is not one


class Outcome(Strict):
    """A portfolio in one case."""

    case: Case
    growth: Growth | None  # None: it lost everything
    final: float  # value at the end, for each dollar of the start
    traded: float  # bought and sold per year, for each dollar of the portfolio
    unfilled: float  # share of the orders over the limit, counted every time that they were asked
    sharpe: Ratio | None  # None: it never moved, or it lost everything


class Portfolio(Strict):
    rule: str
    method: str | None  # None: it follows no forecast
    outcomes: tuple[Outcome, ...]  # one per case, and the first one decides
    break_even: float | None  # times all its costs that leave no growth; None: it had none before paying, or it pays 0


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
    luck: float | None  # Sharpe ratio per year that the best of them would show if none had any value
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
    def of(cls, panel: Panel, gone: Sequence[Departure], assumptions: Assumptions, first: int, last: int) -> Self:
        """From the close of the first decision to the last one. The volumes of before are already in the market."""
        return cls(
            market=Market.of(panel).between(first, last),
            kinds=panel.kinds,
            sessions=panel.sessions[first : last + 1],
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
        ledger, _ = simulate(self.market, weights, charged, exits, self.assumptions.capital)
        return ledger

    def break_even(self, weights: Matrix, case: Case) -> float | None:
        """Every cost times this leaves the portfolio with the money of the start."""

        def left(multiplier: float) -> float:
            return self.play(weights, case, multiplier).value[-1] / self.assumptions.capital - 1

        if left(0) <= 0:
            return None
        high = 1.0
        while left(high) > 0:
            high *= 2
            if high > MANY:
                return None
        return float(brentq(left, 0 if high == 1 else high / 2, high))

    def shape(self, ledger: Ledger) -> Shape | None:
        return None if _ruined(ledger) else shape(self.excess(ledger))

    def excess(self, ledger: Ledger) -> Matrix:
        """[T - 1] return of each session over the one of the cash."""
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
    dates, every = calendar(first, last, assumptions.rules.every), cases(assumptions)
    seen, held = _seen(said, dates, assumptions.rules.horizon), assets[dates]
    for each in seen.values():
        held = held & each.known  # every portfolio chooses among the same
    decided: list[tuple[str, str | None, Matrix]] = [
        ("buy_and_hold", None, buy_and_hold(held, panel.market)),
        ("equal_weights", None, equal_weights(held)),
    ]
    silent: list[str] = []
    for rule, follow in FOLLOWERS.items():
        for method, each in seen.items():
            weights = follow(each, held, panel.market, assumptions.rules)
            if weights is None:
                silent.append(f"{rule}: {method} does not forecast what it needs")
            else:
                decided.append((rule, method, weights))
    stage = Stage.of(panel, gone, assumptions, first, last)
    weights = [_between_decisions(chosen, dates - first, len(stage.sessions)) for _, _, chosen in decided]
    ledgers = [[stage.play(each, case) for case in every] for each in weights]
    shapes = [[stage.shape(ledger) for ledger in row] for row in ledgers]
    tried = [k for k, (_, method, _) in enumerate(decided) if method is not None and shapes[k][0] is not None]
    # what the best attempt would show in each case if none had any value
    against = [_luck([shapes[k][c] for k in tried]) for c in range(len(every))]
    return Comparison(
        first=stage.sessions[0].item(),
        last=stage.sessions[-1].item(),
        sessions=len(stage.sessions) - 1,
        decisions=len(dates),
        assumptions=assumptions,
        portfolios=tuple(
            Portfolio(
                rule=rule,
                method=method,
                outcomes=tuple(
                    _outcome(case, ledgers[k][c], shapes[k][c], None if method is None else against[c])
                    for c, case in enumerate(every)
                ),
                break_even=stage.break_even(weights[k], every[0]),
            )
            for k, (rule, method, _) in enumerate(decided)
        ),
        silent=tuple(silent),
        gone=tuple(
            Gone(
                asset=panel.assets[each.column],
                symbol=panel.symbols[each.column],
                since=stage.sessions[each.row].item(),
                reason=each.reason,
            )
            for each in stage.gone
            if held[dates < first + each.row, each.column].any()
        ),
        tried=len(tried),
        luck=against[0] * sqrt(YEAR) if len(tried) > 1 else None,
        overfitting=overfitting(np.stack([stage.excess(ledgers[k][0]) for k in tried], 1)) if tried else None,
    )


def _seen(said: Mapping[str, Forecast], dates: Rows, horizon: int) -> dict[str, Outlook]:
    seen: dict[str, Outlook] = {}
    for name, forecast in said.items():
        try:
            seen[name] = outlook(forecast, dates, horizon)
        except UserError as error:
            raise UserError(f"{name}: {error}") from error
    return seen


def _between_decisions(chosen: Matrix, rows: Rows, length: int) -> Matrix:
    """[T, N] with the weights of each decision in its session and NaN in the others."""
    weights = np.full((length, chosen.shape[1]), np.nan)
    weights[rows] = chosen
    return weights


def _luck(shapes: Sequence[Shape | None]) -> float:
    ratios = [each.sharpe for each in shapes if each is not None]
    return luck(float(np.std(ratios, ddof=1)), len(ratios)) if len(ratios) > 1 else 0.0


def _ruined(ledger: Ledger) -> bool:
    return bool((ledger.value <= 0).any())


def _outcome(case: Case, ledger: Ledger, found: Shape | None, against: float | None) -> Outcome:
    before = ledger.value[:-1]
    asked = float(ledger.asked.sum())
    return Outcome(
        case=case,
        growth=None if _ruined(ledger) else _growth(ledger),
        final=float(ledger.value[-1] / ledger.value[0]),
        traded=float(YEAR * np.divide(ledger.traded[1:], before, out=np.zeros(len(before)), where=before > 0).mean()),
        unfilled=1 - float(ledger.traded.sum()) / asked if asked > 0 else 0.0,
        sharpe=None if found is None else _ratio(found, against),
    )


def _growth(ledger: Ledger) -> Growth:
    before, after = ledger.value[:-1], ledger.value[1:]
    paid = np.stack([series[1:] for series in ledger.costs.values()])  # [K, T - 1] dollars
    total = paid.sum(0)
    # what the costs of a session took from its growth is shared out among them by their dollars
    shares = np.divide(paid, total, out=np.zeros(paid.shape), where=total > 0)
    costs = YEAR * (shares * np.log1p(total / after)).mean(1)
    return Growth(
        gross=float(YEAR * np.log1p(ledger.gains[1:] / before).mean()),
        costs=dict(zip(ledger.costs, costs.tolist(), strict=True)),
        net=float(YEAR * np.log(after / before).mean()),
    )


def _ratio(found: Shape, against: float | None) -> Ratio:
    (low, high), year = found.interval(), sqrt(YEAR)
    return Ratio(
        value=found.sharpe * year,
        low=low * year,
        high=high * year,
        skewness=found.skewness,
        kurtosis=found.kurtosis,
        deflated=None if against is None else chance(found, against),
    )
