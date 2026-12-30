"""What `configs/portfolio` takes for granted, the cases that are always shown together, and what each one charges."""

from itertools import product
from typing import Annotated, Final, Self

import numpy as np
from pydantic import Field, model_validator

from quantlab.contracts.models import Strict
from quantlab.contracts.panel import AssetKind, Days, Matrix
from quantlab.errors import ConfigError
from quantlab.portfolio.engine import Charges, Market, Series

BASIS_POINT: Final = 1e-4
BASIS: Final = 360  # days of the year for a rate of the money market, which also earns on weekends

type Share = Annotated[float, Field(ge=0, le=1)]
type Factor = Annotated[float, Field(ge=0)]
type Percent = Annotated[float, Field(ge=-10, le=100)]


class Group(Strict):
    """Assets whose bid and ask are about as far apart."""

    kind: AssetKind | None = None  # None: any
    traded: float = Field(ge=0)  # dollars of a usual session from which an asset belongs to it
    spread_bp: float = Field(ge=0, le=10_000)
    source: str = Field(min_length=1)


class Rules(Strict):
    every: int = Field(ge=1)  # sessions between two decisions
    horizon: int = Field(ge=1)  # of the forecast that they follow
    volatility: float = Field(gt=0, le=10)  # per year, that the exposure to the market pursues
    most: float = Field(gt=0, le=10)  # exposure to the market


class Assumptions(Strict):
    """A file under `configs/portfolio`. The first number of a list decides, and the others go beside it."""

    capital: float = Field(gt=0)
    commission_bp: float = Field(ge=0, le=10_000)
    largest_order: float = Field(gt=0, le=1)
    loan_bp: float = Field(ge=0, le=100_000)
    impact: tuple[Factor, ...] = Field(min_length=1)
    spread: tuple[Factor, ...] = Field(min_length=1)
    bankrupt: tuple[Share, ...] = Field(min_length=1)
    unexplained: tuple[Share, ...] = Field(min_length=1)
    rules: Rules
    groups: tuple[Group, ...]
    interest: dict[int, Percent]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if self.spread[0] != 1:
            raise ValueError("the first multiplier of the spread is 1: the one that decides is the one of the groups")
        if not any(group.traded == 0 and group.kind is None for group in self.groups):
            raise ValueError("no group takes the assets that hardly trade: one needs `traded = 0` and no kind")
        return self


class Case(Strict):
    """One answer to what nobody knows."""

    impact: float
    spread: float  # times the one of the groups
    bankrupt: float  # share of the last price that is lost
    unexplained: float


def cases(assumptions: Assumptions) -> tuple[Case, ...]:
    """The one that decides, every pair of impact and spread, and then each loss of who stops trading."""
    first = Case(
        impact=assumptions.impact[0],
        spread=assumptions.spread[0],
        bankrupt=assumptions.bankrupt[0],
        unexplained=assumptions.unexplained[0],
    )
    costs = [{"impact": i, "spread": s} for i, s in product(assumptions.impact, assumptions.spread)]
    losses = [{"bankrupt": loss} for loss in assumptions.bankrupt] + [
        {"unexplained": u} for u in assumptions.unexplained
    ]
    return tuple(dict.fromkeys(first.model_copy(update=changes) for changes in (*costs, *losses)))


def charges(
    assumptions: Assumptions,
    case: Case,
    market: Market,
    kinds: tuple[AssetKind, ...],
    sessions: Days,
    multiplier: float = 1.0,
) -> Charges:
    """`multiplier` raises every cost at once, to see how many times over a portfolio could pay them."""
    return Charges(
        commission=multiplier * assumptions.commission_bp * BASIS_POINT,
        half_spread=multiplier * case.spread * _spread(assumptions, market.volume, kinds) / 2,
        impact=multiplier * case.impact,
        loan=multiplier * assumptions.loan_bp * BASIS_POINT * _years(sessions),
        interest=interest(assumptions, sessions),
        largest=assumptions.largest_order,
    )


def _spread(assumptions: Assumptions, volume: Matrix, kinds: tuple[AssetKind, ...]) -> Matrix:
    """[T, N] between bid and ask, as a share of the price, with what was known of the volume at each close."""
    out = np.zeros(volume.shape)
    # the last group that takes an asset stays: the one with more volume, and the one of its kind before the general one
    for group in sorted(assumptions.groups, key=lambda group: (group.traded, group.kind is not None)):
        belongs = np.array([group.kind in (None, kind) for kind in kinds], np.bool_)
        out[(volume >= group.traded) & belongs] = group.spread_bp * BASIS_POINT
    return out


def interest(assumptions: Assumptions, sessions: Days) -> Series:
    """[T] what a dollar of cash earns from one close to the next, with every day of the calendar between them."""
    years = (sessions.astype("datetime64[Y]").astype(np.int64) + 1970).tolist()
    if missing := sorted(set(years) - assumptions.interest.keys()):
        raise ConfigError(f"[interest] does not say what the cash earned in {', '.join(map(str, missing))}")
    return np.asarray([assumptions.interest[year] / 100 for year in years]) * _years(sessions)


def _years(sessions: Days) -> Series:
    """[T] since the last close, in years of the money market. Nothing before the first one."""
    return np.diff(sessions, prepend=sessions[:1]).astype(np.float64) / BASIS
