"""What a caller sends and what it gets back. There are no variables here: they are the business of the service."""

from datetime import date, datetime
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, Field

from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import HORIZONS
from quantlab.contracts.runs import Method, SpanName
from quantlab.registry.store import Entry

SYMBOL: Final = r"^[A-Z0-9][A-Z0-9.\-]{0,14}$"


def _a_level(value: float) -> float:
    if value not in LEVELS:
        raise ValueError(f"the levels are {', '.join(map(str, LEVELS))}")
    return value


def _a_horizon(value: int) -> int:
    if value not in HORIZONS:
        raise ValueError(f"the horizons are {', '.join(map(str, HORIZONS))} sessions")
    return value


class Question(Strict):
    model: str = Field(max_length=100, description="a name and an alias or a number: volatility@champion, volatility@3")
    asset: str = Field(pattern=SYMBOL, description="the symbol that it had on the day of the origin")
    origin: date = Field(description="a session of the exchange: the forecast is made at its close")
    horizons: tuple[Annotated[int, AfterValidator(_a_horizon)], ...] = Field(HORIZONS, min_length=1, max_length=3)
    levels: tuple[Annotated[float, AfterValidator(_a_level)], ...] = Field(LEVELS, min_length=1, max_length=len(LEVELS))


class Served(Strict):
    name: str
    version: int


class Data(Strict):
    version: str
    until: datetime  # last close that there is in it, which may be later than the origin


class AtLevel(Strict):
    level: float
    value: float | None


class Ahead(Strict):
    horizon: int  # sessions
    variance: float | None  # expected, of the whole horizon; nothing where the method does not say it
    quantiles: tuple[AtLevel, ...]  # of the log return over the horizon
    shortfall: tuple[AtLevel, ...]  # mean return when it falls below the quantile of that level


class Notice(Strict):
    kind: Literal["review", "old_fit"]
    detail: str


class Answer(Strict):
    model: Served
    asset: str
    asset_id: str
    origin: date
    data: Data
    forecasts: tuple[Ahead, ...]
    warnings: tuple[Notice, ...]


class Ingredient(Strict):
    model: str
    license: str
    servable: bool
    fitted_to: date


class Version(Strict):
    version: int
    created_at: datetime
    by: str
    method: Method
    parts: dict[str, Ingredient]  # by experiment, the ones that feed others included
    span: SpanName  # of the study that its runs come from
    data_version: str
    last_origin: date  # of those runs: what came later is said by the last fit
    metrics: dict[str, float]  # of its validation
    review: Entry | None  # an alarm that nobody has closed yet


class Shelf(Strict):
    """What the registry has under one name."""

    name: str
    aliases: dict[str, int]
    versions: tuple[Version, ...]
    history: tuple[Entry, ...]
