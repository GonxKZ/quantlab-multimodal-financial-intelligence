"""Exact rules about the prices that a forecast is going to read. With one broken, none goes out."""

from collections.abc import Iterable
from datetime import date
from typing import Final, Literal

import polars as pl

from quantlab import sessions
from quantlab.contracts.models import Strict
from quantlab.contracts.tables import TABLES, Quality, Table, TableReader
from quantlab.errors import ConfigError
from quantlab.monitoring.rules import Arrival

PRICES: Final = ("open", "high", "low", "close")
ROUNDING: Final = 1e-6  # relative: a close that is the highest price of its day may differ in the last decimal


type Kind = Literal["late", "missing", "schema", "repeated", "empty", "impossible", "thin"]


class Fault(Strict):
    kind: Kind
    detail: str


def holder(tables: TableReader, symbol: str, day: date) -> str | None:
    """Identifier of the asset that had this symbol on that day: a company may use later the one of another."""
    _, closes = sessions.between(day, day)
    if not len(closes):
        return None
    names = tables.scan(Table.ASSET_SYMBOL, sessions.instant(closes[0])).filter(
        (pl.col("symbol") == symbol) & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= day))
    )
    found = names.sort("valid_from").collect()["asset_id"].to_list()
    return found[-1] if found else None


def faults(tables: TableReader, market: str, origin: date, rules: Arrival) -> tuple[Fault, ...]:
    """What is wrong in the prices of the last sessions, as they were known at the close of `origin`.

    `market` is the symbol of the fund that trades every day: a session without it is a session that is missing.
    """
    days, closes = sessions.between(sessions.FIRST, origin)
    fund = holder(tables, market, days[-1].item())
    if fund is None:
        raise ConfigError(f"no asset is called '{market}'")
    expected: list[date] = days[-rules.sessions :].tolist()
    table = tables.scan(Table.DAILY_BAR, sessions.instant(closes[-1]))
    given, wanted = dict(table.collect_schema()), TABLES[Table.DAILY_BAR].schema()
    if given != wanted:
        names = sorted({name for name, _ in given.items() ^ wanted.items()})
        return (Fault(kind="schema", detail=f"the table of prices has changed: look at {', '.join(names)}"),)
    bars = table.filter(pl.col("session").is_between(expected[0], origin)).collect()
    of_market = bars.filter(pl.col("asset_id") == fund)
    there = set(of_market["session"].to_list())
    found: list[Fault] = []
    if origin not in there:
        last = f"the last one is {max(there)}" if there else f"there is none since {expected[0]}"
        found.append(Fault(kind="late", detail=f"the session of {origin} has not arrived: {last}"))
    gaps = [day for day in expected if day not in there and day not in rules.known_gaps and day != origin]
    if gaps:
        found.append(Fault(kind="missing", detail=f"there are no prices in {_listed(gaps)}"))
    empty = pl.any_horizontal(pl.col(*PRICES, "volume").is_null() | pl.col(*PRICES, "volume").is_nan())
    crossed = (pl.col("low") > pl.min_horizontal("open", "close") * (1 + ROUNDING)) | (
        pl.col("high") < pl.max_horizontal("open", "close") * (1 - ROUNDING)
    )
    unmarked = (pl.col("quality") & int(Quality.RANGE_INVALID)) == 0
    impossible = pl.any_horizontal(pl.col(*PRICES) <= 0) | (pl.col("volume") < 0) | (crossed & unmarked)
    exact: tuple[tuple[Kind, pl.Expr, str], ...] = (
        ("repeated", pl.struct("asset_id", "session").is_duplicated(), "there are repeated prices"),
        ("empty", empty, "there are empty prices or volumes"),
        ("impossible", impossible & ~empty, "there are prices or volumes that cannot be"),
    )
    for kind, rule, said in exact:
        if broken := bars.filter(rule)["session"].unique().sort().to_list():
            found.append(Fault(kind=kind, detail=f"{said} in {_listed(broken)}"))
    marks = of_market.filter(pl.col("session") == origin)["quality"].to_list()
    if any(mark & Quality.THIN_SESSION for mark in marks):
        found.append(Fault(kind="thin", detail=f"part of the universe has no price on {origin}: it may be arriving"))
    return tuple(found)


def _listed(days: Iterable[date], most: int = 5) -> str:
    days = list(days)
    shown = ", ".join(map(str, days[:most])) + (", …" if len(days) > most else "")
    return f"{len(days)} session{'' if len(days) == 1 else 's'}: {shown}"
