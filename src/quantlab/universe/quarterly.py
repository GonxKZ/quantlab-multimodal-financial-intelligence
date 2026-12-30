"""The stocks that moved most money before each quarter started, with only what was known that day.

A list of the companies of today leaves out the ones that failed, and those are the days that matter most when the
question is the risk. Here somebody who stops trading was a member until its last session, and nobody takes it out.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

import numpy as np
import polars as pl

from quantlab import sessions
from quantlab.contracts.panel import Days
from quantlab.contracts.tables import TABLES, Table
from quantlab.universe.identity import SILENCE

SIZE: Final = 300
STAYS: Final = 375  # a member leaves below this place: without a margin, the ones at the edge come and go
WINDOW: Final = 252  # sessions before the quarter
TRADED: Final = 200  # of them with a trade, at least
PRICE: Final = 5.0  # dollars, the evening before
REPORTS_FROM: Final = date(2011, 7, 1)  # until then, most companies sent no data file and nobody can be asked for one
REPORT_AGE: Final = timedelta(days=400)
OF_A_COMPANY: Final = ("10-K", "10-Q")
OWNERS_OF_THINGS: Final = 6221  # sector of the funds that hold gold, oil or currencies, and file a 10-K like anybody


@dataclass(frozen=True, slots=True)
class Universe:
    members: pl.DataFrame  # the table `universe_member`
    ranks: pl.DataFrame  # formation, asset_id, rank, dollar_volume_median: who could be in it, members or not


def form(traded: pl.DataFrame, names: pl.DataFrame, filings: pl.DataFrame, first: date, last: date) -> Universe:
    """`traded` has asset_id, session, close and dollars. The quarters are the ones between `first` and `last`."""
    days, _ = sessions.between(first - timedelta(days=2 * WINDOW), last)
    rows = traded.sort("session", "asset_id")
    dated = rows["session"].to_numpy().astype("datetime64[D]")
    last_day = dict(rows.group_by("asset_id").agg(pl.col("session").max()).iter_rows())
    reporters = _reporters(filings)
    starts = _starts(days, first)
    members: list[pl.DataFrame] = []
    ranks: list[pl.DataFrame] = []
    inside: set[str] = set()
    for place, k in enumerate(starts):
        formation: date = days[k].item()
        window = slice(*np.searchsorted(dated, [days[k - WINDOW], days[k]]))
        ranked = _ranked(rows[window], days[k - 1].item(), _allowed(names, reporters, formation)).with_columns(
            pl.lit(formation).alias("formation")
        )
        ranks.append(ranked)
        stay = ranked.filter(pl.col("asset_id").is_in(inside) & (pl.col("rank") <= STAYS))
        enter = ranked.filter(~pl.col("asset_id").is_in(inside) & (pl.col("rank") <= SIZE)).head(SIZE - len(stay))
        chosen = pl.concat([stay, enter])
        inside = set(chosen["asset_id"])
        end: date | None = days[starts[place + 1] - 1].item() if place + 1 < len(starts) else None
        members.append(chosen.with_columns(_until(chosen["asset_id"], last_day, end, last)))
    schema = TABLES[Table.UNIVERSE_MEMBER].schema()
    return Universe(
        members=pl.concat(members)
        .with_columns(pl.col("formation").alias("valid_from"))
        .select(pl.col(name).cast(kind) for name, kind in schema.items())
        .sort("formation", "rank"),
        ranks=pl.concat(ranks),
    )


def _starts(days: Days, first: date) -> list[int]:
    """Rows of the first session of each quarter."""
    quarter = days.astype("datetime64[M]").astype(int) // 3
    new = np.flatnonzero(np.diff(quarter)) + 1
    return [int(row) for row in new if days[row] >= np.datetime64(first)]


def _reporters(filings: pl.DataFrame) -> pl.DataFrame:
    """Days when each company sent an annual or quarterly report. Who once was a fund of things never counts."""
    funds = filings.filter(pl.col("sic") == OWNERS_OF_THINGS)["cik"].unique()
    known = pl.col("available_at").dt.convert_time_zone("America/New_York").dt.date().alias("known")
    return filings.filter(pl.col("form").is_in(OF_A_COMPANY) & ~pl.col("cik").is_in(funds.implode())).select(
        "cik", known
    )


def _allowed(names: pl.DataFrame, reporters: pl.DataFrame, formation: date) -> pl.Series | None:
    """Assets of the companies that reported in the last year; None before anybody can be asked for it."""
    if formation < REPORTS_FROM:
        return None
    recent = reporters.filter(pl.col("known").is_between(formation - REPORT_AGE, formation, closed="left"))
    now = names.filter(pl.col("valid_from") < formation).sort("valid_from").group_by("asset_id").last()
    return now.filter(pl.col("cik").is_in(recent["cik"].unique().implode()))["asset_id"]


def _ranked(window: pl.DataFrame, evening: date, allowed: pl.Series | None) -> pl.DataFrame:
    money = window.group_by("asset_id").agg(
        pl.col("dollars").median().alias("dollar_volume_median"),
        pl.len().alias("days"),
        pl.col("session").last().alias("seen"),
        pl.col("close").last(),
    )
    fit = money.filter(pl.col("days") >= TRADED, pl.col("seen") == evening, pl.col("close") >= PRICE)
    if allowed is not None:
        fit = fit.filter(pl.col("asset_id").is_in(allowed.implode()))
    ordered = fit.sort("dollar_volume_median", "asset_id", descending=[True, False])
    return ordered.with_row_index("rank", 1).select("asset_id", "rank", "dollar_volume_median")


def _until(members: pl.Series, last_day: dict[str, date], end: date | None, today: date) -> pl.Series:
    """The last session of the quarter, or its own last one for who stopped trading before."""

    def each() -> Iterator[date | None]:
        for asset in members:
            stopped = last_day[asset]
            gone = stopped < (end or today) and today - stopped > SILENCE
            yield stopped if gone else end

    return pl.Series("valid_to", list(each()), pl.Date)
