"""Which company each price belongs to, whatever symbol it had that day.

A symbol passes from one company to another, and a company changes its symbol. What does not change is the number that
the SEC gives to a company, and the name of the data file of each report says both on its date. So the series of a
symbol is cut where it stops for long or where somebody else takes it, each piece looks for its company in the reports
of its own days, and two pieces are one asset only if they have the same company.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final, NamedTuple

import polars as pl

from quantlab.contracts.tables import TABLES, Table
from quantlab.universe.lists import Lists

SILENCE: Final = timedelta(days=60)  # without a price for longer, what comes back may be something else
LAST_REPORT: Final = timedelta(days=120)  # who stops trading may still owe one
PERIODIC: Final = ("10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F", "6-K")
SAME: Final = 0.95  # of the days in common with the same closing price: it is one series under two symbols
ENOUGH: Final = 20  # days in common to say so


class Report(NamedTuple):
    """A filing whose data file has the symbol of its company in the name."""

    known: date
    cik: int
    accession: str


class Owner(NamedTuple):
    """The company behind a symbol from one day on, and the paper that says so."""

    cik: int | None
    since: date
    evidence: str


@dataclass(frozen=True, slots=True)
class Piece:
    """A stretch of days in which a symbol may be a single asset."""

    symbol: str
    first: date
    last: date
    dollars: float  # median of what it moved each day
    owners: tuple[Owner, ...]


@dataclass(frozen=True, slots=True)
class Identity:
    assets: Mapping[str, tuple[Piece, ...]]
    names: pl.DataFrame  # the table `asset_symbol`
    pieces: pl.DataFrame  # asset_id, symbol, first and last: which rows of a symbol are of each asset


def identify(traded: pl.DataFrame, filings: pl.DataFrame, lists: Lists) -> Identity:
    """`traded` has symbol, session, close and dollars, one row for each symbol and session with a trade."""
    reports = _reports(filings, lists)
    pieces = [
        Piece(symbol, first, last, dollars, _owners(symbol, first, last, reports[plain(symbol)]))
        for symbol, first, last, dollars in _stretches(_once(_cut(traded, lists), reports), lists).iter_rows()
    ]
    end = max((piece.last for piece in pieces), default=date.min)
    chains = {f"{chain[0].symbol}@{chain[0].first}": tuple(chain) for chain in _chains(pieces)}
    return Identity(chains, _names(chains, end), _intervals(chains))


def plain(symbol: str) -> str:
    """The symbol as the name of a file writes it: `BF.B` is `BFB` there."""
    return symbol.replace(".", "")


def _reports(filings: pl.DataFrame, lists: Lists) -> dict[str, list[Report]]:
    """The periodic ones, by symbol and in order. Where somebody wrote down what they do not say, that rules."""
    found: defaultdict[str, list[Report]] = defaultdict(list)
    named = (
        filings.filter(pl.col("symbol").is_not_null() & pl.col("form").str.strip_suffix("/A").is_in(PERIODIC))
        .select("symbol", pl.col("available_at").dt.convert_time_zone("America/New_York").dt.date(), "cik", "accession")
        .sort("available_at", "accession")
    )
    for symbol, known, cik, accession in named.iter_rows():
        found[symbol].append(Report(known, cik, accession))
    said = {symbol: tuple(those) for symbol, those in found.items()}
    for line in lists.classes:
        its = [report for report in said.get(line.named, ()) if line.holds(report.known)]
        found[plain(line.symbol)] = sorted({*found[plain(line.symbol)], *its})
    for line in lists.companies:
        others = [report for report in found[plain(line.symbol)] if not line.since <= report.known <= line.until]
        found[plain(line.symbol)] = sorted([*others, Report(line.since, line.cik, line.proof)])
    return found


def _cut(rows: pl.DataFrame, lists: Lists) -> pl.DataFrame:
    """Number the pieces: a new one after a long silence, and on the day when a symbol changed hands."""
    symbol, session, before = pl.col("symbol"), pl.col("session"), pl.col("session").shift(1)
    starts = (symbol != symbol.shift(1)) | (session - before > SILENCE)
    for change in lists.changes:
        starts |= (symbol == change.symbol) & (session >= change.day) & (before < change.day)
    return rows.sort("symbol", "session").with_columns(starts.fill_null(value=True).cum_sum().alias("piece"))


def _stretches(rows: pl.DataFrame, lists: Lists) -> pl.DataFrame:
    pieces = _cut(rows, lists).group_by("piece", maintain_order=True)
    return pieces.agg(
        pl.col("symbol").first().cast(pl.String),
        pl.col("session").first().alias("first"),
        pl.col("session").last().alias("last"),
        pl.col("dollars").median(),
    ).drop("piece")


def _once(numbered: pl.DataFrame, reports: Mapping[str, Sequence[Report]]) -> pl.DataFrame:
    """Take out the days that a file has twice, under the old symbol of an asset and under the new one."""
    prices = numbered.select("piece", "session", (pl.col("close") * 100).round().cast(pl.Int64).alias("cents"))
    alike: list[pl.DataFrame] = []
    for _, year in prices.group_by(pl.col("session").dt.year(), maintain_order=True):
        shared = year.filter(pl.len().over("session", "cents") > 1)
        pairs = shared.join(shared, on=["session", "cents"]).filter(pl.col("piece") < pl.col("piece_right"))
        alike.append(
            pairs.group_by("piece", "piece_right").agg(
                pl.len().alias("days"), pl.col("session").min().alias("first"), pl.col("session").max().alias("last")
            )
        )
    if not alike:
        return numbered
    several = pl.concat(alike).group_by("piece", "piece_right").agg(pl.sum("days"), pl.min("first"), pl.max("last"))
    out = pl.lit(value=False)
    for one, other, days, first, last in (
        several.filter(pl.col("days") >= ENOUGH).sort("piece", "piece_right").iter_rows()
    ):
        a, b = (numbered.filter(pl.col("piece") == piece) for piece in (one, other))
        common = a.join(b, on="session").filter(pl.col("session").is_between(first, last)).height
        if days >= SAME * common:
            repeated = one if _keeps(b, a, first, last, reports) else other
            out |= (pl.col("piece") == repeated) & pl.col("session").is_between(first, last)
    return numbered.filter(~out)


def _keeps(
    one: pl.DataFrame, other: pl.DataFrame, first: date, last: date, reports: Mapping[str, Sequence[Report]]
) -> bool:
    """Whether `one`, and not `other`, had the symbol of the asset on the days that both have.

    The one that goes on before and after; if not, the one that the reports of those days name; if they name both or
    neither, the one that stopped first, because the file went on with the new symbol.
    """

    def around(rows: pl.DataFrame) -> bool:
        return bool(rows["session"][0] < first and rows["session"][-1] > last)

    def named(rows: pl.DataFrame) -> bool:
        return any(first <= report.known <= last for report in reports.get(plain(str(rows["symbol"][0])), ()))

    for has in (around, named):
        if has(one) != has(other):
            return has(one)
    return bool((one["session"][-1], str(one["symbol"][0])) < (other["session"][-1], str(other["symbol"][0])))


def _owners(symbol: str, first: date, last: date, reports: Sequence[Report]) -> tuple[Owner, ...]:
    """The companies that the reports name while the piece lasts, one after another.

    A subsidiary, or somebody who made a mistake, files now and then under the symbol of another company: who has more
    reports stays, and any other counts only if it came before the first one or after the last one.
    """
    inside = [report for report in reports if first <= report.known <= last]
    if not inside:  # who stops trading may still owe a report
        late = [report for report in reports if last < report.known <= last + LAST_REPORT]
        inside = [report for report in late if report.cik == late[0].cik]
    by_company: defaultdict[int, list[Report]] = defaultdict(list)
    for report in inside:
        by_company[report.cik].append(report)
    kept: list[list[Report]] = []
    for those in sorted(by_company.values(), key=lambda those: (-len(those), those[0])):
        if all(_follow(those, others) or _follow(others, those) for others in kept):
            kept.append(those)
    if not kept:
        return (Owner(None, first, f"no report names {symbol} from {first} to {last}"),)
    kept.sort(key=lambda those: those[0])
    return tuple(
        Owner(those[0].cik, those[0].known if place else first, those[0].accession) for place, those in enumerate(kept)
    )


def _follow(before: Sequence[Report], after: Sequence[Report]) -> bool:
    return before[0].known < after[0].known and before[-1].known <= after[0].known


def _chains(pieces: Iterable[Piece]) -> list[list[Piece]]:
    """Pieces of the same company, one after another, are one asset.

    With another symbol, only if it took its place at once: a company may have several kinds of shares, and one that
    starts years after another one ended is not the same.
    """
    chains: list[list[Piece]] = []
    last_of: defaultdict[int, list[list[Piece]]] = defaultdict(list)  # chains, by the company of their last piece
    for piece in sorted(pieces, key=lambda piece: (piece.first, piece.symbol)):
        company = piece.owners[0].cik
        ended = [] if company is None else [chain for chain in last_of[company] if _goes_on(chain[-1], piece)]
        if company is not None and ended:
            chain = max(ended, key=lambda chain: (chain[-1].symbol == piece.symbol, chain[-1].dollars))
            last_of[company].remove(chain)
            chain.append(piece)
        else:
            chain = [piece]
            chains.append(chain)
        heir = piece.owners[-1].cik
        if heir is not None:
            last_of[heir].append(chain)
    return chains


def _goes_on(before: Piece, after: Piece) -> bool:
    return before.last < after.first and (before.symbol == after.symbol or after.first - before.last <= SILENCE)


def _names(chains: Mapping[str, Sequence[Piece]], end: date) -> pl.DataFrame:
    """The table `asset_symbol`. A name lasts until the next one, and the last one until the asset stops trading."""
    rows: list[tuple[str, int | None, str, date, date | None, str, str]] = []
    for asset, chain in chains.items():
        said = [(owner.cik, piece.symbol, owner.since, owner.evidence) for piece in chain for owner in piece.owners]
        said = [name for place, name in enumerate(said) if not place or name[:2] != said[place - 1][:2]]
        stopped = None if end - chain[-1].last <= SILENCE else chain[-1].last
        until = [*(since - timedelta(days=1) for _, _, since, _ in said[1:]), stopped]
        rows += [
            (asset, cik, symbol, since, last, "stock", evidence)
            for (cik, symbol, since, evidence), last in zip(said, until, strict=True)
        ]
    return pl.DataFrame(rows, schema=TABLES[Table.ASSET_SYMBOL].schema(), orient="row")


def _intervals(chains: Mapping[str, Sequence[Piece]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(asset, piece.symbol, piece.first, piece.last) for asset, chain in chains.items() for piece in chain],
        schema={"asset_id": pl.String, "symbol": pl.String, "first": pl.Date, "last": pl.Date},
        orient="row",
    )
