"""Schemas of the stored tables and the reader that every consumer receives."""

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import IntFlag, StrEnum
from typing import Final, Protocol

import polars as pl

UTC_INSTANT: Final = pl.Datetime("us", "UTC")


class TimeBasis(StrEnum):
    """Where `available_at` comes from."""

    SESSION_CLOSE = "session_close"
    EDGAR_ACCEPTED = "edgar_accepted"
    EDGAR_NEXT_BUSINESS_DAY = "edgar_next_business_day"
    OFFICIAL_SCHEDULE = "official_schedule"
    VINTAGE_MONTH_END = "vintage_month_end"
    NEXT_SESSION_OPEN = "next_session_open"
    ARCHIVE_COMMIT = "archive_commit"


class Quality(IntFlag):
    """Defects of one daily bar. A flagged row is kept, and results are given with and without it."""

    WEAK_COVERAGE_2018 = 1
    RANGE_INVALID = 2
    SPLIT_UNCONFIRMED = 4
    QUARANTINED = 8
    BACKFILLED = 16
    THIN_SESSION = 32
    OPEN_UNRELIABLE = 64
    SPIN_OFF = 128


class Table(StrEnum):
    SYMBOL_BAR = "symbol_bar"  # as each source publishes it, by symbol
    DAILY_BAR = "daily_bar"  # cleaned, by asset
    CORPORATE_ACTION = "corporate_action"
    ASSET_SYMBOL = "asset_symbol"
    UNIVERSE_MEMBER = "universe_member"
    MACRO_OBSERVATION = "macro_observation"
    FILING_INDEX = "filing_index"
    FILING_EVENT = "filing_event"
    FUNDAMENTAL_FACT = "fundamental_fact"
    DOCUMENT = "document"
    TEXT_VECTOR = "text_vector"


@dataclass(frozen=True, slots=True)
class TableSpec:
    """`columns` leaves out the seven time and origin columns, which every timed table also has."""

    columns: Mapping[str, pl.DataType]
    key: tuple[str, ...]
    year_of: str  # column whose year names the partition
    timed: bool = True
    either: tuple[str, ...] = ()  # columns of the key where one of them is enough

    def schema(self) -> dict[str, pl.DataType]:
        return {**self.columns, **TIME_COLUMNS} if self.timed else dict(self.columns)


TIME_COLUMNS: Final[Mapping[str, pl.DataType]] = {
    "event_at": UTC_INSTANT,
    "published_at": UTC_INSTANT,
    "available_at": UTC_INSTANT,
    "time_basis": pl.String(),
    "is_estimated": pl.Boolean(),
    "source": pl.String(),
    "source_version": pl.String(),
}

OUTCOMES: Final = (Table.DAILY_BAR, Table.CORPORATE_ACTION, Table.ASSET_SYMBOL, Table.UNIVERSE_MEMBER)

_BAR: Final[dict[str, pl.DataType]] = {
    "session": pl.Date(),
    **dict.fromkeys(("open", "high", "low", "close", "volume"), pl.Float64()),
}

TABLES: Final[Mapping[Table, TableSpec]] = {
    Table.SYMBOL_BAR: TableSpec({"symbol": pl.String(), **_BAR}, ("symbol", "session", "source"), "session"),
    Table.DAILY_BAR: TableSpec(
        {"asset_id": pl.String(), **_BAR, "quality": pl.UInt16()}, ("asset_id", "session"), "session"
    ),
    Table.CORPORATE_ACTION: TableSpec(
        {
            "asset_id": pl.String(),
            "ex_date": pl.Date(),
            "kind": pl.String(),  # split, dividend or spin_off
            "factor": pl.Float64(),  # new price over old price, 1 for a dividend; NaN leaves that night without a value
            "cash": pl.Float64(),  # in the shares that there are after a split of the same day
            "confirmed": pl.Boolean(),
        },
        ("asset_id", "ex_date", "kind"),
        "ex_date",
    ),
    Table.ASSET_SYMBOL: TableSpec(
        {
            "asset_id": pl.String(),
            "cik": pl.Int64(),
            "symbol": pl.String(),
            "valid_from": pl.Date(),
            "valid_to": pl.Date(),
            "asset_type": pl.String(),  # stock or etf
            "evidence": pl.String(),
        },
        ("asset_id", "valid_from"),
        "valid_from",
        timed=False,
    ),
    Table.UNIVERSE_MEMBER: TableSpec(
        {
            "formation": pl.Date(),
            "asset_id": pl.String(),
            "rank": pl.Int16(),
            "dollar_volume_median": pl.Float64(),
            "valid_from": pl.Date(),
            "valid_to": pl.Date(),
        },
        ("formation", "asset_id"),
        "formation",
        timed=False,
    ),
    Table.MACRO_OBSERVATION: TableSpec(
        {"series_id": pl.String(), "value": pl.Float64()}, ("series_id", "event_at", "available_at"), "available_at"
    ),
    Table.FILING_INDEX: TableSpec(
        {
            "accession": pl.String(),
            "cik": pl.Int64(),
            "form": pl.String(),
            "sic": pl.Int32(),
            "name": pl.String(),
            "symbol": pl.String(),
            "period_end": pl.Date(),
        },
        ("accession",),
        "available_at",
    ),
    Table.FILING_EVENT: TableSpec(
        {"accession": pl.String(), "item": pl.String(), "cik": pl.Int64(), "market_session": pl.String()},
        ("accession", "item", "cik"),  # one row per company: a group files a single notice for several of its companies
        "available_at",
    ),
    Table.FUNDAMENTAL_FACT: TableSpec(
        {
            "cik": pl.Int64(),
            "accession": pl.String(),
            "tag": pl.String(),
            "period_end": pl.Date(),
            "quarters": pl.Int16(),
            "unit": pl.String(),
            "value": pl.Float64(),
        },
        ("accession", "tag", "period_end", "quarters", "unit"),
        "available_at",
    ),
    Table.DOCUMENT: TableSpec(
        {
            "document_id": pl.String(),  # sha256 of the text
            "cik": pl.Int64(),  # of a filing
            "symbol": pl.String(),  # of a headline, which names no company number
            "kind": pl.String(),  # filing or headline
            "accession": pl.String(),
            "text": pl.String(),
        },
        ("document_id", "available_at", "cik", "symbol"),
        "available_at",
        either=("cik", "symbol"),
    ),
    Table.TEXT_VECTOR: TableSpec(
        {
            "document_id": pl.String(),
            "encoder": pl.String(),
            "encoder_cutoff": pl.Date(),
            "max_tokens": pl.Int32(),
            "vector": pl.List(pl.Float32),
        },
        ("document_id", "encoder", "max_tokens"),
        "encoder_cutoff",
        timed=False,
    ),
}


class TableReader(Protocol):
    """One version of the data. The only way in for features, universe, models and the service."""

    @property
    def version(self) -> str:
        """Name of the release: which version of each table goes with which."""
        ...

    @property
    def versions(self) -> Mapping[Table, str]:
        """Digest of each table. A run stores the ones that it read: a change in any other does not make it stale."""
        ...

    def scan(self, table: Table, known_by: datetime) -> pl.LazyFrame:
        """Rows with `available_at <= known_by`, without order.

        In tables that are not timed, `valid_from` plays that part and a later `valid_to` is returned empty:
        the end of an interval is also news.
        """
        ...


def truth(versions: Mapping[Table, str]) -> str:
    """Digest of the tables that decide the outcomes. Two runs are scored together only when it is the same."""
    return hashlib.sha256("\n".join(versions[table] for table in OUTCOMES).encode()).hexdigest()


class TableError(ValueError):
    """A frame that breaks its contract. The message names the rule and the number of rows."""


def check(table: Table, frame: pl.DataFrame) -> pl.DataFrame:
    """Return `frame` unchanged, or raise `TableError`."""
    spec = TABLES[table]
    if dict(frame.schema) != spec.schema():
        differences = set(frame.schema.items()) ^ set(spec.schema().items())
        raise TableError(f"{table}: unexpected schema in {sorted({name for name, _ in differences})}")
    needed = [column for column in spec.key if column not in spec.either]
    rules: dict[str, pl.Expr] = {"empty key": pl.any_horizontal(pl.col(column).is_null() for column in needed)}
    if spec.either:
        rules["empty key"] |= pl.all_horizontal(pl.col(column).is_null() for column in spec.either)
    rules["repeated key"] = pl.struct(spec.key).is_duplicated()
    if spec.timed:
        rules["no available_at"] = pl.col("available_at").is_null()
        rules["used before it happened"] = pl.col("event_at") > pl.col("available_at")
        rules["used before it was published"] = pl.col("published_at") > pl.col("available_at")
        rules["unknown time_basis"] = ~pl.col("time_basis").is_in([basis.value for basis in TimeBasis])
    counts = frame.select(rule.fill_null(value=False).sum().alias(name) for name, rule in rules.items()).row(
        0, named=True
    )
    if broken := {name: count for name, count in counts.items() if count}:
        raise TableError(f"{table}: {broken}")
    return frame


class MemoryTables:
    """Reader over frames in memory: the synthetic world and most tests use it."""

    def __init__(self, frames: Mapping[Table, pl.DataFrame], version: str) -> None:
        self._frames = {table: check(table, frame) for table, frame in frames.items()}
        self._version = version
        self._digests: dict[Table, str] | None = None

    @property
    def version(self) -> str:
        return self._version

    @property
    def versions(self) -> Mapping[Table, str]:
        if self._digests is None:
            self._digests = {table: _digest(frame) for table, frame in self._frames.items()}
        return self._digests

    def scan(self, table: Table, known_by: datetime) -> pl.LazyFrame:
        return visible(table, self._frames[table].lazy(), known_by)


def _digest(frame: pl.DataFrame) -> str:
    """Of the values, row by row: the same rows in another order are another table for it."""
    return hashlib.sha256(frame.hash_rows().to_numpy().tobytes()).hexdigest()


def visible(table: Table, rows: pl.LazyFrame, known_by: datetime) -> pl.LazyFrame:
    """The rule of `TableReader.scan`, in one place, for every reader."""
    if TABLES[table].timed:
        return rows.filter(pl.col("available_at") <= known_by)
    names = TABLES[table].columns
    if "valid_from" not in names:
        return rows
    day = known_by.date()
    return rows.filter(pl.col("valid_from") <= day).with_columns(
        pl.when(pl.col("valid_to") <= day).then(pl.col("valid_to")).alias("valid_to")
    )


def concatenate(table: Table, frames: Iterable[pl.DataFrame]) -> pl.DataFrame:
    """Join frames of one table and check the result, empty input included."""
    return check(table, pl.concat([pl.DataFrame(schema=TABLES[table].schema()), *frames]))
