"""Prices and reports written by hand, for the cases that already happened."""

from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime
from typing import cast

import polars as pl
import pytest

from quantlab import sessions
from quantlab.contracts.tables import TABLES, Table, TimeBasis

type Stretch = tuple[date, date, float]  # first and last day, and price
type Trades = Callable[[Mapping[str, Iterable[Stretch]]], pl.DataFrame]
type Filings = Callable[[Iterable[tuple[str, int, str] | tuple[str, int, str, str, int]]], pl.DataFrame]


@pytest.fixture
def trades() -> Trades:
    """One row a session. Each symbol has its own cents, so that no two series are the same by chance."""

    def made(series: Mapping[str, Iterable[Stretch]], shares: float = 1e6) -> pl.DataFrame:
        rows: list[tuple[str, date, float, float]] = []
        for number, (symbol, stretches) in enumerate(series.items()):
            for first, last, price in stretches:
                days = cast("list[date]", sessions.between(first, last)[0].tolist())
                closes = [price + number / 100 + (place % 7) / 10 for place in range(len(days))]
                rows += [(symbol, day, close, close * shares) for day, close in zip(days, closes, strict=True)]
        schema = {"symbol": pl.String, "session": pl.Date, "close": pl.Float64, "dollars": pl.Float64}
        return pl.DataFrame(rows, schema=schema, orient="row")

    return made


@pytest.fixture
def filings() -> Filings:
    """Reports as (day, company, symbol in the name of its file). The form and the sector can come after."""

    def made(reports: Iterable[tuple[str, int, str] | tuple[str, int, str, str, int]]) -> pl.DataFrame:
        rows: list[dict[str, object]] = []
        for number, (day, cik, symbol, *more) in enumerate(reports):
            moment = datetime.fromisoformat(day).replace(hour=21, tzinfo=UTC)
            form, sic = more or ("10-Q", 3711)
            rows.append(
                {
                    "accession": f"{cik:010d}-{day[2:4]}-{number:06d}",
                    "cik": cik,
                    "form": form,
                    "sic": sic,
                    "name": f"COMPANY {cik}",
                    "symbol": symbol or None,
                    "period_end": moment.date(),
                    "event_at": moment,
                    "published_at": moment,
                    "available_at": moment,
                    "time_basis": TimeBasis.EDGAR_ACCEPTED.value,
                    "is_estimated": False,
                    "source": "by hand",
                    "source_version": "1",
                }
            )
        return pl.DataFrame(rows, schema=TABLES[Table.FILING_INDEX].schema())

    return made
