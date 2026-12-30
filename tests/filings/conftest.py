"""Files like the ones of the publishers, with three invented companies."""

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

NEW_YORK = ZoneInfo("America/New_York")
SHARD = {
    "identifier": pl.String(),
    "tokens": pl.List(pl.Int64()),
    "accession": pl.String(),
    "form": pl.String(),
    "filing_date": pl.Date(),
    "ciks": pl.List(pl.String()),
    "sequence": pl.Int32(),
    "document_type": pl.String(),
    "n_tokens": pl.Int32(),
}
INDEX = {
    "accession_no": pl.String(),
    "form": pl.String(),
    "cik": pl.String(),
    "co_registrant_ciks": pl.String(),
    "filing_date": pl.Date(),
    "report_date": pl.Date(),
    "accepted_at": pl.Datetime("us", "UTC"),
    "knowledge_date": pl.Datetime("us", "UTC"),
    "knowledge_estimated": pl.Boolean(),
    "knowledge_time_basis": pl.String(),
    "items_raw": pl.String(),
    "market_session": pl.String(),
}

type Write = Callable[..., Path]


@pytest.fixture(scope="session")
def bytewise() -> Tokenizer:
    """One token per byte: any text comes back as it was."""
    alphabet = {letter: number for number, letter in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=alphabet, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


@pytest.fixture
def listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Write the list of companies whose texts are kept."""

    def write(*companies: int) -> None:
        file = tmp_path / "configs/text/companies.csv"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("symbol,cik\n" + "".join(f"S{n},{cik}\n" for n, cik in enumerate(companies)))
        monkeypatch.setenv("QUANTLAB_CONFIGS", str(tmp_path / "configs"))

    write(320193, 1067983)
    return write


@pytest.fixture
def shard(tmp_path: Path, bytewise: Tokenizer) -> Write:
    """Write a file of texts from what one test cares about: number of the notice, its companies, type and text."""

    def write(*documents: dict[str, Any], name: str = "texts/00005.parquet") -> Path:
        rows: list[dict[str, Any]] = []
        for number, given in enumerate(documents):
            row: dict[str, Any] = {
                "identifier": f"document-{number}",
                "accession": "0000320193-20-000001",
                "form": "8-K",
                "filing_date": date(2020, 1, 28),
                "ciks": ["0000320193"],
                "sequence": number + 1,
                "document_type": "8-K",
            } | given
            row["tokens"] = given.get("tokens", bytewise.encode(row.pop("text", "a text")).ids)
            rows.append(row | {"n_tokens": len(row["tokens"])})
        file = tmp_path / "published" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema=SHARD).write_parquet(file)
        return file

    return write


@pytest.fixture
def index(tmp_path: Path) -> Write:
    """Write a file of the index: accepted at 16:30 in New York and known at that moment, if nothing else is said."""

    def write(*notices: dict[str, Any], name: str = "filings/part-00000.parquet") -> Path:
        rows: list[dict[str, Any]] = []
        for given in notices:
            row: dict[str, Any] = {
                "accession_no": "0000320193-20-000001",
                "form": "8-K",
                "cik": "0000320193",
                "co_registrant_ciks": None,
                "filing_date": date(2020, 1, 28),
                "report_date": date(2020, 1, 28),
                "accepted_at": datetime(2020, 1, 28, 16, 30, tzinfo=NEW_YORK).astimezone(UTC),
                "knowledge_estimated": False,
                "knowledge_time_basis": "edgar_acceptance_proxy",
                "items_raw": "2.02,9.01",
                "market_session": "after_market",
            } | given
            rows.append({"knowledge_date": row["accepted_at"]} | row)
        file = tmp_path / "published" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema=INDEX).write_parquet(file)
        return file

    return write
