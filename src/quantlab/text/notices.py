"""The 8-K notices: when each one was known, whose it is, and the one text that speaks for it."""

import hashlib
import logging
from datetime import time
from pathlib import Path
from typing import Final

import polars as pl

from quantlab.contracts.tables import Table, TimeBasis
from quantlab.sources._hours import next_opening, outside, stamped
from quantlab.sources._untrusted import SourceError, reading, table
from quantlab.text import cleaning
from quantlab.text.companies import listed

log = logging.getLogger(__name__)

INDEX: Final = {
    "accession_no": pl.String(),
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
BASES: Final = {
    "edgar_acceptance_proxy": TimeBasis.EDGAR_ACCEPTED.value,
    "next_business_day_dissemination": TimeBasis.EDGAR_NEXT_BUSINESS_DAY.value,
    "placeholder_acceptance": TimeBasis.NEXT_SESSION_OPEN.value,
}
PARTS_OF_A_DAY: Final = {
    "pre_market": "before_open",
    "regular_session": "in_session",
    "after_market": "after_close",
    "non_trading_day": "no_session",
}
OFFICE: Final = (time(6), time(22, 30))  # the SEC takes notices between these hours of New York
STRAY: Final = 0.001  # part of the notices that may be out of them: more would mean that the hours are of another zone

KEPT: Final = {
    "accession": pl.String(),
    "form": pl.String(),
    "filed": pl.Date(),
    "ciks": pl.List(pl.Int64()),
    "document_type": pl.String(),
    "sequence": pl.Int32(),
    "tokens": pl.List(pl.UInt32()),
}
PRESS: Final = pl.col("document_type").str.starts_with("EX-99")  # what a company attaches to say it in its own words


def index(file: Path) -> pl.DataFrame:
    """The notices of one file of the index: companies, items, and the hour at which each one was known.

    A few dozen of them have midnight in place of the hour of their acceptance. Nobody knows when those came out, so
    they wait for the session after their date.
    """
    with reading(file.name):
        rows = table(file, INDEX).collect()
        nobody_knows = pl.col("knowledge_time_basis") == "placeholder_acceptance"
        clocks = rows.filter(~nobody_knows)["accepted_at"]
        if (strays := outside(clocks, *OFFICE)) > STRAY * len(clocks):
            raise SourceError(f"{file.name}: {strays} hours of {len(clocks)} are not of an office of New York")
        everyone = pl.concat_str("cik", "co_registrant_ciks", separator=",", ignore_nulls=True).str.extract_all(r"\d+")
        return rows.select(
            pl.col("accession_no").alias("accession"),
            everyone.cast(pl.List(pl.Int64())).list.unique().list.sort().alias("ciks"),
            pl.col("items_raw").str.extract_all(r"[\d.]+").list.unique().list.sort().alias("items"),
            pl.col("market_session").replace_strict(PARTS_OF_A_DAY),
            # the day of the fact is the one that the company writes, and it can be a mistake: never after telling it
            pl.min_horizontal(pl.col("report_date").cast(pl.Datetime("us", "UTC")), "accepted_at").alias("event_at"),
            pl.when(~nobody_knows).then("accepted_at").alias("published_at"),
            pl.when(nobody_knows)
            .then(next_opening(pl.col("filing_date")))
            .otherwise("knowledge_date")
            .alias("available_at"),
            pl.col("knowledge_time_basis").replace_strict(BASES).alias("time_basis"),
            pl.col("knowledge_estimated").alias("is_estimated"),
        )


def documents(folder: Path, source: str, version: str) -> pl.DataFrame:
    """One text for each notice and each company of the list that it names, with the hour of the index.

    `folder` has the reduced files in `texts`, the index in `filings` and the tokenizer that turned words into numbers.
    """
    companies = listed()
    kept = pl.concat(_kept(file, companies) for file in sorted((folder / "texts").iterdir()))
    # the documents of a notice can be split between two files, so the choice is made again with all of them
    kept = kept.sort("accession", ~PRESS, "sequence").unique("accession", keep="first", maintain_order=True)
    kept = kept.with_columns(_texts(folder / "tokenizer.json", kept)).drop("tokens").filter(pl.col("text") != "")
    hours = pl.concat(
        index(file).join(kept, on="accession", how="semi") for file in sorted((folder / "filings").iterdir())
    )
    told = kept.join(hours.drop("ciks"), on="accession", how="left")
    if missing := told["available_at"].null_count():
        log.warning("%d notices of %d are not in the index: they wait for the next session", missing, len(told))
    waits = pl.col("available_at").is_null()
    rows = (
        told.with_columns(
            pl.col("event_at").fill_null(pl.col("filed").cast(pl.Datetime("us", "UTC"))),
            pl.col("available_at").fill_null(next_opening(pl.col("filed"))),
            pl.when(waits).then(pl.lit(TimeBasis.NEXT_SESSION_OPEN.value)).otherwise("time_basis").alias("time_basis"),
            pl.col("is_estimated").fill_null(value=True),
            document_id=pl.col("text").map_elements(_digest, pl.String),
            symbol=pl.lit(None, pl.String),
            kind=pl.lit("filing"),
        )
        .explode("ciks")
        .rename({"ciks": "cik"})
        .filter(pl.col("cik").is_in(companies))
        .sort("available_at", "accession", "cik")
        .unique(["document_id", "available_at", "cik"], keep="first", maintain_order=True)
    )
    return stamped(Table.DOCUMENT, rows, source, version)


def _kept(file: Path, companies: frozenset[int]) -> pl.DataFrame:
    """A reduced file, if it was made with a list that has every company of this one."""
    with reading(file.name):
        looked_for = {int(cik) for cik in pl.read_parquet_metadata(file)["companies"].split(",")}
        if added := len(companies - looked_for):
            raise SourceError(f"{file.name}: it was reduced without {added} companies of the list: fetch it again")
        return table(file, KEPT).collect()


def _texts(tokenizer: Path, kept: pl.DataFrame) -> pl.Series:
    from tokenizers import Tokenizer  # noqa: PLC0415 - only who builds the texts has it installed

    with reading(tokenizer.name):
        words = Tokenizer.from_file(str(tokenizer))
        if (kept["tokens"].list.max().max() or 0) >= words.get_vocab_size():  # pyright: ignore[reportOperatorIssue]
            raise SourceError(f"{tokenizer.name}: the texts have tokens that it does not know")
        said = (
            (cleaning.release if kind.startswith("EX-99") else cleaning.form)(
                words.decode(tokens.to_list(), skip_special_tokens=False)
            )
            for kind, tokens in zip(kept["document_type"], kept["tokens"], strict=True)
        )
        return pl.Series("text", said, pl.String)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
