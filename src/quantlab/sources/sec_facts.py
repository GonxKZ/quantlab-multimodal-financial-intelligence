"""What each 10-K and 10-Q says about the accounts of its company, since the moment when it could be read.

A report repeats some figures of a year before, and a later one may tell them again with another value. Every row keeps
the report it comes from, so nothing here is ever corrected backwards.
"""

import re
from collections.abc import Iterator, Mapping
from hashlib import file_digest, sha1
from http import HTTPStatus
from pathlib import Path
from typing import Final

import httpx
import polars as pl

from quantlab import download
from quantlab.config import environment
from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table, TimeBasis
from quantlab.errors import ConfigError
from quantlab.sources._hours import NEW_YORK, OPENING, at, stamped
from quantlab.sources._untrusted import LARGEST, SourceError, member, reading

SITE: Final = "https://www.sec.gov/files/dera/data/financial-statement-data-sets"
PIECE = 2**25  # bytes of a table in memory at once: the largest takes 900 millions
TAGS: Final = (  # what `quantlab.features.fundamentals` reads. Not every company calls the same thing by the same name
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "NetIncomeLoss",
    "ProfitLoss",
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "InterestAndDividendIncomeOperating",
)
YEAR: Final = 4  # quarters: a figure of a longer period adds several years
# `prevrpt` is also there and says whether the report was corrected later. It is not read, so it can reach no table
REPORT: Final = {
    "adsh": pl.String(),
    "cik": pl.Int64(),
    "form": pl.String(),
    "filed": pl.String(),
    "accepted": pl.String(),
}
FIGURE: Final = {
    "adsh": pl.String(),
    "tag": pl.String(),
    "version": pl.String(),
    "ddate": pl.String(),
    "qtrs": pl.Int64(),
    "uom": pl.String(),
    "segments": pl.String(),
    "coreg": pl.String(),
    "value": pl.Float64(),
}
# quarter, moment of its copy in the Internet Archive and SHA-1 that the archive gives: the SEC gives none
COPIES: Final = """
2009q1 20260414145344 6aac619f3897fa1ad02804b9031f9a4a7a6adb72
2009q2 20260414145720 ca5582d7fc3333a1fa21de39078b6f28c93f6481
2009q3 20260414145621 4a4d6147a2c06d58bd7d53ba34e9313ab2727c94
2009q4 20260414151010 4e4f2bb796755ff7e77c6e9dfec9d645da0c978f
2010q1 20260414145354 4b1962a53db1100c37f58bf07311d067040ece7e
2010q2 20260414151535 28d43699f9f5db51559e61e8b0ec0cda2c70f562
2010q3 20260414145733 260ee4da8f716bb820d7b272a7419c12ae7f14a2
2010q4 20260414150122 987f510203bc4a78cdda19a993fdc24fc6aec68d
2011q1 20260414151220 588f6a8b8af1b168f85baec795c8751335f81771
2011q2 20260414151522 c39cd17235861f7da3d921fdee832b7d3726d780
2011q3 20260414151009 a06de431b0b085bea3dff29be09c82e168da47ba
2011q4 20260115074248 81d139c589aec4b4b1c5df1f1c0158eda1b76b70
2012q1 20260115074625 9abb721d41a69642d7135ab4b8c1613ae363f07f
2012q2 20261031163334 28d642489b888da4974f39dc90991a0ade56c06a
2012q3 20260115075446 bd9435cdb102237cf884a1a691f2782d480f9963
2012q4 20260115074433 33b12fa7a80c904f1ff7da331039d344c9c1441d
2013q1 20260115074438 084a3c2c5bfcf6c071736f9388b5f0698b7bf15b
2013q2 20260115075227 b169183412403a8d416c082bbeb7fa71354c23ad
2013q3 20261031163334 6eaa9d9edfed1b2d02515d0a3ea425b77c130943
2013q4 20260115074308 cae8ecb8fe108cff245ac42277dd3619a20b2dc6
2014q1 20260115075345 de3e0cfb480f7bbee0955e5c01fdcffb4704d75e
2014q2 20261031163334 d708181d7df4b9351d63f5ec8b8bbf636e5dc581
2014q3 20260517013745 490d91a38cdf57a9332e917b171061b1dc161834
2014q4 20260115075427 5a34cf86f349c25d26c48f0e6fa65eaa822fe19d
2015q1 20261205110949 267934e858b3f169f02a1511a9b6bbc8c4392d13
2015q2 20260115074808 e1d233d7754c7a028f8762ee2b4ea8dbb19f494a
2015q3 20260516234105 1e65e662bace69d5d40938f4625ab78b2260cfb6
2015q4 20260115074436 e9f2876645754fb082c4c1a0130bff9dac83eeed
2016q1 20260115074244 2d2dffe4af31b517e979f96e1f56e20396c1d806
2016q2 20260115074858 843ffee1cd5d29ba7fa49060c7d1e090aadb1fdf
2016q3 20260115074432 288b249f8dbfd518f3b5897db988e49034f183fa
2016q4 20260702145344 e1e787cc5b055edd5abaffd18b1ac7c2af6b6b71
2017q1 20260115074935 ef5dcadc4834bc4e8f2f23b91348851df8f83484
2017q2 20260721200326 30b996f1a74dcacf918ef2dd29930dc34cfb0804
2017q3 20260115074722 6f7619680c2c96d241c458b90d1149c824e86461
2017q4 20260115074622 6fe64c8b796313ce77db2e52d9be49c973da7406
2018q1 20260115075055 8f34ac7eef04738f82932ec78e1caa4be8d717a9
2018q2 20260115074250 2cfb60616ae15d96665ed06d96a934496573afe9
2018q3 20260526145903 226f6b75b3cdbd550f6a19418d8c0cf293aea304
2018q4 20260115075303 ce0d5e633c570f6a6a91933180290c43da5aa98b
2019q1 20260115074857 2f0e524ba2a8a255360f7e46c0fbcf63271fe140
2019q2 20260115074821 b3ff00992d0cbc4a2f0cce71eb13e77e76a84cc0
2019q3 20260115074553 addf702746d19f2cdaa188467c27b61148e08a94
2019q4 20260414145847 2afe46da8b5f446e992a6713b69cca20b4d40e36
2020q1 20261031163334 995b404689f54d8dde96fd91db59b8a306c02328
2020q2 20261031163334 745ea05fe0e90c72ed34ac2f96aecc01993616c6
2020q3 20260414150048 88b91d0cb1cab359ad6dcea378d08ece9c7579bf
2020q4 20260115075248 49aefb859da569a9d75f435aef3c22aca575ea28
2021q1 20260115075321 3cce7b64c7520976d199dd2c4cc96bb168d906fe
2021q2 20260115075029 d7ba0e8211133383be7eac82577840695952d29e
2021q3 20260414151249 2a56e8ecebe87109855d6ab4985c9acdcb77655e
2021q4 20260115075059 45d1b4bc71f6b5021eebf1bb266ed963bd159aea
2022q1 20260115074834 d3ab3eb33c2e79f1d4dd9d054e7ba5ce91dcdf00
2022q2 20261005001910 8a533f2cd69ff36a54e9449a3cdfd98c50baff46
2022q3 20260919143323 a5ed0571392bda9b4fbdbec7db90442688319b41
2022q4 20261005001906 462ff11230db30ce88b3645d5935abe72a7398ef
2023q1 20261005001905 9b1f5c7058e9833c80dfda8a04b379a561196b54
2023q2 20261005001853 8eb2ca785b39d144371695acf864de89d8366088
2023q3 20261005001853 fdcbd665150c8effe2437f782b8f6973959d561a
2023q4 20261031163334 6a1f97b85222f1fe38dbcf0473600aa4efdec112
2024q1 20261005001849 30fbe30c872c2fd70fb944735a0abda80b8dd22f
2024q2 20261005001848 e0712a13e5814fac3a42b0fa7d95a3c78713b331
2024q3 20261005001848 5a2e12cb870795b19375f68ead5a4545322953b6
2024q4 20261005001845 1475b14348b569ebfd2bd56844cdd9028400845a
2025q1 20261005001842 016c35bf4ca26922a5d38e8630beb56668dd3201
2025q2 20261005001839 b08f7d9f85aad44ebcf949b7152d0d91a1048058
2025q3 20261005001838 a664b4c61e2270ca5c8821e3e044ecbed502c99e
2025q4 20261005001837 c909b1960e3b11721ce5fa85a836315254a84604
2026q1 20261005001837 cf9512fd5ac99415d3b1dd63200e09647421909d
2026q2 20261005001837 dd478143d6df70cb2b120eaef3605b2cc04734af
2026q3 20261031163334 4cf328a854770f5b02d133109036936060d7767d
"""


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    """A frame for each quarter, with the figures in dollars of the whole company."""
    moments = {quarter: moment for quarter, moment, _ in _copies()}
    seen = pl.DataFrame(schema={"adsh": pl.String()})
    for file in sorted(folder.glob("*.zip")):
        with reading(file.name):
            reports = _reports(file).join(seen, on="adsh", how="anti")
            seen = pl.concat([seen, reports.select("adsh")])
            rows = _figures(file, reports)
        version = moments.get(file.stem, "www.sec.gov")
        yield Table.FUNDAMENTAL_FACT, stamped(Table.FUNDAMENTAL_FACT, rows, "sec_facts", version)


def _reports(file: Path) -> pl.DataFrame:
    """Number, company and hours of each 10-K and 10-Q.

    What arrives late in the day usually gets the date of the next business day, and nobody sees it until then. The hour
    from which that happens has thousands of exceptions, so the date that the SEC wrote decides. A report whose date is
    older than its arrival was sent again, and its arrival decides.
    """
    rows = pl.concat(_pieces(file, "sub.txt", REPORT)).filter(pl.col("form").str.contains("^10-[KQ]"))
    arrived = pl.col("accepted").str.to_datetime("%Y-%m-%d %H:%M:%S%.f", time_unit="us")
    dated = rows.with_columns(arrived, pl.col("filed").str.to_date("%Y%m%d"))
    if any(dated.null_count().row(0)):
        raise SourceError(f"{file.name}: a report of sub.txt comes without its number, company or date")
    waits = pl.col("filed") > pl.col("accepted").dt.date()
    read = pl.col("accepted").dt.replace_time_zone(NEW_YORK, ambiguous="latest").dt.convert_time_zone("UTC")
    return dated.select(
        "adsh",
        "cik",
        pl.col("accepted").dt.month_end().dt.date().alias("month"),
        read.alias("published_at"),
        pl.when(waits).then(at(pl.col("filed"), OPENING)).otherwise(read.dt.offset_by("1m")).alias("available_at"),
        pl.when(waits)
        .then(pl.lit(TimeBasis.EDGAR_NEXT_BUSINESS_DAY.value))
        .otherwise(pl.lit(TimeBasis.EDGAR_ACCEPTED.value))
        .alias("time_basis"),
        waits.alias("is_estimated"),
    ).unique("adsh", keep="first", maintain_order=True)


def _figures(file: Path, reports: pl.DataFrame) -> pl.DataFrame:
    """What those reports say with the chosen tags. A date is the end of a month: the source rounds it."""
    kept = [
        piece.filter(
            pl.col("tag").is_in(TAGS),
            pl.col("version").str.starts_with("us-gaap/"),  # a company may give the same name to something else
            pl.col("uom") == "USD",
            pl.col("qtrs").is_between(0, YEAR),
            pl.col("segments").is_null() & pl.col("coreg").is_null(),  # neither a part of the company nor a subsidiary
            pl.col("value").is_not_null(),
        ).join(reports, on="adsh")
        for piece in _pieces(file, "num.txt", FIGURE)
    ]
    rows = pl.concat(kept).with_columns(pl.col("ddate").str.to_date("%Y%m%d").alias("period_end"))
    if not rows["value"].is_finite().all():
        raise SourceError(f"{file.name}: num.txt has a figure that is not a number")
    return (
        rows.filter(pl.col("period_end") <= pl.col("month"))  # a later one can only be a mistake of the company
        .sort("version", descending=True, maintain_order=True)
        .unique(["adsh", "tag", "period_end", "qtrs"], keep="first", maintain_order=True)
        .with_columns(
            pl.min_horizontal(pl.col("period_end").cast(pl.Datetime("us", "UTC")), "published_at").alias("event_at")
        )
        .rename({"adsh": "accession", "qtrs": "quarters", "uom": "unit"})
    )


def _pieces(file: Path, name: str, columns: Mapping[str, pl.DataType]) -> Iterator[pl.DataFrame]:
    """The rows of one table of the zip, a few at a time and only with those columns."""
    with member(file, name) as content:
        header = content.readline(PIECE).decode().rstrip("\r\n").split("\t")
        if missing := sorted(set(columns) - set(header)):
            raise SourceError(f"{file.name}: {name} does not have the columns {', '.join(missing)}")
        schema = {column: columns.get(column, pl.String()) for column in header}
        rest = b""
        while chunk := content.read(PIECE):
            lines, _, rest = (rest + chunk).rpartition(b"\n")
            if len(rest) > PIECE or not lines:
                raise SourceError(f"{file.name}: {name} has a line that never ends")
            yield _parsed(lines, schema, columns)
        if rest:
            yield _parsed(rest, schema, columns)


def _parsed(lines: bytes, schema: Mapping[str, pl.DataType], columns: Mapping[str, pl.DataType]) -> pl.DataFrame:
    places = [place for place, column in enumerate(schema) if column in columns]
    return pl.read_csv(lines, separator="\t", quote_char=None, has_header=False, schema=schema, columns=places)


def direct(quarter: str, folder: Path) -> RawFile:
    """Ask the SEC itself for a quarter that the archive does not have yet, and say which line its card needs.

    It has never been tried: the SEC refuses whoever does not leave a contact, and nobody has given one. The contact is
    the one in `QUANTLAB_SEC_CONTACT`, and only the SEC receives it.
    """
    if not re.fullmatch(r"\d{4}q[1-4]", quarter):
        raise ConfigError(f"{quarter!r} is not a quarter: write it like 2026q4")
    contact = environment().sec_contact
    if contact is None:
        raise ConfigError("the SEC only answers to who leaves a contact: set QUANTLAB_SEC_CONTACT to download from it")
    url, place = f"{SITE}/{quarter}.zip", folder / f"{quarter}.zip"
    folder.mkdir(parents=True, exist_ok=True)
    received = place.with_suffix(".part")
    headers = {"User-Agent": contact.get_secret_value()}
    try:
        with (  # a redirection is not followed: it would take the contact to somebody else
            httpx.Client(transport=download.TRANSPORT, headers=headers, timeout=60) as client,
            client.stream("GET", url) as response,
        ):
            if response.status_code != HTTPStatus.OK:
                raise download.DownloadError(f"{url}: {response.status_code}")
            with received.open("wb") as out:
                for chunk in response.iter_bytes():
                    out.write(chunk)
                    if out.tell() > LARGEST:
                        raise download.DownloadError(f"{url}: it is much larger than any other quarter")
        with reading(place.name):
            _reports(received)
        received.replace(place)
    except httpx.TransportError as error:
        raise download.DownloadError(f"{url}: {type(error).__name__}") from error
    finally:
        received.unlink(missing_ok=True)
    with place.open("rb") as content:
        # nosemgrep: python.lang.security.insecure-hash-algorithms.insecure-hash-algorithm-sha1
        return RawFile(
            name=place.name, url=url, sha1=file_digest(content, lambda: sha1(usedforsecurity=False)).hexdigest()
        )


def _copies() -> Iterator[tuple[str, str, str]]:
    for line in COPIES.split("\n")[1:-1]:
        quarter, moment, digest = line.split()
        yield quarter, moment, digest


SPEC = SourceSpec(
    card=SourceCard(
        name="SEC Financial Statement Data Sets, accounts",
        homepage="https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets",
        license="Public domain: work of the government of the United States",
        redistributable=True,
        citation="U.S. Securities and Exchange Commission. Financial Statement Data Sets, 2009q1 to 2026q3.",
        files=tuple(
            RawFile(
                name=f"{quarter}.zip", url=f"https://web.archive.org/web/{moment}id_/{SITE}/{quarter}.zip", sha1=digest
            )
            for quarter, moment, digest in _copies()
        ),
    ),
    normalize=normalize,
)
