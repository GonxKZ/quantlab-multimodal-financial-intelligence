"""Which company sent each report, under which symbol and from which sector, as the SEC tells it every quarter.

The Financial Statement Data Sets have one row per filing in `sub.txt`. The name of its data file, `ibm-20141231.xml`,
usually starts with the symbol that the company had that day, so nobody has to trust a list of the symbols of today.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Final

import polars as pl

from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table, TimeBasis
from quantlab.store import foreign
from quantlab.store.shape import typed

NAME: Final = "sec_submissions"
SITE: Final = "https://www.sec.gov/files/dera/data/financial-statement-data-sets"
HEADER: Final = (
    *("adsh", "cik", "name", "sic", "countryba", "stprba", "cityba", "zipba", "bas1", "bas2", "baph", "countryma"),
    *("stprma", "cityma", "zipma", "mas1", "mas2", "countryinc", "stprinc", "ein", "former", "changed", "afs", "wksi"),
    *("fye", "form", "period", "fy", "fp", "filed", "accepted", "prevrpt", "detail", "instance", "nciks", "aciks"),
)
# `prevrpt` tells whether the report was corrected later. It is not read, so it cannot reach any table.
COLUMNS: Final[dict[str, pl.DataType]] = {
    **dict.fromkeys(("adsh", "name", "form", "period", "filed", "accepted", "instance"), pl.String()),
    **dict.fromkeys(("cik", "sic"), pl.Int64()),
}
LIMITS: Final[foreign.Limits] = {"cik": (1.0, 1e10), "sic": (0.0, 9999.0)}
SIZE: Final = 2**26  # bytes; the largest `sub.txt` takes less than four millions

# a name of nine letters at most, sometimes the form, and the day when the period ended. Whoever has no symbol writes
# its number instead
OWN_NAME: Final = (
    r"^([a-z][a-z0-9]{0,8})[-_](?:10-?[kq][at]?[-_])?(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:[0-2]\d|3[01])(?:\D|$)"
)
NO_SYMBOL: Final = r"^(?:ci?k0*\d+|none)$"

# quarter, moment of its copy in the Internet Archive, and the SHA-1 that the archive gives. The SEC only serves these
# files to who leaves a contact, and this program leaves none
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


def _copies() -> Iterator[RawFile]:
    for line in COPIES.split("\n")[1:-1]:
        quarter, moment, sha1 = line.split()
        url = f"https://web.archive.org/web/{moment}id_/{SITE}/{quarter}.zip"
        yield RawFile(name=f"{quarter}.zip", url=url, sha1=sha1)


def known_at(accepted: pl.Expr, filed: pl.Expr) -> dict[str, pl.Expr]:
    """When a filing could be read, from the two dates that the SEC writes, both in the time of New York.

    What arrives late in the day usually gets the date of the next working day and nobody sees it until then, but the
    hour from which that happens has exceptions: the date that the SEC gave is what counts. A filing with a date before
    its arrival was already late, and the arrival rules.
    """
    arrived = accepted.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", time_unit="us")
    day = filed.str.to_date("%Y%m%d")
    held = day > arrived.dt.date()

    def utc(clock: pl.Expr) -> pl.Expr:
        return clock.dt.replace_time_zone("America/New_York", ambiguous="latest").dt.convert_time_zone("UTC")

    opening = day.cast(pl.Datetime("us")).dt.offset_by("9h30m")
    late, soon = pl.lit(TimeBasis.EDGAR_NEXT_BUSINESS_DAY.value), pl.lit(TimeBasis.EDGAR_ACCEPTED.value)
    return {
        "published_at": utc(arrived),
        "available_at": utc(pl.when(held).then(opening).otherwise(arrived.dt.offset_by("1m"))),
        "time_basis": pl.when(held).then(late).otherwise(soon),
        "is_estimated": held,
    }


def symbol_of(instance: pl.Expr) -> pl.Expr:
    """The symbol in the name of a data file, or nothing if the name does not start with one."""
    name = instance.str.to_lowercase().str.extract(OWN_NAME, 1)
    return pl.when(~name.str.contains(NO_SYMBOL)).then(name.str.to_uppercase())


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    """One frame for each quarter. A filing that is in two of them counts in the first."""
    seen = pl.DataFrame(schema={"adsh": pl.String()})
    for file in SPEC.card.files:
        with foreign.member(folder / file.name, "sub.txt", SIZE) as content:
            rows = pl.concat(foreign.table(f"{file.name}: sub.txt", content, HEADER, COLUMNS, LIMITS, "\t"))
        rows = rows.join(seen, on="adsh", how="anti").unique("adsh", keep="first", maintain_order=True)
        seen = pl.concat([seen, rows.select("adsh")])
        dated = rows.with_columns(
            symbol=symbol_of(pl.col("instance")),
            period_end=pl.col("period").str.to_date("%Y%m%d"),
            source=pl.lit(NAME),
            source_version=pl.lit(file.url.split("/")[4]),
            **known_at(pl.col("accepted"), pl.col("filed")),
        ).with_columns(
            pl.min_horizontal(pl.col("period_end").cast(pl.Datetime("us", "UTC")), "published_at").alias("event_at")
        )
        yield Table.FILING_INDEX, typed(Table.FILING_INDEX, dated.rename({"adsh": "accession"}))


SPEC = SourceSpec(
    card=SourceCard(
        name="SEC Financial Statement Data Sets, list of filings",
        homepage="https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets",
        license="Public domain: work of the government of the United States",
        redistributable=True,
        citation="U.S. Securities and Exchange Commission, Financial Statement Data Sets, 2009 to 2026",
        files=tuple(_copies()),
    ),
    normalize=normalize,
)
