"""Daily prices of funds from 1999 to November 2017, for the years when no other file has them.

They come adjusted for payments and splits. That multiplies the whole day by the same number, so the range is right, and
the night too; the level is not the price of that day. It only has funds that were alive in November 2017.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Final

import polars as pl

from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table
from quantlab.store import foreign
from quantlab.store.shape import at_close, typed

NAME: Final = "kaggle_etf"
VERSION: Final = "3"
DATASET: Final = "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"
PRICES: Final = ("Open", "High", "Low", "Close")
COLUMNS: Final[dict[str, pl.DataType]] = {
    "Date": pl.Date(),
    **dict.fromkeys((*PRICES, "Volume"), pl.Float64()),
}
LIMITS: Final[foreign.Limits] = {
    "Date": foreign.DAYS,
    **dict.fromkeys(PRICES, foreign.DOLLARS),
    "Volume": foreign.SHARES,
}

# the funds of `configs/universe/funds.toml`, with the SHA-256 of their files
FILES: Final = """
SPY c678bccc09a3ee667e591d97e95498f2ac185c98408702cae738ba3320ebdeec
IWM 0659f79d5ecd9d86136feb1f3579157fe0866cf84ff28c1d4a8a75f1b0a28029
QQQ a29e145b1591274990a73caf9e7cf38c1b8e59cca4daedb048c49f2c4a01f03f
EEM d41dbf4fe1d832e9dc54774d825e32a3ec4fa1e4352b0e0723f42acea0a52a8d
GLD c21b14f81fb7675a4a41e497eb2f48f75af577b64f41c252d119052d3b583f32
XLE cdd9b2d1f5d185f615205499a5f3eb9b83ef17dbd6af427593cd45a021482fc4
SLV afc0ea0fda0271da19c51b5e7d31651d1d202ae74c2a7eb4dddb533bcacf99bc
XLF e4cb05d5a6462e70ba3c0f70109e5d9ea82b56f59079f38811f2fb28a3f2f208
EFA f3ca978e2b948e8750c9d6799281742577d379d36264e37008b008390192ca5f
EWZ 36903007790a795e43edf1ad67883aadbdd595e8e462a5d5676228cd15a06eb8
VWO 7b308ef00e2a051a24720b88691c36e395305db15fadefd12ac93585cd8c6506
TLT 9b7c22d513b8165ecb021a622f27a1e71a151f901804261189de003ed6d95564
DIA dcd47d659f3c52628fcf601cee1fffe9ba25aa78041aef2f16057935051b9f55
FXI df6a491ef3516ec44227f6ed18db563a3bb5df6f57d74cbc0ff0bca95e4d5a2c
XLI bf901c7049871ee9b9158a56d1b41c89f5d94966a58e7de0513e0688f727bc61
GDX 736ab0dde96a90d2b83aef6018bf51f42f720e259afc21f9ab9dff97424b966a
XRT 904d07821d60e7b646ede85ffeeaa88f7670a7d293afc7feffa45cbc26072203
USO 0e698b86993edff93024123d1856d16d850f12216e45e9377b12f968d0e230c2
XLB 58d0b8a1e3cad8c30ad9845e1636b981a932249d63ca411ff6f811e8b055aa82
MDY 533fec2244544a8bb00e542978384f7040fdd9481b03a3e00e507b10d5330ea4
IYR a7b71ae4ac391e74d977dd8fd919f0c4b8965ae70d2c4d0016e5577c855787b5
IVV a1b9ac591c04c238fddbba02a5c84afc87a93b6bfe9960fa412c65091a5efd9c
XME 7592fdad05f2280d6e1d6cc8ca414de919764fe832aa2b599df35a2019cf0f59
EWJ b41ca00ada30ca3250be14e9a202571389435fa3730baeced8aa4b5844e89059
XLV 4004da58d42d12a043c90c63f4f51aff3f51a08d831436e56b0586a05c6a8b9c
XLK bb0e646f8fe37584d5a554166c0c621a343328b799d9eb2dcebc4e067ddb5cff
XLY ae8a822ad652bc74014a88a1ef24b2b56c5ce16e8265cde3bdd821f7de0b123d
XOP 9610414a2add27898d317682c4380f53270f694be32d3504a1edf64bad56b32d
XLP a2fbe6f0180c4b1b67a1e2be955ba6348432657d9a91782ab9f2987e12e96f1b
EWY d093858dc7593f43c3e8bac302e7607505da7823d8f131cc58d660271099812e
XLU acf9d65e51550efb5659a896dfcab0e8fc37a1b7101f848800207ce91238cc95
EWT 06e412fbaa1fa6fc9c1052349f29e708a66e748f8fe2d2b3d71259a0e3f83777
FXE ff3decf2eae73774f20f954c5f5a976f686d53925d446722f6fe3001e8d6370f
IWO 0c66bf7e3bd9ed8d0eb93c54023c02c464793ee991d7f654a21e84babd28ed79
RSX 4a7afc10b4f34da75b48cd51132fe89ed622327124f53c8e4812fe027941c492
EWW ff9cb47796d9f7c6f10b3671b5127ee36ab07ebbd426c7c1b5b58d6f7c9fc040
IWF 07c890c60630a616e0a8e5bb65e85d9c4a0b630afcba4043cf78073623f19255
UNG f7922ff088461336adca92632fbdee464bde8a2177372ede48bb4e409ed59dd9
IWN 565cf9b9a0410910cbae64dad4f2fea62cf7496e5e1edb1f4bc207918439660e
VTI 884b27ae46ae0afd3ac870803cd6d3d53eb8bae83300756aaf8ab78a4db20558
KBE 0ab7adc54d96ccfdc8bd4eead4c814e7dfc73e4503117d4d9bcbe67eccb694fb
IWD 5856e73b34c45829ee3a8ef71d8333b3ab948d171e991256804ed93b8fbf3a6c
JNK 28e85aa33a0477cd21e832f822b5b9eeb18a715f61265ab10b7cf2a8a0c2ae45
EWA 7fcb9177b3713bfc9adab437c390f507e6074ef5083952011203a7463e9ab41d
HYG 540b7483f9a6192bb86448fc49cffd9d35e16d8b0c26fb1391e3bc50d9313bd8
VNQ 91ab3ece56146cdda0b733ba2ca6a329dd8f3596e1338bb140c3f6730249f089
"""


def _files() -> Iterator[RawFile]:
    for line in FILES.split("\n")[1:-1]:
        symbol, sha256 = line.split()
        name = f"{symbol.lower()}.us.txt"
        url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}/Data%2FETFs%2F{name}"
        yield RawFile(name=name, url=url, sha256=sha256)


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    for file in SPEC.card.files:
        with (folder / file.name).open("rb") as content:
            rows = pl.concat(foreign.table(file.name, content, (*COLUMNS, "OpenInt"), COLUMNS, LIMITS))
        named = rows.rename({"Date": "session", **{name: name.lower() for name in (*PRICES, "Volume")}})
        dated = at_close(
            named.with_columns(symbol=pl.lit(file.name.partition(".")[0].upper())), "session", NAME, VERSION
        )
        yield Table.SYMBOL_BAR, typed(Table.SYMBOL_BAR, dated)


SPEC = SourceSpec(
    card=SourceCard(
        name="Huge Stock Market Dataset, its funds",
        homepage=f"https://www.kaggle.com/datasets/{DATASET}",
        license="CC0-1.0, as who uploaded it says",
        redistributable=False,
        citation="Boris Marjanovic, Huge Stock Market Dataset, version 3, Kaggle, November 2017",
        files=tuple(_files()),
    ),
    normalize=normalize,
)
