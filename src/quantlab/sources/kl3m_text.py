"""Text of the 8-K notices since 2011: the press release of each one or, without it, the form.

The collection has the notices of every company, and these years take 24 GB in files of up to 365 MB. `reduce` leaves
of each file the beginning of one document per notice of the companies in `configs/text/companies.csv`. The texts only
have a date, so the index of `ziplime_8k` comes along with the hours, and the tokenizer with the words.
"""

import shutil
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Final

import polars as pl

from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table
from quantlab.sources import ziplime_8k
from quantlab.sources._untrusted import reading, table
from quantlab.text import notices
from quantlab.text.companies import listed

FIRST: Final = date(2011, 1, 1)  # no span of the protocol reads an earlier text
LEAST: Final = 50  # tokens of a press release: a shorter one is the title of a picture
LONGEST: Final = 2048  # tokens kept of a document: the encoder reads 256, and the cover of a form can take 1,300
BLOCK: Final = 1000  # rows whose texts are in memory at once, which is what a group has in these files
REVISION: Final = "c31d725cb91b3d484b58af84d530fa39a41a4d81"
TOKENIZER: Final = "363c3cef8c9f09bceb3d090c96ed1f40bcd78b55"
COLUMNS: Final = {
    "accession": pl.String(),
    "form": pl.String(),
    "filing_date": pl.Date(),
    "ciks": pl.List(pl.String()),
    "sequence": pl.Int32(),
    "document_type": pl.String(),
    "n_tokens": pl.Int32(),
    "tokens": pl.List(pl.Int64()),
}
DIGESTS: Final = {  # the files that have a notice of 2011 or later, of the 112 of the collection
    "00005": "7ce886a9929718f8d32e9564e9618c0974b4d4c46add3a344571df5bf4471420",
    "00006": "9b57d83401522cdaf7227f9a0e7207f873bcd50c289ae8832a0b273ea3c5dd78",
    "00007": "0a85292e9e7ea64ccc6b49f685477122e3e1ccf447a3a7c6252fb5908630d3d1",
    "00008": "dccc3d4bca1dca637db90d4a8c00052a6f0738098b74f36f10b7d0a2397f22ec",
    "00009": "1c00bc79588c66d60ea0bd718adc0359442024fcecdb90a5209ef260377e84b7",
    "00010": "c1e473229f13c03520374cca4496b5b533d10d15a4e449999db4c2f825a317d7",
    "00011": "d183605ec7aafaa38ee00fcf17763426d32479e10423edbd3ca4b42adcd7c0c9",
    "00012": "db3f82bfa7dbee3dcc8ceaf1297a5e8d4326f5fead210ac123e5715a90b323d6",
    "00013": "7fd5a94f603793cb15a03c5fb7c997befe183545b25a780112727b05fca15765",
    "00019": "1339d7988d23538a6487a378a75154f4969e8e9fc61aff058155d8df72d2bb0e",
    "00020": "3774f1b3922282f07e228f00822193f957a8f6310e37ef3c4727b5374693d8ff",
    "00021": "f9810460b6e5739962b790ef35afa2cc5ed5aff59920bac7e71239d7152ecf1a",
    "00022": "9388624a2c80a8218138a978587a5e1c389506f9138676e7a072596c8f1945a0",
    "00023": "ec09d099341ba833975f50ee451403d4a33e9476e76420d34b9c6fd4dad40489",
    "00024": "f28bddf0de80b347215fa4f2f9a6c0eebf2b733c976d43a0b3555caad1af7247",
    "00025": "934e8cc3d3f9ae41daf6c83e423851f810d9f0815683e96fb6064f9b123ed1b5",
    "00026": "021df625e408dab625a92d54655dbe0dd6e7d47261a57a9a973c3aa92c675eba",
    "00027": "bf95105e5b6b7f19e4f65d7081c6e8ca898791a504ca2718e15d82f5dab53f2f",
    "00033": "49d8d7fd8aa6a40fda85709f84961b73010bbe939384c86ae3faa8287073be65",
    "00034": "4c0fe7f4c16c8fb263394235ae02e3915c73ee2d215eccfa765b3236de8a9f3c",
    "00035": "eabfc8dc35b9d3c03382eea830cd945c5d1880d56c0bcf56f16b969493f1d4e8",
    "00036": "93b23369323d17fdd4dfcf17d413bb29cda64466011e7ebad2ffef20743193c2",
    "00037": "fadc000b2e72460241a53215d68c39e479160ac94866c63b71fc67f97fbc0a00",
    "00038": "9c4199a8e745620943ed2756b2cc5b03ad10577dee88f72b64975a42b1839559",
    "00039": "bfc6a5ab3c79358b3415d8172be7a77ed719c46645abb8435403564270f0cf3c",
    "00040": "0797472298375c3fb84c81e9bfebec60330c0da137fe02ea423ddc9aa44c106e",
    "00041": "4d5170d68142cfbf8c64ca5a1e64f469782f3202d8bd3dbd5da58b05184a58db",
    "00047": "8778f0baff6fc592f61181e1492177664253c6b135d52beab63966961eeefa57",
    "00048": "5cd0829bb7709395dcd0dcc50326a4ee9559f28ebbba0c3b1c39e5413a53b02f",
    "00049": "a755dc5bd8650c8285eaadb23b0b6e09fb508c968b4bbef7d10f3a04fc299455",
    "00050": "ea44cd48c4ac4d16f6ee76b4a573484e66f9718e637bd3257a13b286471f3871",
    "00051": "2f7da7271260ff1d038a4ef4603d53eff9b17d7812dee909a3e383060d90297b",
    "00052": "43d493d8bf9d4ea97f0eda33dc86d4cd5a0937e8e0992ce1c690eec4db48698d",
    "00053": "a8a88505c052133f2e3d295857ad92972f6e67012058cb83bf3bbacc9b4dfbae",
    "00054": "ba009655caec8936229b6216c7ae71866c78112a0819963a5990ec53cce30eae",
    "00055": "dad78d0fc156e96533ed2949b64ad0696b305a19b3a9c1c7a2397c9435999ae1",
    "00061": "6927d7a66bbd7b00829220ff78cba7e1c82cdcfd62b17850a45943d05e746eca",
    "00062": "b968d35d229da9bd1bca051ff00442503560e8b811e49199eb81e2b461d53ab6",
    "00063": "954f8e21310d24cf87042cdd8178dfc25e6c368f5611730c4b98034ff63df7e1",
    "00064": "5ffc3b439345788feaafa4f6622b64f7b5435ff9169a69d6c19bb45c4928688f",
    "00065": "6942d2d0839dde68511f74c7f6e5b119f529b14cc35e4e77fa99c0566ae98e77",
    "00066": "7e8f9dae72afb10a23bd46af336ea763a2ab0bb9a8639c3d58f60046aee189c2",
    "00067": "09eae56f67fae2ebbf112f9255ac5950e14011886252bb4357079569ba72646f",
    "00068": "3dc6d1cba61cb18b4a802a45fc33246d0098e6ec777f45ec189b89156815d7dd",
    "00069": "1c9f5fde6f4d40b766b47c66010dcc3969286ede6bf18a5d64df0b2df40ffe79",
    "00075": "6fa9674fdabfe33651d26892a8542eddb8183282d82b563eed81d5ebd3a42ca8",
    "00076": "5888bdbb43631f1863e3ead3d220cd04c52ccccf92d9cba53fd0733efdbafe0b",
    "00077": "13cee34602e184275ee3966d1b2b76dad85445d7698aaa1532a440c1f5859ad8",
    "00078": "3e3711ba678ee3afa5ad08127c8d2a58e192e6854091fe4e32d0ef9b8ad59ebc",
    "00079": "f6ff4e8e2183a95eeb464ea0146aae5291fb4afe4afec4b7dc3ff3f99cf95d13",
    "00080": "f7b30831a38c75203fa2f68f039c9d38e31a04074d67d6056fbe6a4f2663ee74",
    "00081": "cb384a71809a5b7b7a5421762b51fdaaab424eb6fddd5ec3e3cde7c23de4aa06",
    "00082": "c8e9437844547b70b788fb618ff14257bf9ce3fa4c959e8e984ff58eb872f700",
    "00083": "6124f8bf84ae1b8a0f7084ad10b441fddb0dd4f189affb1c7e19682cf6303528",
    "00089": "1dd57e4609d8d23ed575e08d2ac257c754cd48d7b02e54b784b8911404e0850d",
    "00090": "5ab052023a39b6dab4eebfdcf3b2e96c4e1302d95e21ce48691e99d226268e9f",
    "00091": "7bd4ba7db46d11576f093c9923bdf2250591081b2850b8a9c0958d895249c787",
    "00092": "7e7399c899d4012b9aeff329c01fd82c730fd116cd2d8e70a5f2087047a3368d",
    "00093": "283849528ebb92005f216b51583f16f629c2608fc9e673dd717e0d9d8afc0b78",
    "00094": "5806e9b126713a48e56e41538a4681a0369984797663e58a96d4906e4ce52603",
    "00095": "c1a80c932783ffc11b89095afd98f4bc3ffb960627deee3820116dc2f0d2ee73",
    "00096": "8eef9d6c68c8c8c93aa3397d75a78e38a3c63e79ca1bb929cfbccd86fdcec626",
    "00097": "fc89e3c368c9e56622e33fa08c008ec837a8dabd34afa29dc62d63739a99bde9",
    "00103": "1a58aa4afa05ccd9891b23c255b3de8c1571a2f77a47dabd329ea3e7c6b2bc7e",
    "00104": "e33e1b4ba939e6f568ae853d1e80b07385bc0fb05dfca7a986cfc729fb5dd695",
    "00105": "e0eab956f216a7d02de429f26a42cbf705de585516d24fad86ca615f590205b9",
    "00106": "de31384c97b45dddaf9277b781b95b045a06b93b6619248edc4c195bd55105c9",
    "00107": "2f0dbf0533f4f548fc4259b8ce3ece82b5f392f613368306cbdd3eb80b479703",
    "00108": "3244383b66c36ebb7d55c32c68632d964327d1652cc2eb8762c7c5f373cc1f6b",
    "00109": "a9b3b235f095a4c138511cefbbfd0f14a2709e58f0c401756ddbc6dae0f11c9f",
    "00110": "95280fe2930f39ed6659f15248b872c5688747aaeb06cd4b3d3451735cd9b547",
    "00111": "7f2f9b72d4f1eb2ca4ab63b571e0e0338aa3d34e64e4517cae2bd15a1a9e49f3",
}


def shrink(original: Path, smaller: Path) -> None:
    """Of a file of texts, one document per notice of a listed company. The index and the tokenizer stay whole."""
    name = NAMES.get(original.name, original.name)
    with reading(name):
        with original.open("rb") as content:
            start = content.read(4)
        columns = pl.read_parquet_schema(original) if start == b"PAR1" else {}
        if start.startswith(b"{") or "knowledge_date" in columns:
            shutil.copyfile(original, smaller)
            return
        companies = listed()
        rows = table(original, COLUMNS, name).with_row_index("row")
        press, form = pl.col("document_type").str.starts_with("EX-99"), pl.col("document_type").str.starts_with("8-K")
        chosen = (
            rows.drop("tokens")
            .with_columns(pl.col("ciks").cast(pl.List(pl.Int64)))
            .filter(
                pl.col("form").str.starts_with("8-K"),
                pl.col("filing_date") >= FIRST,
                form | (press & (pl.col("n_tokens") >= LEAST)),
                pl.col("ciks").list.eval(pl.element().is_in(companies)).list.any(),
            )
            .sort(~press, "sequence")
            .unique("accession", keep="first", maintain_order=True)
            .sort("row")
            .rename({"filing_date": "filed"})
            .collect()
        )
        parts = [pl.DataFrame(schema=notices.KEPT)]
        for block, group in chosen.group_by(pl.col("row") // BLOCK, maintain_order=True):
            texts = rows.select("tokens").slice(int(str(block[0])) * BLOCK, BLOCK).collect()["tokens"]
            tokens = texts.gather(group["row"] % BLOCK).list.head(LONGEST).cast(pl.List(pl.UInt32))
            parts.append(group.with_columns(tokens).select(*notices.KEPT))
        kept = pl.concat(parts)
    kept.write_parquet(smaller, metadata={"companies": ",".join(map(str, sorted(companies)))})


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    yield Table.DOCUMENT, notices.documents(folder, "kl3m_text", REVISION)


SPEC = SourceSpec(
    card=SourceCard(
        name="KL3M, text of SEC forms 8-K",
        homepage="https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-8-k",
        license="CC-BY-4.0",
        redistributable=False,  # the licence covers the collection, and each text belongs to the company that wrote it
        citation=(
            "Bommarito II, M. J., Bommarito, J. and Katz, D. M. (2025). The KL3M Data Project: Copyright-Clean "
            "Training Resources for Large Language Models. arXiv:2504.07854."
        ),
        files=(
            *(
                RawFile(
                    name=f"texts/{number}.parquet",
                    url=f"https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-8-k/resolve/{REVISION}/data/train-{number}-of-00112.parquet",
                    sha256=digest,
                )
                for number, digest in DIGESTS.items()
            ),
            *ziplime_8k.SPEC.card.files,
            RawFile(
                name="tokenizer.json",
                url=f"https://huggingface.co/alea-institute/kl3m-004-128k-cased/resolve/{TOKENIZER}/tokenizer.json",
                sha256="9df7c7431fafda4697b5a27ef833e706b01b92c2876ba89b763272f4299d95c6",
            ),
        ),
    ),
    normalize=normalize,
    reduce=shrink,
)
NAMES: Final = {file.sha256: file.name for file in SPEC.card.files if file.sha256}
