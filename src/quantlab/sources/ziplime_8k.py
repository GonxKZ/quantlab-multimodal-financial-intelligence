"""Hour, items and companies of every 8-K notice since August 2004.

The SEC writes the hour of acceptance in three ways that look the same. ZipLime compared each one with the official
index and says when a notice was known, which for one of every fourteen is the morning of the next business day.
"""

from collections.abc import Iterator
from pathlib import Path

import polars as pl

from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table
from quantlab.sources._hours import stamped
from quantlab.text import notices

REVISION = "ed23aa757f9862ad031b1a02ecd4c45e2cc52c59"
DIGESTS = (
    "0721ef5f8fbeca33f4733ad4797b97559113c7c9174da06bdb267d0814843bd4",
    "63edf89d7b8786df72cdb213e81144d600fd6ec6614d4620b981375297e53245",
    "6f0b9f88e9f1a5675578f1d0d1dc8e2ef36cd77b971f178a68d018079c197003",
    "31e5388dfc5bf1411f485cbd7e3708a3cbc30a9f30bd0798c770099d281da322",
    "213017b32a7a4d3ddf97f67f87390fea6ac8a4576da7213e8d3c35374495e228",
    "f2cecd862fc13e5e6c10809b8944f657a69b4bf258f6dd3819bece240f7e2730",
    "2d4986c50af080456ded0dea277233f7c5ce4e40059e772d1753b6cca1cba24e",
    "e7c55f9e7e88060c537a217dfc91d14afcd8bc7a013aafd24a39e8e649120665",
    "005d1b7e4b1bc48b0b8f2941046a17c58f29c93ad1375f94c85122c65da153a9",
    "5b5ab2df6fb086d78808d26cf5459f89709f138946cece70a4107b92dd517e18",
    "adca746cfff77502e2177b1bd13dcfdd113c4edac476d90ac22557dbf270aee7",
    "cdcdd2e95a476024656a915ac4a14da297abfc5508cdc78da7f51cb65bea39df",
    "be7b1572b6af449b4d2a59b734955c67972c9c263912b48f87f715a6aaa9920b",
    "6838c6beee23def1eaade3a2f9d3ef8602b619ed19f1c9998cd675a170d1f3ff",
    "be97f3ed5d22402197eb1a8b462d2aa33e2c123d44ba72890919d682ec23ed31",
    "c4278c49da99df858f36cf6dd0b57c5465e464385fa6263b5d4e167ab788f734",
    "8b57f6acc1aea8ec8c843a0d65354d72391fddbecf7fb19be90ef77606e54c5f",
    "0eb840697fafe4f230acd8f390cdc93c3a98ce26f9dd6b0efd78892f0f04b065",
    "5702139bdc9f4e147f87fd10c7a5341d661ecc28c154bee915e7ef87920c73ae",
    "9ac67a7761f53547857be9d722b2a388773ba30e79f7c1354e6f60d378025e72",
    "bbedf83ea5ec97794a09bde04059808b48b63926b9057c0234aefb73175a17fa",
    "92f89357020779b2aab55133fd02e9c724a67268d4f0c02cb1a30e7cc9016267",
    "2d0efa80923508eb9433f72d9ef3aae22486f1f5b7668db6c36814e3c1a434e5",
    "b3f49e0a77093b60bb8844cfe4196cc11de6d35a4c1bac8a44f58a2307456052",
    "7eda449bacd6d642d5b00b34dee48b1fb87ccae977691933fe0d7d77b16e2cbf",
    "f6e1c0e62a7b77b4a8d391042b78636f8065c5a4172c3ba44b624f8cb6482a41",
    "86834b7067203b75a73fe9b59d257428de1820d02dd97a51f7b47d5d98255054",
    "47aeb2113e48ab17c1fac51aff6c0fb743fe1346c499a942eb0ed90f0e9e561f",
    "99485b7e5483e5aaf8b527a1a2ac7a55fc62130cef1ef25baf2b389604a2148a",
    "ee306b36b5ea135559ec88b4ae2861b072ee01483ecb46c5165770c632b4ffb9",
    "5db777af50518226059d388638cceebb006fabb57c36296d36f9c089c84d9f02",
    "5a368952b6cd28140b6378befa5e1ed71a9f07daeb0a9fdd3291350be6ae87d3",
    "d6bba0a813508e0340c61c05b82b1cd2a3da897bee53d37e8032db9ec4a83117",
    "171133702a8a04aad43d9bbd85efb751994fc9b5e1ff8a278172ff4020b68538",
    "052aa45759bfa0c024cc8d7059f3ba1e9fe3279e1b9e58efef28fb40ff249077",
    "4a3503d48ea01638d992bc2d1cecddacf2dd856147ead0b128665325cd2687dd",
)


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    """A row for each notice, item and company: a group files a single notice for several of its companies."""
    for file in sorted((folder / "filings").iterdir()):
        rows = notices.index(file).explode("items").explode("ciks").rename({"items": "item", "ciks": "cik"})
        yield Table.FILING_EVENT, stamped(Table.FILING_EVENT, rows.drop_nulls("item"), "ziplime_8k", REVISION)


SPEC = SourceSpec(
    card=SourceCard(
        name="ZipLime, SEC 8-K events",
        homepage="https://huggingface.co/datasets/ZipLime/sec-8k-events",
        license="Apache-2.0",
        redistributable=True,
        citation="ZipLime (2026). SEC 8-K events. Hugging Face, revision ed23aa75.",
        files=tuple(
            RawFile(
                name=f"filings/part-{number:05d}.parquet",
                url=f"https://huggingface.co/datasets/ZipLime/sec-8k-events/resolve/{REVISION}/data/filings/part-{number:05d}.parquet",
                sha256=digest,
            )
            for number, digest in enumerate(DIGESTS)
        ),
    ),
    normalize=normalize,
)
