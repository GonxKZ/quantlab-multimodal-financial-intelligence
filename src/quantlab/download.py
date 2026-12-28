"""Files of the sources, checked and kept by their digest. No request says who asks."""

from pathlib import Path

from quantlab.contracts.components import RawFile, SourceSpec


def fetch(file: RawFile, store: Path, local: Path | None = None) -> Path:
    """Path of the file inside `store`. It continues a cut download, and copies from `local` what is already there."""
    raise NotImplementedError


def fetch_source(name: str, spec: SourceSpec, data: Path, local: Path | None = None) -> Path:
    """Folder with every file of the card, reduced if the source knows how, and a manifest with the digests."""
    raise NotImplementedError
