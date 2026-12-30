"""Files of the sources, checked and kept by their digest. No request says who asks.

raw/objects/ab/abcdef…         each file under its digest, once, whoever uses it
raw/<source>/<version>/        links to them with the names of the card, and manifest.json
raw/<source>/current           link to the last version
raw/.partial/                  what a cut left: the next order goes on from there
"""

import inspect
import logging
import os
import re
import shutil
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from hashlib import file_digest, sha1
from http import HTTPStatus
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path, PurePosixPath
from time import sleep

import httpx

from quantlab import files
from quantlab.config import digest
from quantlab.contracts.components import RawFile, SourceSpec
from quantlab.contracts.models import Strict
from quantlab.errors import UserError

log = logging.getLogger(__name__)
TRANSPORT: httpx.BaseTransport | None = None  # the tests put a publisher in memory here
ATTEMPTS = 5  # in a row without one new byte
LONGEST_WAIT = 60  # seconds between two of them
BUSY = {408, 425, 429, 500, 502, 503, 504}  # answers that may be another one in a while
CHUNK = 2**20
SPARE = 2**30  # bytes of the disk that a download leaves free
MANIFEST = "manifest.json"
OURS = {MANIFEST, f"{MANIFEST}.new"}  # names that no file of a source may take


class DownloadError(UserError):
    """A file that did not arrive, or that is not the one that was asked for."""


class Fetched(Strict):
    """Where one file of a source came from and what is kept of it."""

    asked: str  # digest of its card, or its address when the card gives none
    url: str
    sha256: str
    bytes: int
    kept: str  # name of the object: this file, or the smaller one that took its place
    code: str | None  # digest of the module that made it smaller
    fetched_at: datetime


class Manifest(Strict):
    source: str
    files: dict[str, Fetched]


def fetch(file: RawFile, store: Path, local: Path | None = None, *, again: bool = False) -> Path:
    """Path of the file inside `store`. It continues a cut download, and copies from `local` what is already there.

    `again` asks for the present state of a file that its publisher revises; any other can only be the same.
    """
    _refuse_what_leaves(file)
    declared, fresh = file.sha256 or file.sha1, again and file.revised
    partial = store / ".partial" / digest(file.url)
    with files.alone(partial.with_name(f"{partial.name}.lock")):
        if declared and not fresh and (place := _object(store, declared)).is_file():
            return place
        copied = None if fresh or local is None else _copied(file, local / file.name, partial)
        received, found = copied or (partial, _downloaded(file, partial))
        if found != declared and not file.revised:
            received.unlink()
            raise DownloadError(f"{file.name}: its digest is {found} and should be {declared}")
        if declared and found != declared:
            log.warning("%s has changed since its card was written: %s", file.name, found)
        return _keep(received, _object(store, found))


def fetch_source(name: str, spec: SourceSpec, data: Path, local: Path | None = None, *, again: bool = False) -> Path:
    """Folder with every file of the card, reduced if the source knows how, and a manifest with the digests.

    What is there is not asked for again. `again` brings the present state of the revised files, and reduces once more
    the ones that another version of the source reduced. `local` may have a folder for each source.
    """
    for file in spec.card.files:
        _refuse_what_leaves(file)
    if repeated := _repeated(file.name for file in spec.card.files):
        raise DownloadError(f"the card of {name} uses a name twice: {', '.join(repeated)}")
    wanted, store, code = {file.name: file for file in spec.card.files}, data / "raw", _code(spec)
    folder, pending = store / name, store / ".partial" / name
    with files.alone(pending.with_name(f"{name}.lock")):
        done = _known(folder / "current") | _known(pending)
        for file in wanted.values():
            had = done.get(file.name)
            if had and had.asked == _asked(file) and _object(store, had.kept).is_file():
                if had.code == code and not (again and file.revised):
                    continue
                if not again:
                    log.warning("%s of %s was reduced with other code: fetch it again to use this one", file.name, name)
                    continue
            near = local / name if local and (local / name / file.name).is_file() else local
            done[file.name] = _fetched(spec, file, store, near, code, again=again)
            pending.mkdir(parents=True, exist_ok=True)
            _write(pending, Manifest(source=name, files=done))
        manifest = Manifest(source=name, files={name: done[name] for name in wanted})
        place = folder / digest(*(f"{name} {entry.kept}" for name, entry in manifest.files.items()))[:16]
        _publish(manifest, store, pending, place)
        _point(folder / "current", place)
    return place


def _fetched(
    spec: SourceSpec, file: RawFile, store: Path, local: Path | None, code: str | None, *, again: bool
) -> Fetched:
    log.info("%s: %s", spec.card.name, file.name)
    kept = original = fetch(file, store, local, again=again)
    size, whole = original.stat().st_size, files.sha256(original)
    if spec.reduce:
        smaller = store / ".partial" / f"{original.name}.small"
        smaller.unlink(missing_ok=True)
        spec.reduce(original, smaller)
        kept = _keep(smaller, _object(store, files.sha256(smaller)))
        others = (_known(manifest.parent) for manifest in store.glob(f"*/*/{MANIFEST}"))
        if original.name not in {entry.kept for known in others for entry in known.values()} | {kept.name}:
            original.unlink()
    return Fetched(
        asked=_asked(file),
        url=file.url,
        sha256=whole,
        bytes=size,
        kept=kept.name,
        code=code,
        fetched_at=datetime.now(UTC),
    )


def _publish(manifest: Manifest, store: Path, pending: Path, place: Path) -> None:
    """The folder of the source, with links that go on working if the whole store moves to another place."""
    shutil.rmtree(pending, ignore_errors=True)
    if place.exists():
        _write(place, manifest)
        return
    for name, entry in manifest.files.items():
        link = pending / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(_object(store, entry.kept), link.parent))
    _write(pending, manifest)
    files.appear(pending, place)


def _point(link: Path, place: Path) -> None:
    written = link.with_name(f"{link.name}.new")
    written.unlink(missing_ok=True)
    written.symlink_to(place.name)
    written.replace(link)


def _known(folder: Path) -> dict[str, Fetched]:
    file = folder / MANIFEST
    return dict(Manifest.model_validate_json(file.read_text(encoding="utf-8")).files) if file.is_file() else {}


def _write(folder: Path, manifest: Manifest) -> None:
    written = folder / f"{MANIFEST}.new"
    written.write_text(manifest.model_dump_json(indent=1), encoding="utf-8")
    written.replace(folder / MANIFEST)


def _code(spec: SourceSpec) -> str | None:
    return files.sha256(Path(inspect.getfile(spec.reduce))) if spec.reduce else None


def _asked(file: RawFile) -> str:
    return file.sha256 or file.sha1 or file.url


def _refuse_what_leaves(file: RawFile) -> None:
    """Before anything is asked or written: a card may come from somebody else one day."""
    path = PurePosixPath(file.name)
    if path.is_absolute() or not path.parts or ".." in path.parts or re.search(r"[\0\\]", file.name):
        raise DownloadError(f"{file.name!r} is not the name of a file inside a folder")
    if path.parts[0] in OURS:
        raise DownloadError(f"{file.name!r} is not the name of a file inside a folder of ours: we write one there")
    _only_https(httpx.Request("GET", file.url))
    given = [(value, size) for value, size in ((file.sha256, 64), (file.sha1, 40)) if value is not None]
    if not given and not file.revised:
        raise DownloadError(f"{file.name}: nobody says which digest it should have")
    for value, size in given:
        if not re.fullmatch(rf"[0-9a-f]{{{size}}}", value):
            raise DownloadError(f"{file.name}: {value!r} is not a digest")


def _repeated(names: Iterable[str]) -> list[str]:
    """Places that two files would share, however they are written, and the ones that are a file and a folder."""
    places = [PurePosixPath(name) for name in names]
    folders = {folder for place in places for folder in place.parents}
    return sorted(str(place) for place, times in Counter([*places, *folders]).items() if times > 1)


def _only_https(request: httpx.Request) -> None:
    if request.url.scheme != "https" or not request.url.host:
        raise DownloadError(f"{request.url}: only https is asked for files")


def _object(store: Path, name: str) -> Path:
    return store / "objects" / name[:2] / name


def _digest(file: RawFile, place: Path) -> str:
    """With the function of its card. SHA-1 is only for a publisher that gives nothing better."""
    if file.sha256 or not file.sha1:
        return files.sha256(place)
    with place.open("rb") as content:
        # nosemgrep: python.lang.security.insecure-hash-algorithms.insecure-hash-algorithm-sha1
        return file_digest(content, lambda: sha1(usedforsecurity=False)).hexdigest()


def _keep(received: Path, place: Path) -> Path:
    try:
        files.appear(received, place)
    except FileExistsError:  # the same bytes came before, perhaps from another address and at this very moment
        received.unlink()
    return place


def _copied(file: RawFile, there: Path, partial: Path) -> tuple[Path, str] | None:
    """A copy of what the machine already had, and its digest."""
    if not there.is_file():
        return None
    copy = partial.with_name(f"{partial.name}.copy")
    shutil.copyfile(there, copy)
    found = _digest(file, copy)
    if file.revised or found == (file.sha256 or file.sha1):
        return copy, found
    log.warning("%s is another file: it is downloaded", there)
    copy.unlink()
    return None


def _downloaded(file: RawFile, partial: Path) -> str:
    """The whole file is in `partial` when it ends. Its digest."""
    if file.revised:  # nobody promises that the rest belongs to the same file
        partial.unlink(missing_ok=True)
    went_on = partial.exists()
    _receive_all(file, partial)
    found = _digest(file, partial)
    if went_on and found != (file.sha256 or file.sha1):
        partial.unlink()  # the beginning was of another file, so once more and whole
        return _downloaded(file, partial)
    return found


def _receive_all(file: RawFile, partial: Path) -> None:
    """The whole file, with as many connections as it takes while each one brings something."""
    failures = 0
    with httpx.Client(
        transport=TRANSPORT,
        headers={"Accept-Encoding": "identity"},  # the rest of a compressed body could not be joined
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),  # none is kept, so none goes back
        follow_redirects=True,
        timeout=60,
        event_hooks={"request": [_only_https]},  # each hop of a redirection too
    ) as client:
        while True:
            size = partial.stat().st_size if partial.exists() else 0
            try:
                return _receive(client, file, partial, size)
            except httpx.TransportError as error:
                reason, wait = str(error) or type(error).__name__, None
            except httpx.HTTPStatusError as error:
                reason, wait = str(error.response.status_code), error.response.headers.get("Retry-After", "")
                if error.response.status_code not in BUSY:
                    raise DownloadError(f"{file.url}: {reason}") from error
            grown = partial.exists() and partial.stat().st_size > size
            failures = 1 if grown else failures + 1
            if failures == ATTEMPTS:
                raise DownloadError(f"{file.url}: {reason}, {ATTEMPTS} times in a row")
            seconds = int(wait) if wait and wait.isdecimal() else 2**failures
            sleep(min(seconds, LONGEST_WAIT))


def _receive(client: httpx.Client, file: RawFile, partial: Path, start: int) -> None:
    headers = {"Range": f"bytes={start}-"} if start else {}
    with client.stream("GET", file.url, headers=headers) as response:
        if start and response.status_code == HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE:
            return  # there is nothing after what we have, and its digest says whether it is the file
        response.raise_for_status()
        if file.revised and "text/html" in response.headers.get("Content-Type", ""):
            raise DownloadError(f"{file.url}: a web page came in place of the file")
        with partial.open("ab" if response.status_code == HTTPStatus.PARTIAL_CONTENT else "wb") as out:
            for chunk in response.iter_bytes(CHUNK):
                if shutil.disk_usage(partial.parent).free < SPARE:
                    raise DownloadError(f"{file.name}: the disk is almost full")
                out.write(chunk)
