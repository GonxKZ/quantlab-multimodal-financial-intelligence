"""What comes from outside is checked before anybody uses it, and a cut only costs what was not received."""

import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from quantlab import download
from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.download import DownloadError, fetch, fetch_source
from quantlab.errors import UserError

SITE = "https://data.example/"
BODY = bytes(range(256)) * 12_000  # three megabytes


class Cut(httpx.SyncByteStream):
    """Some bytes, and then nobody on the other side."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __iter__(self) -> Iterator[bytes]:
        yield self.body
        raise httpx.ReadError("the other side closed")


class Server:
    """A publisher in memory. It writes down what it is asked for."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.asked: list[httpx.Request] = []
        self.kind = "application/zip"
        self.knows_ranges = True
        self.trouble: list[Answer] = []  # answers to give before the good one

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        name = request.url.path.removeprefix("/")
        if name not in self.files:
            return httpx.Response(404)
        body, start = self.files[name], 0
        if self.knows_ranges and "Range" in request.headers:
            start = int(request.headers["Range"].removeprefix("bytes=").removesuffix("-"))
        if start >= len(body):
            return httpx.Response(416)
        if self.trouble:
            return self.trouble.pop(0)(body[start:])
        headers = {"Content-Type": self.kind}
        if start:
            headers["Content-Range"] = f"bytes {start}-{len(body) - 1}/{len(body)}"
        return httpx.Response(206 if start else 200, content=body[start:], headers=headers)

    def publish(self, name: str, body: bytes, *, revised: bool = False) -> RawFile:
        self.files[name] = body
        return RawFile(name=name, url=SITE + name, sha256=hashlib.sha256(body).hexdigest(), revised=revised)

    @property
    def names(self) -> list[str]:
        return [request.url.path.removeprefix("/") for request in self.asked]


type Answer = Callable[[bytes], httpx.Response]


def cut(size: int) -> Answer:
    """The connection breaks after that many bytes."""
    return lambda rest: httpx.Response(200, stream=Cut(rest[:size]))


def says(status: int, **headers: str) -> Answer:
    return lambda _: httpx.Response(status, headers={name.replace("_", "-"): value for name, value in headers.items()})


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    server = Server()
    monkeypatch.setattr(download, "TRANSPORT", httpx.MockTransport(server))
    return server


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Seconds that it would have waited."""
    waited: list[float] = []
    monkeypatch.setattr(download, "sleep", waited.append)
    return waited


def kept(store: Path) -> list[Path]:
    return [path for path in store.rglob("*") if path.is_file() and not path.is_symlink()]


def test_a_file_is_kept_by_its_digest_and_asked_for_once(server: Server, tmp_path: Path) -> None:
    file = server.publish("a.zip", BODY)
    assert file.sha256 is not None
    place = fetch(file, tmp_path)
    assert place == tmp_path / "objects" / file.sha256[:2] / file.sha256
    assert place.read_bytes() == BODY
    assert kept(tmp_path) == [place]
    assert fetch(file, tmp_path) == place
    assert len(server.asked) == 1


def test_a_publisher_that_only_gives_sha1_is_checked_with_it(server: Server, tmp_path: Path) -> None:
    server.files["a.zip"] = BODY
    digest = hashlib.sha1(BODY, usedforsecurity=False).hexdigest()
    place = fetch(RawFile(name="a.zip", url=SITE + "a.zip", sha1=digest), tmp_path)
    assert (place.name, place.read_bytes()) == (digest, BODY)
    with pytest.raises(DownloadError, match="should be"):
        fetch(RawFile(name="a.zip", url=SITE + "a.zip", sha1="0" * 40), tmp_path)


def test_another_digest_is_refused_and_nothing_stays(server: Server, tmp_path: Path) -> None:
    file = server.publish("a.zip", BODY)
    server.files["a.zip"] = BODY + b"and something else"
    with pytest.raises(DownloadError, match=rf"a\.zip: its digest is \w{{64}} and should be {file.sha256}"):
        fetch(file, tmp_path)
    assert kept(tmp_path) == []


LEAVES = ("../x", "a/../../x", "/etc/passwd", "..", ".", "", "a/..", "a\0b", "a\\..\\b")
OURS = ("manifest.json", "./manifest.json", "manifest.json/", "manifest.json/x", "manifest.json.new")


@pytest.mark.parametrize("name", [*LEAVES, *OURS])
def test_a_name_that_leaves_its_folder_or_is_ours_is_refused(server: Server, tmp_path: Path, name: str) -> None:
    file = server.publish("x", BODY).model_copy(update={"name": name})
    with pytest.raises(DownloadError, match="is not the name of a file inside a folder"):
        fetch(file, tmp_path / "raw")
    with pytest.raises(DownloadError, match="is not the name of a file inside a folder"):
        fetch_source("invented", source(server.publish("a.zip", BODY), file), tmp_path)
    assert server.asked == []
    assert list(tmp_path.iterdir()) == []


def test_only_the_top_folder_is_ours(server: Server, tmp_path: Path) -> None:
    folder = fetch_source("invented", source(server.publish("2013/manifest.json", b"theirs")), tmp_path)
    assert (folder / "2013/manifest.json").read_bytes() == b"theirs"


@pytest.mark.parametrize("url", ["http://data.example/x", "file:///etc/passwd", "ftp://data.example/x", "x"])
def test_an_address_without_https_is_refused(server: Server, tmp_path: Path, url: str) -> None:
    file = server.publish("x", BODY).model_copy(update={"url": url})
    with pytest.raises(DownloadError, match="only https"):
        fetch(file, tmp_path)
    assert server.asked == []


def test_a_redirection_cannot_leave_https(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        where = {"/x": "https://other.example/y", "/y": "http://other.example/z"}.get(request.url.path)
        return httpx.Response(302, headers={"Location": where}) if where else httpx.Response(200, content=BODY)

    monkeypatch.setattr(download, "TRANSPORT", httpx.MockTransport(answer))
    file = RawFile(name="x", url=SITE + "x", sha256=hashlib.sha256(BODY).hexdigest())
    with pytest.raises(DownloadError, match="only https"):
        fetch(file, tmp_path)
    assert asked == [SITE + "x", "https://other.example/y"]


@pytest.mark.parametrize("digest", [None, "abc", "../" * 20 + "etcd", "G" * 64])
def test_a_file_without_a_real_digest_is_refused(server: Server, tmp_path: Path, digest: str | None) -> None:
    file = server.publish("x", BODY).model_copy(update={"sha256": digest})
    with pytest.raises(DownloadError, match="digest"):
        fetch(file, tmp_path)
    assert server.asked == []


def test_a_cut_connection_goes_on_from_what_arrived(server: Server, tmp_path: Path, waits: list[float]) -> None:
    file = server.publish("a.zip", BODY)
    half = 2**21
    server.trouble = [cut(half)]
    assert fetch(file, tmp_path).read_bytes() == BODY
    assert [request.headers.get("Range") for request in server.asked] == [None, f"bytes={half}-"]
    assert len(waits) == 1


def test_another_process_goes_on_from_what_arrived(server: Server, tmp_path: Path) -> None:
    file = server.publish("a.zip", BODY)
    server.trouble = [cut(2**21)]
    server.trouble += [says(503)] * 20
    with pytest.raises(DownloadError, match="503"):
        fetch(file, tmp_path)
    server.trouble, server.asked = [], []
    assert fetch(file, tmp_path).read_bytes() == BODY
    assert [request.headers.get("Range") for request in server.asked] == [f"bytes={2**21}-"]


def test_what_was_whole_before_the_cut_is_not_received_again(server: Server, tmp_path: Path) -> None:
    """The process died after the last byte and before the file had its name."""
    file = server.publish("a.zip", BODY)
    server.trouble = [cut(len(BODY))]
    assert fetch(file, tmp_path).read_bytes() == BODY
    assert len(server.asked) == 2


def test_a_publisher_that_cannot_go_on_starts_again(server: Server, tmp_path: Path) -> None:
    file = server.publish("a.zip", BODY)
    server.knows_ranges = False
    server.trouble = [cut(2**21)]
    assert fetch(file, tmp_path).read_bytes() == BODY


def test_a_rest_that_does_not_fit_is_thrown_away_once(server: Server, tmp_path: Path) -> None:
    old = server.publish("a.zip", b"x" * len(BODY))
    server.trouble = [cut(2**21)]
    server.trouble += [says(503)] * 20
    with pytest.raises(DownloadError):
        fetch(old, tmp_path)
    server.trouble = []
    new = server.publish("a.zip", BODY)
    assert fetch(new, tmp_path).read_bytes() == BODY


def test_a_busy_publisher_is_asked_again_later_and_a_missing_file_is_not(
    server: Server, tmp_path: Path, waits: list[float]
) -> None:
    file = server.publish("a.zip", BODY)
    server.trouble = [says(429, Retry_After="7"), says(503), says(429, Retry_After="86400")]
    assert fetch(file, tmp_path).read_bytes() == BODY
    assert waits[0] == 7
    assert max(waits) <= 60
    server.asked = []
    with pytest.raises(DownloadError, match=r"https://data\.example/other: 404"):
        fetch(file.model_copy(update={"url": SITE + "other", "sha256": "0" * 64}), tmp_path)
    assert len(server.asked) == 1


def test_a_disk_that_fills_up_stops_the_download(
    server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A body without end would otherwise take the last byte of the machine."""
    file = server.publish("a.zip", BODY)
    full = shutil.disk_usage(tmp_path)._replace(free=download.SPARE - 1)

    def usage(folder: Path) -> object:
        return full

    monkeypatch.setattr(shutil, "disk_usage", usage)
    with pytest.raises(DownloadError, match="disk"):
        fetch(file, tmp_path)
    assert not (tmp_path / "objects").exists()


def test_no_request_says_who_asks(server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("USER", "EMAIL", "GIT_AUTHOR_NAME", "HF_TOKEN"):
        monkeypatch.setenv(name, "somebody")
    server.trouble = [says(503, Set_Cookie="id=7")]
    fetch(server.publish("a.zip", BODY), tmp_path)
    for request in server.asked:
        assert set(request.headers) <= {"host", "accept", "accept-encoding", "connection", "user-agent", "range"}
        assert request.headers["User-Agent"] == f"python-httpx/{httpx.__version__}"
        assert "somebody" not in str(request.headers)


def test_what_is_already_in_the_machine_is_not_asked_for(
    server: Server, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    good, bad = server.publish("a.zip", BODY), server.publish("b.zip", BODY * 2)
    local = tmp_path / "local"
    local.mkdir()
    (local / "a.zip").write_bytes(BODY)
    (local / "b.zip").write_bytes(b"an older one")
    assert fetch(good, tmp_path / "raw", local).read_bytes() == BODY
    assert server.asked == []
    assert fetch(bad, tmp_path / "raw", local).read_bytes() == BODY * 2
    assert server.names == ["b.zip"]
    assert "is another file" in caplog.text
    assert (local / "a.zip").read_bytes() == BODY


def test_a_file_that_its_publisher_corrects_is_taken_and_written_down(
    server: Server, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file = server.publish("a.xlsx", BODY, revised=True)
    server.files["a.xlsx"] = BODY + b"one more month"
    place = fetch(file, tmp_path)
    assert place.name == hashlib.sha256(server.files["a.xlsx"]).hexdigest()
    assert f"a.xlsx has changed since its card was written: {place.name}" in caplog.text
    assert fetch(file, tmp_path) == place
    assert "Range" not in server.asked[-1].headers


def test_a_page_that_says_sorry_is_not_a_correction(server: Server, tmp_path: Path) -> None:
    file = server.publish("a.xlsx", BODY, revised=True)
    server.files["a.xlsx"] = b"<html>We could not find it</html>"
    server.kind = "text/html; charset=utf-8"
    with pytest.raises(DownloadError, match="web page"):
        fetch(file, tmp_path)
    assert kept(tmp_path) == []


def source(*files: RawFile, reduce: Callable[[Path, Path], None] | None = None) -> SourceSpec:
    card = SourceCard(
        name="invented", homepage=SITE, license="CC0-1.0", redistributable=True, citation="Nobody", files=files
    )
    return SourceSpec(card, lambda _: (), reduce)


def test_a_source_is_a_folder_with_the_names_of_its_card(server: Server, tmp_path: Path) -> None:
    spec = source(server.publish("a.zip", b"a"), server.publish("2013/q1.zip", b"b"))
    folder = fetch_source("invented", spec, tmp_path)
    assert folder.parent == tmp_path / "raw/invented"
    assert {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()} == {
        "a.zip",
        "2013/q1.zip",
        "manifest.json",
    }
    assert ((folder / "a.zip").read_bytes(), (folder / "2013/q1.zip").read_bytes()) == (b"a", b"b")
    assert (tmp_path / "raw/invented/current").resolve() == folder
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["files"]["a.zip"]["sha256"] == hashlib.sha256(b"a").hexdigest()
    assert manifest["files"]["a.zip"]["url"] == SITE + "a.zip"
    moved = tmp_path.rename(tmp_path.with_name("elsewhere"))
    assert (moved / folder.relative_to(tmp_path) / "2013/q1.zip").read_bytes() == b"b"


def test_a_source_that_is_there_asks_for_nothing(server: Server, tmp_path: Path) -> None:
    spec = source(server.publish("a.zip", b"a"), server.publish("b.xlsx", b"b", revised=True))
    server.files["b.xlsx"] = b"corrected"
    folder = fetch_source("invented", spec, tmp_path)
    server.asked = []
    server.files["b.xlsx"] = b"corrected twice"
    assert fetch_source("invented", spec, tmp_path) == folder
    assert server.asked == []
    newer = fetch_source("invented", spec, tmp_path, again=True)
    assert server.names == ["b.xlsx"]
    assert ((newer / "b.xlsx").read_bytes(), (folder / "b.xlsx").read_bytes()) == (b"corrected twice", b"corrected")
    assert (tmp_path / "raw/invented/current").resolve() == newer


def test_a_cut_source_keeps_the_files_that_it_has(server: Server, tmp_path: Path) -> None:
    first, second = server.publish("a.zip", b"a"), server.publish("b.zip", b"b")
    del server.files["b.zip"]
    with pytest.raises(DownloadError):
        fetch_source("invented", source(first, second), tmp_path)
    assert not (tmp_path / "raw/invented").exists()
    server.files["b.zip"], server.asked = b"b", []
    folder = fetch_source("invented", source(first, second), tmp_path)
    assert server.names == ["b.zip"]
    assert (folder / "a.zip").read_bytes() == b"a"


def halve(original: Path, smaller: Path) -> None:
    smaller.write_bytes(original.read_bytes()[::2])


def test_a_source_that_reduces_its_files_does_not_keep_the_originals(server: Server, tmp_path: Path) -> None:
    files = [server.publish("a.zip", b"ab" * 100), server.publish("b.zip", b"cd" * 100)]
    folder = fetch_source("invented", source(*files, reduce=halve), tmp_path)
    assert ((folder / "a.zip").read_bytes(), (folder / "b.zip").read_bytes()) == (b"a" * 100, b"c" * 100)
    objects = {path.name for path in (tmp_path / "raw/objects").rglob("*") if path.is_file()}
    assert objects == {hashlib.sha256(half).hexdigest() for half in (b"a" * 100, b"c" * 100)}
    # one more quarter does not bring the others again
    server.asked = []
    more = fetch_source("invented", source(*files, server.publish("c.zip", b"ef" * 100), reduce=halve), tmp_path)
    assert server.names == ["c.zip"]
    assert (more / "b.zip").read_bytes() == (folder / "b.zip").read_bytes()


def test_a_source_never_takes_away_a_file_of_another(server: Server, tmp_path: Path) -> None:
    file = server.publish("a.zip", b"ab" * 100)
    whole = fetch_source("whole", source(file), tmp_path)
    fetch_source("reduced", source(file, reduce=halve), tmp_path)
    assert (whole / "a.zip").read_bytes() == b"ab" * 100


def test_files_reduced_with_other_code_bring_a_warning(
    server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    spec = source(server.publish("a.zip", b"a" * 100), reduce=halve)
    folder = fetch_source("invented", spec, tmp_path)

    def other_code(spec: SourceSpec) -> str:
        return "1" * 64

    monkeypatch.setattr(download, "_code", other_code)
    server.asked = []
    assert fetch_source("invented", spec, tmp_path) == folder
    assert "was reduced with other code" in caplog.text
    assert server.asked == []
    caplog.clear()
    assert fetch_source("invented", spec, tmp_path, again=True) == folder
    assert server.names == ["a.zip"]
    fetch_source("invented", spec, tmp_path)
    assert "other code" not in caplog.text


@pytest.mark.parametrize(
    ("one", "two", "repeated"), [("a", "a", "a"), ("a/b", "a//b", "a/b"), ("a/b", "./a/b/", "a/b"), ("a", "a/b", "a")]
)
def test_a_card_cannot_give_two_files_the_same_place(
    server: Server, tmp_path: Path, one: str, two: str, repeated: str
) -> None:
    file = server.publish("x", b"a")
    card = source(*(file.model_copy(update={"name": name}) for name in (one, two)))
    with pytest.raises(UserError, match=f"uses a name twice: {repeated}$"):
        fetch_source("invented", card, tmp_path)
    assert (server.asked, list(tmp_path.iterdir())) == ([], [])


def test_the_same_bytes_from_two_addresses_are_kept_once(server: Server, tmp_path: Path) -> None:
    one, two = server.publish("a.zip", BODY), server.publish("b.zip", BODY)
    assert fetch(one, tmp_path) == fetch(two, tmp_path)
    folder = fetch_source("invented", source(one, two), tmp_path)
    assert (folder / "a.zip").resolve() == (folder / "b.zip").resolve()
    assert len(kept(tmp_path / "raw/objects")) == 1


def test_files_may_wait_in_a_folder_for_each_source(server: Server, tmp_path: Path) -> None:
    files = [server.publish("a.zip", b"a"), server.publish("b.zip", b"b")]
    local = tmp_path / "local"
    (local / "invented").mkdir(parents=True)
    (local / "invented/a.zip").write_bytes(b"a")
    (local / "b.zip").write_bytes(b"b")
    fetch_source("invented", source(*files), tmp_path, local)
    assert server.asked == []


@pytest.mark.network
def test_a_real_file_arrives_as_it_was_published(tmp_path: Path) -> None:
    """The settings of the smallest Chronos-3, two kilobytes behind a redirection, at a fixed revision."""
    revision = "54f1ce6f9b179e4d276c025ba91ccb17c93df235"
    file = RawFile(
        name="config.json",
        url=f"https://huggingface.co/amazon/chronos-3-tiny/resolve/{revision}/config.json",
        sha256="987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5",
    )
    assert "architectures" in json.loads(fetch(file, tmp_path).read_text())
