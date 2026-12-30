"""Versions on disk: numbered, whole or absent, checked byte by byte, with a history that nobody edits."""

import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from quantlab.errors import UnknownNameError, UserError
from quantlab.registry.store import AlteredVersionError, Registry

NAME = "volatility"


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    return Registry(tmp_path / "registry")


def move(registry: Registry, alias: str, version: int, reason: str = "because", by: str = "me") -> None:
    registry.write(NAME, "moved", version, reason, by, alias=alias)


def two_files(folder: Path, number: int) -> None:
    (folder / "card.json").write_text(f'{{"version": {number}}}')
    (folder / "parts").mkdir()
    (folder / "parts/weights.bin").write_bytes(bytes(range(256)))


def test_a_version_is_the_next_number_and_does_not_change(registry: Registry) -> None:
    assert registry.names() == ()
    assert registry.versions(NAME) == ()
    assert [registry.add(NAME, two_files) for _ in range(3)] == [1, 2, 3]
    assert registry.versions(NAME) == (1, 2, 3)
    assert registry.names() == (NAME,)
    assert (registry.place(NAME, 2) / "card.json").read_text() == '{"version": 2}'


def test_who_fails_half_way_leaves_nothing(registry: Registry) -> None:
    def fail(folder: Path, number: int) -> None:
        two_files(folder, number)
        raise OSError("the disk is full")

    with pytest.raises(OSError, match="the disk is full"):
        registry.add(NAME, fail)
    assert (registry.versions(NAME), registry.names()) == ((), ())
    assert registry.add(NAME, two_files) == 1


KILLED = """
import sys, time
from pathlib import Path
from quantlab.registry.store import Registry

def fill(folder, number):
    (folder / "card.json").write_text("half")
    print("writing", flush=True)
    time.sleep(60)

Registry(Path(sys.argv[1])).add("volatility", fill)
"""


def test_who_is_killed_half_way_leaves_nothing_and_blocks_nobody(registry: Registry) -> None:
    process = subprocess.Popen([sys.executable, "-c", KILLED, str(registry.folder)], stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    assert process.stdout.readline() == "writing\n"
    process.kill()
    process.communicate()
    assert registry.versions(NAME) == ()
    assert registry.add(NAME, two_files) == 1
    assert sorted(path.name for path in registry.place(NAME, 1).iterdir()) == ["SHA256SUMS", "card.json", "parts"]


CROWD = """
import sys
from pathlib import Path
from quantlab.registry.store import Registry

registry, me = Registry(Path(sys.argv[1])), sys.argv[2]

def fill(folder, number):
    (folder / "card.json").write_text(f"{number} is of {me}")

for turn in range(6):
    number = registry.add("volatility", fill)
    registry.write("volatility", "moved", number, f"turn {turn} of {me}", me, alias=f"mine-{me}")
"""


def test_processes_that_register_at_once_never_share_a_number_nor_lose_a_line(registry: Registry) -> None:
    crowd = [subprocess.Popen([sys.executable, "-c", CROWD, str(registry.folder), f"{who}"]) for who in range(4)]
    assert [process.wait() for process in crowd] == [0] * 4
    assert registry.versions(NAME) == tuple(range(1, 25))
    log = registry.log(NAME)
    assert sorted(entry.reason for entry in log) == sorted(
        f"turn {turn} of {who}" for turn in range(6) for who in range(4)
    )
    for entry in log:
        assert (registry.place(NAME, entry.version) / "card.json").read_text() == f"{entry.version} is of {entry.by}"


@pytest.mark.parametrize("name", ["card.json", "parts/weights.bin", "SHA256SUMS"])
def test_one_changed_byte_is_enough(registry: Registry, name: str) -> None:
    registry.add(NAME, two_files)
    file = registry.place(NAME, 1) / name
    good = file.read_bytes()
    for position in range(len(good)):
        file.write_bytes(good[:position] + bytes([good[position] ^ 1]) + good[position + 1 :])
        with pytest.raises(AlteredVersionError, match="volatility 1"):
            registry.place(NAME, 1)
    file.write_bytes(good)
    registry.place(NAME, 1)


def test_a_file_more_or_a_file_less_is_said_by_its_name(registry: Registry) -> None:
    registry.add(NAME, two_files)
    folder = registry.place(NAME, 1)
    (folder / "parts/another.bin").touch()
    with pytest.raises(AlteredVersionError, match=r"parts/another\.bin"):
        registry.place(NAME, 1)
    (folder / "parts/another.bin").unlink()
    (folder / "parts/weights.bin").unlink()
    with pytest.raises(AlteredVersionError, match=r"parts/weights\.bin"):
        registry.place(NAME, 1)
    (folder / "SHA256SUMS").unlink()
    with pytest.raises(AlteredVersionError, match="SHA256SUMS"):
        registry.place(NAME, 1)


@pytest.mark.parametrize("name", ["", ".", "..", "../outside", "/etc", "a/b", "Volatility", "a/", "a..b", "a\n"])
def test_a_name_never_leads_out(registry: Registry, name: str) -> None:
    (registry.folder.parent / "outside/000001").mkdir(parents=True)
    for order in (registry.versions, registry.log, registry.aliases, registry.find):
        with pytest.raises(UnknownNameError):
            order(name)
    with pytest.raises(UnknownNameError):
        registry.place(name, 1)
    with pytest.raises(UnknownNameError):
        registry.add(name, two_files)


@pytest.mark.parametrize("which", ["../000001", "champion/..", "CHAMPION", "1.0", "-1", "champion@2", " champion", "³"])
def test_neither_does_an_alias(registry: Registry, which: str) -> None:
    registry.add(NAME, two_files)
    with pytest.raises(UnknownNameError):
        registry.find(f"{NAME}@{which}")
    with pytest.raises(UserError):
        move(registry, which, 1)


def _link_the_name(folder: Path) -> None:
    folder.rename(folder.parent.parent / "outside")
    folder.symlink_to(folder.parent.parent / "outside")


def _link_the_version(folder: Path) -> None:
    (folder / "000001").rename(folder.parent.parent / "outside")
    (folder / "000001").symlink_to(folder.parent.parent / "outside")


def _link_a_folder(folder: Path) -> None:
    (folder / "000001/parts").rename(folder.parent.parent / "outside")
    (folder / "000001/parts").symlink_to(folder.parent.parent / "outside")


def _link_a_file(folder: Path) -> None:
    (folder / "000001/parts/weights.bin").rename(folder.parent.parent / "outside")
    (folder / "000001/parts/weights.bin").symlink_to(folder.parent.parent / "outside")


@pytest.mark.parametrize("change", [_link_the_name, _link_the_version, _link_a_folder, _link_a_file])
def test_a_link_is_not_followed_although_the_bytes_are_the_same(
    registry: Registry, change: Callable[[Path], None]
) -> None:
    registry.add(NAME, two_files)
    registry.place(NAME, 1)
    change(registry.folder / NAME)
    with pytest.raises(AlteredVersionError, match="link"):
        registry.place(NAME, 1)


def test_a_linked_history_is_not_read(registry: Registry, tmp_path: Path) -> None:
    registry.add(NAME, two_files)
    move(registry, "champion", 1)
    log = registry.folder / NAME / "log.jsonl"
    log.rename(tmp_path / "outside")
    log.symlink_to(tmp_path / "outside")
    with pytest.raises(AlteredVersionError, match="link"):
        registry.aliases(NAME)


def test_the_registry_itself_may_be_on_another_disk(registry: Registry, tmp_path: Path) -> None:
    registry.add(NAME, two_files)
    (tmp_path / "link").symlink_to(registry.folder)
    Registry(tmp_path / "link").place(NAME, 1)


def test_an_alias_is_the_last_line_that_moved_it(registry: Registry) -> None:
    for _ in range(3):
        registry.add(NAME, two_files)
    assert registry.aliases(NAME) == {}
    with pytest.raises(UnknownNameError, match="champion"):
        registry.find(NAME)
    move(registry, "champion", 2, "it won in the validation")
    move(registry, "candidate", 3, "newer data")
    move(registry, "champion", 1, "the second one fails with the new prices", "you")
    assert registry.aliases(NAME) == {"champion": 1, "candidate": 3}
    assert registry.find(NAME) == registry.find(f"{NAME}@champion") == (NAME, 1)
    assert registry.find(f"{NAME}@candidate") == registry.find(f"{NAME}@3") == (NAME, 3)
    log = registry.log(NAME)
    assert [(entry.alias, entry.version, entry.reason, entry.by) for entry in log] == [
        ("champion", 2, "it won in the validation", "me"),
        ("candidate", 3, "newer data", "me"),
        ("champion", 1, "the second one fails with the new prices", "you"),
    ]
    assert all(entry.at.tzinfo is not None for entry in log)


@pytest.mark.parametrize("reason", ["", "  ", "\n"])
def test_nobody_moves_an_alias_without_saying_why(registry: Registry, reason: str) -> None:
    registry.add(NAME, two_files)
    with pytest.raises(UserError, match="why"):
        move(registry, "champion", 1, reason)
    assert registry.log(NAME) == ()


def test_an_alias_needs_a_version_that_is_whole(registry: Registry) -> None:
    registry.add(NAME, two_files)
    with pytest.raises(UnknownNameError, match="there is no version 2"):
        move(registry, "champion", 2)
    with pytest.raises(UnknownNameError, match="there is no version 2"):
        registry.find(f"{NAME}@2")
    (registry.folder / NAME / "000001/card.json").write_text("{}")
    with pytest.raises(AlteredVersionError):
        move(registry, "champion", 1)


def test_an_edited_history_is_not_believed(registry: Registry) -> None:
    for number in (1, 2):
        registry.add(NAME, two_files)
        move(registry, "champion", number)
    file = registry.folder / NAME / "log.jsonl"
    good = file.read_bytes()
    for position in range(len(good)):
        file.write_bytes(good[:position] + bytes([good[position] ^ 1]) + good[position + 1 :])
        with pytest.raises(AlteredVersionError, match="history"):
            registry.aliases(NAME)
    first, second = good.splitlines(keepends=True)
    for lines in (second, second + first, first + first):  # a line less, in another order or twice
        file.write_bytes(lines)
        with pytest.raises(AlteredVersionError, match="history"):
            registry.aliases(NAME)


def test_the_number_of_a_deleted_version_is_not_used_again(registry: Registry) -> None:
    for _ in range(2):
        registry.add(NAME, two_files)
    move(registry, "champion", 2)
    shutil.rmtree(registry.folder / NAME / "000002")
    assert registry.add(NAME, two_files) == 3
    with pytest.raises(UnknownNameError, match="there is no version 2"):
        registry.find(NAME)
