"""A folder appears complete or does not appear, and two processes never write the same thing."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from quantlab import files


def test_the_digest_of_a_file_is_the_one_of_its_content(tmp_path: Path) -> None:
    file = tmp_path / "a"
    file.write_bytes(b"one\n" * 100_000)
    assert files.sha256(file) == hashlib.sha256(b"one\n" * 100_000).hexdigest()


def test_a_folder_moves_to_its_place_with_everything_inside(tmp_path: Path) -> None:
    written, place = tmp_path / "written", tmp_path / "place"
    (written / "deep").mkdir(parents=True)
    (written / "deep/file").write_text("all of it")
    files.appear(written, place)
    assert (place / "deep/file").read_text() == "all of it"
    assert not written.exists()


def test_what_is_already_there_stays(tmp_path: Path) -> None:
    for name in ("written", "place"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file").write_text(name)
    with pytest.raises(FileExistsError):
        files.appear(tmp_path / "written", tmp_path / "place")
    assert (tmp_path / "place/file").read_text() == "place"


HOLDER = """
import sys, time
from pathlib import Path
from quantlab import files
with files.alone(Path(sys.argv[1])):
    print("inside", flush=True)
    time.sleep(60)
"""


def test_the_second_process_waits_and_a_dead_one_holds_nothing(tmp_path: Path) -> None:
    lock = tmp_path / "folder/lock"
    first = subprocess.Popen([sys.executable, "-c", HOLDER, str(lock)], stdout=subprocess.PIPE, text=True)
    assert first.stdout is not None
    assert first.stdout.readline() == "inside\n"
    second = subprocess.Popen([sys.executable, "-c", HOLDER, str(lock)], stdout=subprocess.PIPE, text=True)
    assert second.stdout is not None
    with pytest.raises(subprocess.TimeoutExpired):
        second.wait(timeout=5)
    first.kill()
    assert second.stdout.readline() == "inside\n"
    second.kill()
    for process in (first, second):
        process.communicate()


def test_a_lock_leaves_nothing_behind(tmp_path: Path) -> None:
    lock = tmp_path / "folder/lock"
    for _ in range(2):
        with files.alone(lock):
            assert lock.exists()
        assert not lock.exists()


TURNS = """
import sys
from pathlib import Path
from quantlab import files
lock, total = Path(sys.argv[1]), Path(sys.argv[2])
for _ in range(1000):
    with files.alone(lock):
        total.write_text(str(int(total.read_text()) + 1))
"""


def test_nobody_falls_or_enters_at_once_in_a_thousand_turns_each(tmp_path: Path) -> None:
    """Whoever ends deletes the lock, and somebody else is always looking at it."""
    total = tmp_path / "total"
    total.write_text("0")
    command = [sys.executable, "-c", TURNS, str(tmp_path / "lock"), str(total)]
    crowd = [subprocess.Popen(command) for _ in range(6)]
    assert [process.wait() for process in crowd] == [0] * 6
    assert total.read_text() == "6000"
    assert list(tmp_path.iterdir()) == [total]
