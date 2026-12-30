"""What Git keeps and what it leaves out."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S607


def ignored(path: str) -> bool:
    done = git("check-ignore", "--no-index", path)
    assert done.returncode in {0, 1}, done.stderr
    return done.returncode == 0


@pytest.mark.parametrize("folder", ["data", "runs", "registry", "weights"])
def test_what_the_program_writes_stays_out_of_git(folder: str) -> None:
    assert ignored(f"{folder}/anything.json")


@pytest.mark.parametrize("folder", ["data", "runs", "registry", "weights", "store", "build"])
def test_no_module_and_no_result_is_ignored(folder: str) -> None:
    assert not ignored(f"src/quantlab/{folder}/module.py")
    assert not ignored(f"results/{folder}/table.csv")


def test_no_source_is_ignored() -> None:
    hidden = git("ls-files", "--others", "--ignored", "--exclude-standard", "--", "src", "results").stdout.splitlines()
    assert [path for path in hidden if not path.endswith((".pyc", ".so"))] == []
