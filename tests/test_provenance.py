"""What a run says about the code and the machine that made it."""

import subprocess
import sys
from pathlib import Path

import pytest

from quantlab import provenance
from quantlab.contracts.models import Runtime
from quantlab.files import sha256


@pytest.fixture
def package(tmp_path: Path) -> Path:
    folder = tmp_path / "invented"
    (folder / "parts").mkdir(parents=True)
    contents = {
        "__init__.py": "",
        "parts/__init__.py": "",
        "model.py": "import json\nfrom invented.parts import one\n",
        "parts/one.py": "def late():\n    from invented import two\n    return two\n",
        "two.py": "LEVEL = 1\n",
        "other.py": "",
    }
    for name, text in contents.items():
        (folder / name).write_text(text)
    return folder


def digest(package: Path, change: str = "") -> str:
    """The digest in a process of its own, which may change the code after looking at it once."""
    look = "print(provenance.code('invented.model'))"
    script = "\n".join(["from pathlib import Path", "from quantlab import provenance", look, change, look])
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=package.parent, check=True, capture_output=True, text=True
    )
    first, second = done.stdout.split()
    assert first == second
    return first


def test_the_digest_covers_what_the_code_imports_and_nothing_else(package: Path) -> None:
    before = digest(package)
    (package / "other.py").write_text("LEVEL = 3\n")
    assert digest(package) == before
    (package / "two.py").write_text("LEVEL = 2\n")
    assert digest(package) != before


@pytest.mark.parametrize(
    ("file", "line"),
    [
        ("parts/one.py", "from ._helper import LEVEL"),
        ("parts/one.py", "from . import _helper"),
        ("parts/one.py", "def late():\n    from ..parts._helper import LEVEL"),
        ("parts/__init__.py", "from ._helper import LEVEL"),
        ("__init__.py", "from .parts import _helper"),
    ],
)
def test_a_relative_import_is_followed_like_any_other(
    package: Path, monkeypatch: pytest.MonkeyPatch, file: str, line: str
) -> None:
    (package / "parts/_helper.py").write_text("LEVEL = 1\n")
    (package / file).write_text(f"{line}\n")
    monkeypatch.setattr(sys, "path", [str(package.parent), *sys.path])
    assert "invented.parts._helper" in provenance.modules("invented.parts.one")


def test_an_edit_during_a_long_search_does_not_reach_the_code_in_memory(package: Path) -> None:
    before = digest(package)
    assert digest(package, "Path('invented/two.py').write_text('LEVEL = 2')") == before
    assert digest(package) != before


def test_the_digest_of_a_model_with_a_compiled_part_covers_it() -> None:
    assert any(file.suffix == ".so" for file in provenance.modules("quantlab._native").values())
    assert "quantlab.rolling" in provenance.modules("quantlab.models.reference.ewma")


def git(folder: Path, *arguments: str) -> str:
    who = ["-c", "user.name=nobody", "-c", "user.email=nobody@example.org", "-c", "core.hooksPath=/dev/null"]
    command = ["git", "-C", str(folder), *who, *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def test_the_commit_is_the_one_of_the_repository_that_has_the_code(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    for name, text in {"src/code.py": "", "uv.lock": "version = 1\n", ".gitignore": "/venv/\n"}.items():
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "one")
    found = provenance.checkout(tmp_path / "src/code.py")
    assert found.commit == git(tmp_path, "rev-parse", "HEAD")
    assert found.clean
    assert found.lock_sha256 == sha256(tmp_path / "uv.lock")
    (tmp_path / "src/code.py").write_text("changed = True\n")
    assert not provenance.checkout(tmp_path / "src/code.py").clean


def test_an_installed_package_does_not_take_the_commit_of_the_folder_around_it(tmp_path: Path) -> None:
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv/code.py").write_text("")
    (tmp_path / ".gitignore").write_text("/venv/\n")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--quiet", "--message", "one")
    found = provenance.checkout(tmp_path / "venv/code.py")
    assert (found.commit, found.clean, found.lock_sha256) == (None, False, None)


def test_the_machine_describes_itself() -> None:
    machine = provenance.hardware(Runtime(threads=2))
    assert machine.cpu
    assert machine.threads == 2
    assert machine.versions.keys() >= {"python", "numpy", "polars", "pydantic"}
    assert machine.peak_ram_mib > 50
    assert (machine.gpu, machine.driver, machine.peak_gpu_mib) == (None, None, None)
