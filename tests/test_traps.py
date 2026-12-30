"""Components that cheat. The battery has to find each one by its file and fail it, with nobody pointing at it."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from quantlab import provenance

ROOT = Path(__file__).parents[1]
CAUGHT_BY = {
    "features/market/everyone_average": "test_a_feature_never_reads_the_future",
    "features/market/next_day": "test_a_feature_never_reads_the_future",
    "models/reference/learns_from_everyone": "test_a_model_learns_nothing_from_a_company_that_enters_later",
    "models/reference/reads_ahead": "test_a_model_keeps_its_contract",
    "placebos/filings/shuffles_history": "test_a_substitute_does_not_know_the_future_either",
    "placebos/filings/shuffles_owners": "test_a_substitute_does_not_know_the_future_either",
    "placebos/market/brings_forward": "test_a_substitute_does_not_know_the_future_either",
    "postprocess/unresolved": "test_a_step_only_uses_outcomes_that_were_known",
    "sources/no_digest": "test_a_source_has_a_card_and_every_file_a_digest",
}
# an editable install points at the original sources: without its finder, the copy is what is tested
BATTERY = """
import sys
from pathlib import Path

sys.meta_path = [finder for finder in sys.meta_path if "Redirecting" not in type(finder).__name__]
sys.path.insert(0, "src")
import pytest
import quantlab

assert Path(quantlab.__file__).is_relative_to(Path.cwd()), quantlab.__file__
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "--tb=no", "-rf", "tests/test_contracts.py", *sys.argv[1:]]))
"""


def test_every_trap_is_tried() -> None:
    folder = ROOT / "tests/traps"
    assert {file.relative_to(folder).with_suffix("").as_posix() for file in folder.rglob("*.py")} == CAUGHT_BY.keys()


@pytest.mark.parametrize(("trap", "test"), CAUGHT_BY.items(), ids=[name.rpartition("/")[2] for name in CAUGHT_BY])
def test_the_battery_catches_it(trap: str, test: str, tmp_path: Path) -> None:
    for name in ("src", "tests", "configs"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__", "traps"))
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    shutil.copy(provenance.modules("quantlab._native")["quantlab._native"], tmp_path / "src/quantlab")
    shutil.copy(ROOT / f"tests/traps/{trap}.py", tmp_path / f"src/quantlab/{trap}.py")
    name = Path(trap).name
    done = subprocess.run(
        [sys.executable, "-c", BATTERY, "-k", name], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    failed = re.findall(r"^FAILED \S+::(\w+)\[(\S+)\]", done.stdout, re.MULTILINE)
    assert failed, done.stdout + done.stderr
    assert {found for found, _ in failed} == {test}
    assert all(name in parameters for _, parameters in failed)
