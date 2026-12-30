"""What `pip-audit` says is read with care: a package that it skipped was not audited."""

import json
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from ci.audit import locked, main, problems
from ci.exceptions import Accepted

ROOT = Path(__file__).parents[2]
ACCEPTED = (Accepted("CVE-1", ("GHSA-1",), "thing", "Nobody calls it.", date(2027, 1, 1)),)


def test_every_package_of_the_lock_is_asked_about_without_the_suffix_of_its_build() -> None:
    asked = locked(ROOT / "uv.lock")
    assert "torch==2.16.0" in asked
    assert not [line for line in asked if "+" in line or line.startswith("quantlab=")]
    assert len(asked) == len(set(asked)) > 140


def report(name: str, version: str, *advisories: dict[str, Any]) -> dict[str, Any]:
    return {"dependencies": [{"name": name, "version": version, "vulns": list(advisories)}]}


def test_an_advisory_without_exception_is_a_problem() -> None:
    assert problems(report("thing", "1", {"id": "CVE-2", "aliases": []}), ACCEPTED)[0] == "thing 1 has CVE-2"


def test_an_exception_covers_its_package_and_no_other() -> None:
    known = {"id": "GHSA-1", "aliases": ["CVE-1"]}
    assert problems(report("thing", "1", known), ACCEPTED) == []
    assert problems(report("other", "1", known), ACCEPTED)[0] == "other 1 has GHSA-1"


def test_a_package_that_was_skipped_is_a_problem() -> None:
    skipped = {"dependencies": [{"name": "torch", "skip_reason": "not found on PyPI: torch (2.16.0+cpu)"}]}
    assert problems(skipped, ()) == ["torch was not audited: not found on PyPI: torch (2.16.0+cpu)"]


def test_an_exception_that_covers_nothing_has_to_go() -> None:
    assert problems(report("thing", "2"), ACCEPTED) == ["CVE-1 of thing is not there any more: remove its exception"]


@pytest.mark.parametrize(
    ("written", "passes"),
    [
        (None, False),
        ("", False),
        ("{", False),
        (json.dumps({"dependencies": []}), False),
        (json.dumps({"dependencies": [{"name": "thing", "version": "1", "vulns": []}]}), True),
    ],
    ids=["none", "empty", "broken", "nothing audited", "good"],
)
def test_a_report_that_says_nothing_does_not_pass(
    monkeypatch: pytest.MonkeyPatch, written: str | None, *, passes: bool
) -> None:
    def audit(command: Sequence[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        (answer,) = (word.removeprefix("--output=") for word in command if word.startswith("--output="))
        if written is not None:
            Path(answer).write_text(written)
        return subprocess.CompletedProcess(command, 0)

    def one_package(lock: Path) -> list[str]:
        return ["thing==1"]

    def none_accepted(file: Path, today: date) -> tuple[Accepted, ...]:
        return ()

    monkeypatch.setattr("ci.audit.subprocess.run", audit)
    monkeypatch.setattr("ci.audit.locked", one_package)
    monkeypatch.setattr("ci.audit.read", none_accepted)
    try:
        failed = main() != 0
    except ValueError:  # it is not JSON, and the command ends with a trace and a 1
        failed = True
    assert failed != passes
