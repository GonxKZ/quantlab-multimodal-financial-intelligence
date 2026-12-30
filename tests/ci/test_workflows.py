"""The workflows keep the promises that the branch protection relies on."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))


def read(file: Path) -> dict[Any, Any]:
    return yaml.safe_load(file.read_text(encoding="utf-8"))


def test_required_waits_for_every_other_job() -> None:
    jobs = read(ROOT / ".github/workflows/ci.yml")["jobs"]
    assert set(jobs["required"]["needs"]) == set(jobs) - {"required"}
    assert jobs["required"]["if"] == "always()"


def test_ci_calls_the_checks_of_security_and_integration() -> None:
    called = {job.get("uses") for job in read(ROOT / ".github/workflows/ci.yml")["jobs"].values()}
    assert {"./.github/workflows/security.yml", "./.github/workflows/integration.yml"} <= called


@pytest.mark.parametrize("file", WORKFLOWS, ids=lambda file: file.stem)
def test_every_action_is_pinned_by_its_whole_digest(file: Path) -> None:
    for used in re.findall(r"uses:\s*(\S+)", file.read_text(encoding="utf-8")):
        assert used.startswith("./") or re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", used), used


@pytest.mark.parametrize("file", WORKFLOWS, ids=lambda file: file.stem)
def test_a_workflow_may_only_read_unless_a_job_says_more(file: Path) -> None:
    assert read(file)["permissions"] == {"contents": "read"}


@pytest.mark.parametrize("file", WORKFLOWS, ids=lambda file: file.stem)
def test_a_step_stops_at_any_command_of_a_pipe(file: Path) -> None:
    """Otherwise a check that cannot read its report hands on nothing, and nothing looks like no problem."""
    assert read(file)["defaults"]["run"]["shell"] == "bash"
