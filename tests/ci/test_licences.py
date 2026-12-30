"""Nothing travels inside the image under a licence that nobody read."""

from pathlib import Path

import pytest

from ci.licences import Policy, main, refused

POLICY = Policy(
    python=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    system=frozenset({"GPL-3.0-only"}),
    packages={"odd": "Mine"},
)


def report(kind: str, package: str, licence: str) -> dict[str, object]:
    return {"Results": [{"Class": "license", "Target": kind, "Licenses": [{"PkgName": package, "Name": licence}]}]}


@pytest.mark.parametrize(
    "licence", ["MIT", "Apache-2.0 AND MIT", "GPL-3.0-only OR MIT", "(MIT OR GPL-3.0-only) AND BSD-3-Clause"]
)
def test_an_expression_is_accepted_when_its_terms_can_be_met(licence: str) -> None:
    assert refused(report("Python", "thing", licence), POLICY) == []


@pytest.mark.parametrize("licence", ["GPL-3.0-only", "MIT AND GPL-3.0-only", "Ask the author"])
def test_anything_else_is_refused(licence: str) -> None:
    assert refused(report("Python", "thing", licence), POLICY) == [f"thing (Python): {licence}"]


def test_the_system_has_its_own_list() -> None:
    assert refused(report("OS Packages", "bash", "GPL-3.0-only"), POLICY) == []
    assert refused(report("OS Packages", "bash", "Proprietary"), POLICY) == ["bash (OS Packages): Proprietary"]


def test_a_package_read_by_a_person_is_accepted_only_with_the_text_that_was_read() -> None:
    assert refused(report("Python", "odd", "Mine"), POLICY) == []
    assert refused(report("Python", "odd", "Mine, but changed"), POLICY) == ["odd (Python): Mine, but changed"]


def test_a_report_without_licences_is_an_error() -> None:
    with pytest.raises(ValueError, match="no licence"):
        refused({"Results": []}, POLICY)


@pytest.mark.parametrize("written", [None, "", "{", '{"Results": []}'], ids=["none", "empty", "broken", "nothing"])
def test_a_report_that_says_nothing_does_not_pass(tmp_path: Path, written: str | None) -> None:
    report = tmp_path / "report.json"
    if written is not None:
        report.write_text(written)
    with pytest.raises((OSError, ValueError)):
        main([str(report)])
