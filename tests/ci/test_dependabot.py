"""Dependabot can renew what it watches. GitHub refuses its pull requests when they change a file inside `.github`.

The workflows are the exception, and their entry looks at the root.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
UPDATES: list[dict[str, Any]] = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))["updates"]
WATCHED = [(e["package-ecosystem"], folder) for e in UPDATES for folder in e.get("directories", [e.get("directory")])]


@pytest.mark.parametrize(("ecosystem", "folder"), WATCHED)
def test_nothing_that_has_to_be_renewed_lives_inside_dot_github(ecosystem: str, folder: str) -> None:
    assert not folder.strip("/").startswith((".github", "*")), "nor a pattern that reaches it"


def test_the_images_of_the_scanners_are_renewed() -> None:
    script = (ROOT / "scripts/ci/tool").read_text(encoding="utf-8")
    files = set(re.findall(r"\S+/Dockerfile", script))
    assert files
    for file in files:
        assert (ROOT / file).is_file()
        assert ("docker", f"/{Path(file).parent}") in WATCHED
