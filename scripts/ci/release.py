"""Print the notes of a release, or fail when the tag, the package and the changelog do not agree.

    PYTHONPATH=scripts python -m ci.release > notes.md

GitHub says in `GITHUB_REF_TYPE` whether there is a tag. Without one it is a rehearsal, and the notes come from the
section called `Unreleased`.
"""

import os
import re
import sys
import tomllib
from pathlib import Path


def notes(changelog: str, version: str, tag: str | None) -> str:
    """The section of the changelog for `version`, which has a date, or the unreleased one."""
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"the tag is {tag} and the package is {version}")
    title = "Unreleased" if tag is None else rf"{re.escape(version)} - \d{{4}}-\d{{2}}-\d{{2}}"
    found = re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", changelog, re.MULTILINE | re.DOTALL)
    if not found:
        raise ValueError(f"the changelog has no section for {'Unreleased' if tag is None else version}")
    return found[1].strip() + "\n"


def main() -> int:
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    tag = os.environ["GITHUB_REF_NAME"] if os.environ.get("GITHUB_REF_TYPE") == "tag" else None
    print(notes(Path("CHANGELOG.md").read_text(encoding="utf-8"), version, tag), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
