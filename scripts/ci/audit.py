"""Ask `pip-audit` about every package of `uv.lock`, for any combination of extras.

`pip-audit` skips what it does not find on PyPI and only leaves a note. The builds of PyTorch are called `2.16.0+cpu`,
so they lose that suffix before the question, and a package that is skipped anyway is an error.
"""

import json
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ci.exceptions import FILE, Accepted, read


def locked(file: Path) -> list[str]:
    """`name==version` of every package that comes from an index."""
    packages: list[dict[str, Any]] = tomllib.loads(file.read_text(encoding="utf-8"))["package"]
    return sorted({f"{p['name']}=={p['version'].split('+')[0]}" for p in packages if "registry" in p["source"]})


def problems(report: Mapping[str, Any], accepted: Sequence[Accepted]) -> list[str]:
    """One sentence for each thing that somebody has to look at."""
    found: list[str] = []
    used: set[str] = set()
    for package in report["dependencies"]:
        if "skip_reason" in package:
            found.append(f"{package['name']} was not audited: {package['skip_reason']}")
        for advisory in package.get("vulns", []):
            names = {advisory["id"], *advisory["aliases"]}
            covering = [a for a in accepted if a.package == package["name"] and names & {a.id, *a.aliases}]
            used |= {a.id for a in covering}
            if not covering:
                found.append(f"{package['name']} {package['version']} has {advisory['id']}")
    gone = [a for a in accepted if a.id not in used]
    return found + [f"{a.id} of {a.package} is not there any more: remove its exception" for a in gone]


def main() -> int:
    accepted, packages = read(FILE, datetime.now(UTC).date()), locked(Path("uv.lock"))
    with tempfile.TemporaryDirectory() as folder:
        asked, answer = Path(folder, "requirements.txt"), Path(folder, "report.json")
        asked.write_text("\n".join(packages) + "\n", encoding="utf-8")
        options = ["--no-deps", "--disable-pip", "--progress-spinner=off", "--format=json"]
        command = [sys.executable, "-m", "pip_audit", *options, f"--requirement={asked}", f"--output={answer}"]
        done = subprocess.run(command, check=False)  # 1 means that it found something, and that is read below
        if done.returncode not in (0, 1) or not answer.exists():
            return done.returncode or 1
        report = json.loads(answer.read_text(encoding="utf-8"))
    wrong, audited = problems(report, accepted), len(report["dependencies"])
    if audited != len(packages):
        wrong.append(f"the lock has {len(packages)} packages and the report speaks of {audited}")
    print(f"{audited} packages audited, {len(accepted)} accepted advisories")
    for problem in wrong:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
