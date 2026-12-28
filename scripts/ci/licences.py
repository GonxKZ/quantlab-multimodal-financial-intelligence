"""Compare the licences that Trivy finds with the ones that somebody has read: `.github/accepted-licences.toml`.

trivy image --scanners license --format json --output report.json ...
python scripts/ci/licences.py report.json
"""

import argparse
import json
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILE = Path(".github/accepted-licences.toml")


@dataclass(frozen=True, slots=True)
class Policy:
    python: frozenset[str]  # terms accepted in a Python package
    system: frozenset[str]  # terms accepted in a package of the operating system
    packages: Mapping[str, str]  # package -> its exact text, when it is not the name of a known licence


def read(file: Path) -> Policy:
    stored = tomllib.loads(file.read_text(encoding="utf-8"))
    return Policy(frozenset(stored["python"]), frozenset(stored["system"]), stored["packages"])


def met(licence: str, accepted: frozenset[str]) -> bool:
    """Whether the terms of an expression such as `(MIT OR GPL-3.0-only) AND BSD-3-Clause` are in the list."""
    terms = re.findall(r"[()]|[^\s()]+(?: WITH [^\s()]+)?", licence)

    def either() -> bool:
        value = both()
        while terms[:1] == ["OR"]:
            terms.pop(0)
            value = both() or value
        return value

    def both() -> bool:
        value = one()
        while terms[:1] == ["AND"]:
            terms.pop(0)
            value = one() and value
        return value

    def one() -> bool:
        term = terms.pop(0) if terms else ""
        if term != "(":
            return term in accepted
        value, closed = either(), terms[:1] == [")"]
        del terms[: int(closed)]
        return value and closed

    value = either()
    return licence in accepted or (value and not terms)  # words left over: it was not an expression


def refused(report: Mapping[str, Any], policy: Policy) -> list[str]:
    seen, wrong = 0, set[str]()
    for result in report.get("Results", []):
        accepted = policy.system if result["Target"] == "OS Packages" else policy.python
        rows: list[dict[str, Any]] = result.get("Licenses") or []
        seen += len(rows)
        for package, licence in ((row["PkgName"], row["Name"]) for row in rows):
            if policy.packages.get(package) != licence and not met(licence, accepted):
                wrong.add(f"{package} ({result['Target']}): {licence}")
    if not seen:
        raise ValueError("the report has no licence at all: something went wrong before")
    return sorted(wrong)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="refuse a licence that is not in the accepted list")
    parser.add_argument("report", type=Path)
    chosen = parser.parse_args(arguments)
    wrong = refused(json.loads(chosen.report.read_text(encoding="utf-8")), read(FILE))
    for line in wrong:
        print(f"error: licence outside the accepted list: {line}", file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
