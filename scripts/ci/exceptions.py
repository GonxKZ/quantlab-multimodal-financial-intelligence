"""Advisories that we live with for a while: `.github/security-exceptions.toml`.

    python -m ci.exceptions [--today 2027-01-31] [--trivy ignore.yaml]

It fails when one of them has expired, gives no reason or lasts too long. With `--trivy` it also writes them in the
format of that scanner, so there is one list for every tool.
"""

import argparse
import json
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

FILE = Path(".github/security-exceptions.toml")
LONGEST = 180  # days


@dataclass(frozen=True, slots=True)
class Accepted:
    id: str
    aliases: tuple[str, ...]
    package: str
    reason: str
    expires: date


def read(file: Path, today: date) -> tuple[Accepted, ...]:
    """Every exception, or `ValueError` with the first one that nobody should accept."""
    rows: list[dict[str, Any]] = tomllib.loads(file.read_text(encoding="utf-8")).get("advisory", [])
    accepted: list[Accepted] = []
    for row in rows:
        if wrong := set(row) ^ {"id", "aliases", "package", "reason", "expires"}:
            raise ValueError(f"{row.get('id', 'an exception')} has missing or unknown fields: {sorted(wrong)}")
        one = Accepted(row["id"], tuple(row["aliases"]), row["package"], row["reason"].strip(), row["expires"])
        if not one.reason:
            raise ValueError(f"{one.id} gives no reason")
        if one.expires < today:
            raise ValueError(f"{one.id} expired on {one.expires}: look for a new version of {one.package}")
        if (one.expires - today).days > LONGEST:
            raise ValueError(f"{one.id} lasts more than {LONGEST} days")
        accepted.append(one)
    return tuple(accepted)


def trivy_ignore(accepted: Sequence[Accepted]) -> str:
    lines = ["vulnerabilities:"] if accepted else ["vulnerabilities: []"]
    for one in accepted:
        for name in (one.id, *one.aliases):
            lines += [f"  - id: {name}", f"    expired_at: {one.expires}", f"    statement: {json.dumps(one.reason)}"]
    return "\n".join(lines) + "\n"


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="check the accepted advisories")
    parser.add_argument("--file", type=Path, default=FILE)
    parser.add_argument("--today", type=date.fromisoformat, default=datetime.now(UTC).date())
    parser.add_argument("--trivy", type=Path, help="write them here too, as a .trivyignore.yaml")
    chosen = parser.parse_args(arguments)
    try:
        accepted = read(chosen.file, chosen.today)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if chosen.trivy:
        chosen.trivy.write_text(trivy_ignore(accepted), encoding="utf-8")
    for one in accepted:
        print(f"{one.id} ({one.package}) accepted until {one.expires}: {one.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
