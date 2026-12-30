"""What a person looked up and wrote down, because no file of the sources says it: `configs/universe/`.

Each line has its proof. A line about a report gives its accession number, which finds it in the archive of the SEC.
"""

import tomllib
from datetime import date
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, ValidationError, model_validator

from quantlab.contracts.models import Strict
from quantlab.errors import ConfigError

Accession = Annotated[str, Field(pattern=r"^\d{10}-\d{2}-\d{6}$")]


class Fund(Strict):
    """Chosen by what it moved in the first half of 2011, not by what it is today."""

    symbol: str
    follows: str
    dollars: float = Field(gt=0)  # median of a day, from January to June of 2011


class ShareClass(Strict):
    """A symbol whose company writes another one in its reports: usually, the one of its other class of shares."""

    symbol: str
    named: str
    since: date | None = None
    until: date | None = None
    proof: Accession

    def holds(self, day: date) -> bool:
        return (self.since is None or self.since <= day) and (self.until is None or day <= self.until)


class Company(Strict):
    """Days when the reports that name a symbol are of another company than the one of its prices."""

    symbol: str
    since: date
    until: date
    cik: int
    proof: Accession
    why: str


class Change(Strict):
    """The first session of a symbol in the hands of another company, when there was no pause between both."""

    symbol: str
    day: date
    proof: Accession
    why: str


class Lists(Strict):
    funds: tuple[Fund, ...] = ()
    classes: tuple[ShareClass, ...] = ()
    companies: tuple[Company, ...] = ()
    changes: tuple[Change, ...] = ()

    @model_validator(mode="after")
    def _once(self) -> Self:
        for lines in (self.funds, self.classes, self.companies, self.changes):
            said = [line.model_dump_json(include={"symbol", "named", "since", "day"}) for line in lines]
            if repeated := sorted({line for line in said if said.count(line) > 1}):
                raise ValueError(f"written twice: {', '.join(repeated)}")
        return self


def read(folder: Path) -> Lists:
    """Every file of `configs/universe`. Each one has the lines of one or more of the lists."""
    found: dict[str, object] = {}
    for file in sorted(folder.glob("*.toml")):
        try:
            content = tomllib.loads(file.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            raise ConfigError(f"{file}: {error}") from error
        if repeated := found.keys() & content.keys():
            raise ConfigError(f"{file}: another file has '{', '.join(sorted(repeated))}' already")
        found |= content
    try:
        return Lists.model_validate(found)
    except ValidationError as error:
        raise ConfigError(f"{folder}: {error}") from error
