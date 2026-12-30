"""Versions of a model on disk. They are numbered, they appear whole or not at all, and nobody changes them.

volatility/000003/SHA256SUMS    digest of every other file of the version: `sha256sum -c` reads it too
volatility/000003/card.json     what it is made of
volatility/000003/parts/        the runs that it comes from, with their weights
volatility/log.jsonl            who moved an alias or closed an alarm, when and why
volatility/reviews/             the graphs of each alarm
"""

import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import ValidationError

from quantlab import files
from quantlab.config import NAME, digest
from quantlab.contracts.models import Strict
from quantlab.errors import UnknownNameError, UserError
from quantlab.registry.cards import Card

CHAMPION: Final = "champion"
SUMS: Final = "SHA256SUMS"
NUMBER: Final = re.compile(r"[0-9]{6}")
ALIAS: Final = re.compile(r"[a-z][a-z0-9_-]*")
type Event = Literal["moved", "alarm", "decided"]


class AlteredVersionError(UserError, ValueError):
    """Something in the registry is not what was written there."""


class Entry(Strict):
    """One line of the history of a name. An alias is the last line that moved it, so none moves without leaving one."""

    at: datetime
    by: str
    event: Event
    version: int
    alias: str | None = None
    session: date | None = None  # close of the alarm: who decides about it starts to look again there
    reason: str
    chain: str = ""  # digest of this line and of the one before: an edited history is noticed


class Registry:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def names(self) -> tuple[str, ...]:
        there = self.folder.iterdir() if self.folder.is_dir() else ()
        return tuple(sorted(place.name for place in there if NAME.fullmatch(place.name) and self.versions(place.name)))

    def versions(self, name: str) -> tuple[int, ...]:
        folder = self._folder(name)
        there = folder.iterdir() if folder.is_dir() else ()
        return tuple(sorted(int(place.name) for place in there if NUMBER.fullmatch(place.name)))

    def add(self, name: str, fill: Callable[[Path, int], None]) -> int:
        """Number the version that `fill` writes. It has no number until it is whole, and one process adds at a time."""
        folder = self._folder(name)
        with files.alone(folder / ".lock"):
            written = folder / ".new"
            shutil.rmtree(written, ignore_errors=True)  # of a process that died here
            written.mkdir()
            # the history also counts: a number that somebody deleted may still be in it
            number = max((*self.versions(name), *(entry.version for entry in self.log(name))), default=0) + 1
            try:
                fill(written, number)
                (written / SUMS).write_text(_sums(written), encoding="utf-8")
                files.appear(written, folder / f"{number:06d}")
            except BaseException:
                shutil.rmtree(written, ignore_errors=True)
                raise
        return number

    def place(self, name: str, version: int) -> Path:
        """Folder of a version, with every file checked against its digest."""
        folder = self._folder(name) / f"{version:06d}"
        if version not in self.versions(name):
            raise UnknownNameError(f"there is no version {version} of {name}")
        for path in (folder.parent, folder, *folder.rglob("*")):
            _not_a_link(path)
        try:
            written = set((folder / SUMS).read_bytes().split(b"\n"))
        except FileNotFoundError:
            written = {SUMS.encode()}
        if changed := written ^ set(_sums(folder).encode().split(b"\n")):
            names = sorted({line.split()[-1].decode(errors="replace") for line in changed if line.strip()} or {SUMS})
            raise AlteredVersionError(f"{name} {version} is not what was registered: look at {', '.join(names)}")
        return folder

    def open(self, name: str, version: int) -> tuple[Path, Card]:
        """Folder and card of a version, once every byte of it has been checked."""
        return self.place(name, version), self.card(name, version)

    def card(self, name: str, version: int) -> Card:
        """What a version says of itself, to show it. Nobody has looked at its other files."""
        if version not in self.versions(name):
            raise UnknownNameError(f"there is no version {version} of {name}")
        file = _not_a_link(_not_a_link(self._folder(name) / f"{version:06d}") / "card.json")
        try:
            card = Card.model_validate_json(file.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            raise AlteredVersionError(f"the card of {name} {version} cannot be read by this program") from error
        if (card.name, card.version) != (name, version):
            raise AlteredVersionError(f"the card of {name} {version} says that it is {card.name} {card.version}")
        return card

    def stamp(self, name: str, version: int) -> tuple[tuple[str, int, int, int], ...]:
        """Size and dates of every file. While it is the same, nobody has written in the version."""
        folder = self._folder(name) / f"{version:06d}"
        there = sorted(folder.rglob("*"))
        states = ((path, path.lstat()) for path in there)
        return tuple((path.name, state.st_size, state.st_mtime_ns, state.st_ctime_ns) for path, state in states)

    def find(self, reference: str) -> tuple[str, int]:
        """`volatility@champion`, `volatility@3` or, for its champion, `volatility`."""
        name, _, which = reference.partition("@")
        if "@" not in reference:
            which = CHAMPION
        if re.fullmatch(r"[0-9]{1,6}", which):
            version = int(which)
        elif not ALIAS.fullmatch(which):
            raise UnknownNameError("a model is asked for by its name and, after an @, an alias or a number")
        elif (found := self.aliases(name).get(which)) is None:
            raise UnknownNameError(f"nobody has said which version of {name} is the {which}")
        else:
            version = found
        if version not in self.versions(name):
            raise UnknownNameError(f"there is no version {version} of {name}")
        return name, version

    def aliases(self, name: str) -> dict[str, int]:
        return {entry.alias: entry.version for entry in self.log(name) if entry.event == "moved" and entry.alias}

    def review(self, name: str, version: int) -> Entry | None:
        """The alarm that nobody has closed yet, if there is one."""
        last = [entry for entry in self.log(name) if entry.version == version and entry.event != "moved"][-1:]
        return last[0] if last and last[0].event == "alarm" else None

    def reviewed(self, name: str, version: int) -> date | None:
        """Close of the last alarm that somebody decided about."""
        return max(
            (e.session for e in self.log(name) if e.version == version and e.event == "decided" and e.session),
            default=None,
        )

    def graphs(self, name: str, version: int, session: date) -> Path:
        """Folder for the report of an alarm."""
        return self._folder(name) / "reviews" / f"{session}-{version:06d}"

    def log(self, name: str) -> tuple[Entry, ...]:
        """Its history, oldest first."""
        file = _not_a_link(_not_a_link(self._folder(name)) / "log.jsonl")
        if not file.exists():
            return ()
        entries: list[Entry] = []
        before = ""
        *lines, rest = file.read_bytes().split(b"\n")
        if rest:
            raise AlteredVersionError(f"the last line of the history of {name} is cut")
        for number, line in enumerate(lines, start=1):
            try:
                entry = Entry.model_validate_json(line)
            except ValidationError as error:
                raise AlteredVersionError(f"line {number} of the history of {name} cannot be read") from error
            if entry.model_dump_json().encode() != line or entry.chain != _chain(entry, before):
                raise AlteredVersionError(f"somebody edited the history of {name}: look at line {number}")
            entries.append(entry)
            before = entry.chain
        return tuple(entries)

    def write(
        self,
        name: str,
        event: Event,
        version: int,
        reason: str,
        by: str,
        *,
        alias: str | None = None,
        session: date | None = None,
    ) -> Entry:
        """Add a line to the history. The file is replaced whole: a power cut leaves the old one or the new one.

        Who may be the champion is not decided here but in `quantlab.registry.promotion`.
        """
        if not reason.strip():
            raise UserError("say why: the reason stays in the history")
        if alias is not None and not ALIAS.fullmatch(alias):
            raise UserError("an alias is made of small letters, numbers and dashes, and starts with a letter")
        self.place(name, version)
        folder = self._folder(name)
        with files.alone(folder / ".lock"):
            before = self.log(name)
            entry = Entry(
                at=datetime.now(UTC),
                by=by,
                event=event,
                version=version,
                alias=alias,
                session=session,
                reason=reason.strip(),
            )
            entry = entry.model_copy(update={"chain": _chain(entry, before[-1].chain if before else "")})
            written = folder / "log.jsonl.new"
            with written.open("w", encoding="utf-8") as file:
                file.writelines(f"{each.model_dump_json()}\n" for each in (*before, entry))
                file.flush()
                os.fsync(file.fileno())
            written.replace(folder / "log.jsonl")
        return entry

    def _folder(self, name: str) -> Path:
        if not NAME.fullmatch(name):
            raise UnknownNameError("the name of a model is made of small letters, numbers, dashes and dots")
        return self.folder / name


def _chain(entry: Entry, before: str) -> str:
    return digest(entry.model_copy(update={"chain": ""}), before)


def _sums(folder: Path) -> str:
    """The digests of a folder, in the format of `sha256sum`."""
    there = sorted(path for path in folder.rglob("*") if not path.is_dir() and path != folder / SUMS)
    return "".join(f"{files.sha256(path)}  {path.relative_to(folder).as_posix()}\n" for path in there)


def _not_a_link(path: Path) -> Path:
    """A link could lead anywhere, so there is none inside a registry. The registry itself may be one."""
    if path.is_symlink():
        raise AlteredVersionError(f"{path.name} is a link, and nobody follows it")
    return path
