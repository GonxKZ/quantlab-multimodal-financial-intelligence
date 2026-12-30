"""From what a company or an agency sends to the words that say something, by the same rules for every text of a kind.

A form 8-K starts with a page that is the same for everybody, and a press release with who to call. The encoder only
reads the first words, so without this it would read addresses.
"""

import html
import re
import unicodedata
from collections.abc import Iterable
from typing import Final

LONGEST: Final = 4000  # characters: more than twice what the encoder reads
LONG_LINE: Final = 120  # a telephone in a longer one is part of the news

NOT_ASCII: Final = re.compile(r"[^\x20-\x7e\n]")
DRAWING: Final = re.compile(r"[\s|:_=*.\-\u2010-\u2015]*")  # the lines of a table, a rule across the page
MARK: Final = re.compile(r"^(?:#{1,6}|[\u2022\u25cf\u25aa\u25e6\u00b7\u2043\u2219*>-])\s+")  # of a title or of a list
LABEL: Final = re.compile(
    r"\(?(?:exhibit|ex[-.])\s*\d[\w.()-]*\)?|(?:for )?immediate (?:release|distribution)\W*|for release\b.{0,60}"
    r"|(?:(?:news|press|earnings)\s*release|news|table of contents)\W*|page \d+(?: of \d+)?|\d{1,3}",
    re.IGNORECASE,
)
ADDRESS: Final = re.compile(
    r"[\w.+-]+@[\w-]+\.\w|(?:https?://|www\.)\S+$|(?:\(\d{3}\)|\b\d{3}[-.\s])\s?\d{3}[-.\s]\d{4}\b", re.IGNORECASE
)
WHO_TO_CALL: Final = re.compile(
    r"(?:(?:for|further|more|additional|information|inquiries|please|contacts?|media|press|news|investors?|analysts?"
    r"|financial|company|corporate|public|relations|communications|refer|call|to|and|or|at|the|us)\b\W*)+",
    re.IGNORECASE,
)
ITEM: Final = re.compile(r"item\s*(\d{1,2}\.\d{2})\b[\s.:\u2010-\u2015-]*", re.IGNORECASE)
SIGNATURE: Final = re.compile(
    r"signatures?\W*$|pursuant to the requirements of the securities exchange act of 1934", re.IGNORECASE
)
COVER: Final = re.compile(r"240\.13e-?4\s*\(\s*c\s*\)|emerging growth company", re.IGNORECASE)
EXHIBITS: Final = "9.01"  # the item that lists what is attached


def lines(text: str) -> list[str]:
    """What can be read, line by line: one form of each letter, and the cells of a table one after another."""
    out: list[str] = []
    for line in NOT_ASCII.sub(_drawn, unicodedata.normalize("NFKC", text)).split("\n"):
        if DRAWING.fullmatch(line):
            continue
        words = " ".join(line.replace("|", " ").replace("**", "").split())
        while (rest := MARK.sub("", words)) != words:
            words = rest
        if words and not DRAWING.fullmatch(words):
            out.append(words)
    return out


def _drawn(found: re.Match[str]) -> str:
    """The letter, a space if nobody can see it, or nothing if it only joined two others."""
    letter = found[0]
    if letter.isprintable():
        return letter
    return "" if unicodedata.category(letter) == "Cf" else " "


def release(text: str) -> str:
    """A press release from about its headline on: without labels, and without how to reach whoever signs it."""
    return shortened(line for line in lines(text) if not _says_nothing(line))


def _says_nothing(line: str) -> bool:
    if LABEL.fullmatch(line) or WHO_TO_CALL.fullmatch(line):
        return True
    return len(line) <= LONG_LINE and ADDRESS.search(line) is not None


def items(text: str) -> list[tuple[str, str]]:
    """The parts of a form 8-K: number of each item and what it says. Neither the cover nor the signatures are parts."""
    parts: list[tuple[str, list[str]]] = []
    for line in lines(text):
        if SIGNATURE.match(line):
            if parts:
                break
            continue
        found = ITEM.match(line)
        if found:
            parts.append((found[1], []))
        words = line[found.end() :] if found else line
        if parts and words and not LABEL.fullmatch(words):
            parts[-1][1].append(words)
    return [(number, "\n".join(said)) for number, said in parts if said]


def form(text: str) -> str:
    """What a form 8-K tells: its items, but for the list of what is attached. Without items, what follows the cover."""
    if said := [words for number, words in items(text) if number != EXHIBITS]:
        return shortened(said)
    rest = lines(text)
    after = max((n + 1 for n, line in enumerate(rest) if COVER.search(line)), default=0)
    return shortened(line for line in rest[after:] if not (SIGNATURE.match(line) or LABEL.fullmatch(line)))


def headline(text: str) -> str:
    """The words of a headline in one line, without what a web page needs to draw them."""
    return " ".join(lines(html.unescape(text)))


def shortened(parts: Iterable[str], longest: int = LONGEST) -> str:
    """The first characters of the text, up to the end of a word."""
    whole = "\n".join(parts)
    return whole if len(whole) <= longest else whole[: longest + 1].rsplit(None, 1)[0][:longest]
