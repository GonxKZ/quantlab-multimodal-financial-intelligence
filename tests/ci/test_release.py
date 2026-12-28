"""A tag publishes only what the package and the changelog also call by that name."""

import pytest

from ci.release import notes

CHANGELOG = """# Changelog

## Unreleased

- Something new.

## 0.2.0 - 2027-01-10

### Added

- A model.

## 0.1.0 - 2026-12-30

- The start.
"""


def test_a_tag_brings_the_section_of_its_version() -> None:
    assert notes(CHANGELOG, "0.2.0", "v0.2.0") == "### Added\n\n- A model.\n"


def test_the_last_section_ends_with_the_file() -> None:
    assert notes(CHANGELOG, "0.1.0", "v0.1.0") == "- The start.\n"


def test_a_rehearsal_reads_what_is_not_released_yet() -> None:
    assert notes(CHANGELOG, "0.2.0", None) == "- Something new.\n"


@pytest.mark.parametrize(
    ("version", "tag", "message"),
    [
        ("0.2.0", "v0.3.0", "the package is 0.2.0"),
        ("0.2.0", "0.2.0", "the package is 0.2.0"),
        ("0.3.0", "v0.3.0", "no section for 0.3.0"),
    ],
)
def test_a_tag_that_does_not_agree_is_refused(version: str, tag: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        notes(CHANGELOG, version, tag)
