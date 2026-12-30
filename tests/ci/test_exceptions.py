"""An accepted advisory says why and until when, and nobody can forget about it."""

from datetime import date
from pathlib import Path

import pytest

from ci.exceptions import FILE, Accepted, main, read, trivy_ignore

ROOT = Path(__file__).parents[2]
GOOD = """
[[advisory]]
id = "CVE-2026-1"
aliases = ["GHSA-aaaa"]
package = "thing"
reason = "It needs a file that only we write."
expires = 2027-03-01
"""


def written(folder: Path, text: str) -> Path:
    file = folder / "exceptions.toml"
    file.write_text(text)
    return file


def test_an_exception_is_read_with_its_reason_and_its_date(tmp_path: Path) -> None:
    assert read(written(tmp_path, GOOD), date(2026, 12, 28)) == (
        Accepted("CVE-2026-1", ("GHSA-aaaa",), "thing", "It needs a file that only we write.", date(2027, 3, 1)),
    )


@pytest.mark.parametrize(
    ("change", "today", "message"),
    [
        (("", ""), date(2027, 3, 2), "CVE-2026-1 expired on 2027-03-01"),
        (("2027-03-01", "2099-01-01"), date(2026, 12, 28), "CVE-2026-1 lasts more than 180 days"),
        (("It needs a file that only we write.", " "), date(2026, 12, 28), "CVE-2026-1 gives no reason"),
        (('package = "thing"', 'pakage = "thing"'), date(2026, 12, 28), "pakage"),
    ],
)
def test_a_bad_exception_is_refused(tmp_path: Path, change: tuple[str, str], today: date, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read(written(tmp_path, GOOD.replace(*change)), today)


def test_the_command_fails_on_the_day_after_the_first_exception_of_the_repository_expires() -> None:
    first = min(accepted.expires for accepted in read(ROOT / FILE, date(2026, 12, 28)))
    assert main(["--file", str(ROOT / FILE), "--today", "2026-12-28"]) == 0
    assert main(["--file", str(ROOT / FILE), "--today", date.fromordinal(first.toordinal() + 1).isoformat()]) == 1


def test_trivy_ignores_the_same_advisories_until_the_same_day(tmp_path: Path) -> None:
    text = trivy_ignore(read(written(tmp_path, GOOD), date(2026, 12, 28)))
    assert text.count("- id:") == 2
    assert "CVE-2026-1" in text
    assert "GHSA-aaaa" in text
    assert "expired_at: 2027-03-01" in text
