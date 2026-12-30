"""What the encoder will read of each kind of text, on shapes copied from real ones with invented words."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from quantlab.text.cleaning import LONGEST, form, headline, items, release

FORM = """UNITED STATES

SECURITIES AND EXCHANGE COMMISSION

FORM 8-K

| Delaware | 1-01520 | 34-0244000 |
| --- | --- | --- |
| (State of Incorporation) | (Commission File Number) | (I.R.S. Number) |

(310) 252-8100

| [ ] | Pre-commencement communications pursuant to Rule 13e-4(c) under the Exchange Act (17 CFR 240.13e-4(c)) |
| --- | --- |

---

## Item 2.02. Results of Operations and Financial Condition.

On November 1, 2016, Umbrella told its results.

Item 5.02    Departure of Directors or Certain Officers

The finance chief left. See “Item 2.02” above.

Item 9.01. Financial Statements and Exhibits.

| Exhibit No. | Description |
| --- | --- |
| 99.1 | Press release |

SIGNATURE

Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant has duly caused this report.

/s/ Somebody
"""


def test_a_form_is_divided_in_its_items() -> None:
    assert items(FORM) == [
        (
            "2.02",
            "Results of Operations and Financial Condition.\nOn November 1, 2016, Umbrella told its results.",
        ),
        ("5.02", "Departure of Directors or Certain Officers\nThe finance chief left. See “Item 2.02” above."),
        ("9.01", "Financial Statements and Exhibits.\nExhibit No. Description\n99.1 Press release"),
    ]


def test_a_form_tells_its_items_without_the_cover_the_list_of_exhibits_or_the_signature() -> None:
    said = form(FORM)
    assert said.startswith("Results of Operations and Financial Condition.")
    assert said.endswith("See “Item 2.02” above.")
    for absent in ("SECURITIES AND EXCHANGE", "252-8100", "Press release\n", "Somebody", "duly caused"):
        assert absent not in said


def test_a_form_without_items_starts_after_its_cover() -> None:
    said = form(FORM.replace("Item ", "Part "))
    assert said.startswith("## Part 2.02") or said.startswith("Part 2.02")
    assert "SECURITIES AND EXCHANGE" not in said
    assert "Somebody" in form("Only this.\n/s/ Somebody")  # and one without cover is read whole


NEWS = (
    "RACCOON CITY, November 1, 2016 -- Umbrella (NYSE: UMB) today reported results. Anybody who wants to listen to the "
    "webcast can call 650-555-0123, with the number of the conference and a name, five minutes before the hour."
)
RELEASE = f"""| Exhibit 99.1 |
| --- |

FOR IMMEDIATE RELEASE

Contacts:

Investors:

Alice Example
650-555-0123
alice@umbrella.example

**UMBRELLA REPORTS THIRD QUARTER RESULTS**

| • | Revenue of $155.7 million, up 18.7% from $131.2 million |
| --- | --- |


{NEWS}
"""


def test_a_press_release_starts_near_its_headline() -> None:
    assert release(RELEASE).split("\n") == [
        "Alice Example",
        "UMBRELLA REPORTS THIRD QUARTER RESULTS",
        "Revenue of $155.7 million, up 18.7% from $131.2 million",
        NEWS,  # a telephone in a long line is part of what it tells
    ]


@pytest.mark.parametrize(
    "line",
    [
        "Investors:",
        "Media Relations, Investor Relations",
        "For Further Information",
        "Company contacts",
        "At the Company:",
    ],
)
def test_who_to_call_is_not_news(line: str) -> None:
    assert release(f"{line}\nUmbrella buys Tricell") == "Umbrella buys Tricell"


@pytest.mark.parametrize("label", ["Exhibit 99.1", "EX-99.1", "PRESS RELEASE", "News Release:", "Page 2 of 7", "12"])
def test_a_label_is_not_news(label: str) -> None:
    assert release(f"{label}\nUmbrella buys Tricell") == "Umbrella buys Tricell"


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ("Umbrella&#39;s Q3 EPS $1.05 &amp; Sales Beat", "Umbrella's Q3 EPS $1.05 & Sales Beat"),
        ("  Shares \u200bof\xa0Umbrella\n rise ", "Shares of Umbrella rise"),
        ("\x1b[2J\x07Umbrella", "[2J Umbrella"),
        ("\ufb01nancial results \uf0b7 of \uff35mbrella", "financial results of Umbrella"),
    ],
)
def test_a_headline_is_one_clean_line(written: str, read: str) -> None:
    assert headline(written) == read


def test_a_long_text_ends_with_a_whole_word() -> None:
    said = release("wordy " * LONGEST)
    assert LONGEST - 6 <= len(said) <= LONGEST
    assert said.endswith("wordy")
    assert len(release("x" * 3 * LONGEST)) <= LONGEST + 1


@given(st.text(alphabet=st.characters(codec="utf-8"), max_size=300))
def test_any_text_ends_clean(text: str) -> None:
    for clean in (release, form, headline):
        said = clean(text)
        assert all(letter == "\n" or letter.isprintable() for letter in said)
        assert "\n\n" not in said
        assert said == said.strip()
    assert "\n" not in headline(text)
