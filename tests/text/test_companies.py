"""The list of companies decides what is kept of 24 GB: a list that cannot be read stops everything."""

from pathlib import Path

import polars as pl
import pytest

from quantlab.errors import ConfigError
from quantlab.text.companies import listed

REAL = Path(__file__).parents[2] / "configs"


def test_the_real_list_has_both_companies_of_a_symbol_that_changed_hands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(REAL))
    assert {1288776, 1652044} < listed()  # Google and Alphabet, both GOOG
    rows = pl.read_csv(REAL / "text/companies.csv")
    assert rows.equals(rows.unique().sort("symbol", "cik"))
    assert len(listed()) == rows["cik"].n_unique() > 900


@pytest.mark.parametrize("content", [None, "symbol,cik\nA,not a number\n", ""])
def test_a_list_that_cannot_be_read_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str | None
) -> None:
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(tmp_path))
    if content is not None:
        (tmp_path / "text").mkdir()
        (tmp_path / "text/companies.csv").write_text(content)
    with pytest.raises(ConfigError, match=r"companies.csv: it is not a list"):
        listed()
