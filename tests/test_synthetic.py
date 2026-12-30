"""Each trap of the invented market is there, and the tables give what is needed not to fall into it.

The split, the dividend and the company that stops trading are in `test_contracts.py`.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from quantlab.assemble import assemble
from quantlab.contracts.panel import Panel
from quantlab.contracts.tables import MemoryTables, Table, TimeBasis
from quantlab.placing import place
from quantlab.sessions import instant

NEW_YORK = ZoneInfo("America/New_York")
LATER = instant(np.datetime64("2030-01-01"))


@pytest.fixture(scope="module")
def panel(years: MemoryTables) -> Panel:
    return assemble(years, date(2010, 1, 4), date(2016, 12, 30), "SPX", ["macro.release"])


def everything(tables: MemoryTables, table: Table) -> pl.DataFrame:
    return tables.scan(table, LATER).collect()


def test_a_report_accepted_in_the_evening_is_read_the_next_day(years: MemoryTables, panel: Panel) -> None:
    reports = everything(years, Table.FILING_INDEX)
    placed = place(reports, panel, years, "cik")
    assert len(placed) == len(reports) > 200
    for row, accepted, known in placed.select("row", "published_at", "available_at").iter_rows():
        evening, morning = accepted.astimezone(NEW_YORK), known.astimezone(NEW_YORK)
        assert (evening.time(), morning.time()) == (time(17, 45), time(9, 30))
        assert panel.sessions[row - 1 : row + 1].tolist() == [evening.date(), morning.date()]
    assert set(reports["time_basis"]) == {TimeBasis.EDGAR_NEXT_BUSINESS_DAY.value}
    assert reports["is_estimated"].all()
    one = reports.row(0, named=True)
    that_day = instant(np.datetime64(datetime.combine(one["published_at"].date(), time(23, 59))))
    seen = years.scan(Table.FUNDAMENTAL_FACT, that_day).collect()
    assert one["accession"] not in seen["accession"]


def test_the_accounts_add_up_and_a_year_is_not_a_quarter(years: MemoryTables) -> None:
    facts = everything(years, Table.FUNDAMENTAL_FACT)
    balance = facts.filter(pl.col("quarters") == 0).pivot(
        "tag", index=["accession", "cik", "period_end"], values="value"
    )
    np.testing.assert_allclose(balance["Assets"], balance["Liabilities"] + balance["StockholdersEquity"])
    forms = facts.join(everything(years, Table.FILING_INDEX).select("accession", "form"), on="accession")
    flows = forms.filter(pl.col("quarters") > 0)
    assert set(flows["tag"]) == {"Revenues", "NetIncomeLoss"}
    assert set(flows.select("form", "quarters").iter_rows()) == {("10-Q", 1), ("10-K", 4)}


def test_last_year_s_debt_of_one_company_is_corrected(years: MemoryTables) -> None:
    facts = everything(years, Table.FUNDAMENTAL_FACT).filter(pl.col("tag") == "Liabilities")
    told = facts.sort("available_at").group_by("cik", "period_end", maintain_order=True).agg("value", "available_at")
    corrected = told.filter(pl.col("value").list.n_unique() > 1)
    assert set(corrected["cik"]) == {1001}
    first, *rest = corrected.row(0, named=True)["value"]
    np.testing.assert_allclose(rest, 1.1 * first)
    one = corrected.row(0, named=True)
    before = years.scan(Table.FUNDAMENTAL_FACT, one["available_at"][1].replace(hour=0)).collect()
    mine = (pl.col("cik") == 1001) & (pl.col("tag") == "Liabilities") & (pl.col("period_end") == one["period_end"])
    assert before.filter(mine)["value"].to_list() == [first]


def test_who_stops_trading_stops_reporting(years: MemoryTables, panel: Panel) -> None:
    reports = everything(years, Table.FILING_INDEX)
    last = panel.sessions[np.isfinite(panel.variance[:, panel.assets.index("S002")])][-1]
    after = pl.col("published_at") > instant(last + np.timedelta64(1, "D"))
    assert reports.filter(pl.col("cik") == 1002, after).is_empty()
    assert reports.filter(pl.col("cik") == 1003, ~after).is_empty()
    assert set(reports.filter(pl.col("symbol") == "CCC")["cik"]) == {1002, 1003}


def test_a_symbol_names_whoever_had_it_that_day(years: MemoryTables, panel: Panel) -> None:
    headlines = everything(years, Table.DOCUMENT).filter(pl.col("symbol") == "CCC")
    placed = place(headlines, panel, years, "symbol")
    assert len(placed) == len(headlines)
    before, after = (placed.filter(pl.col("asset_id") == name)["row"].to_list() for name in ("S002", "S003"))
    last = int(np.flatnonzero(np.isfinite(panel.variance[:, panel.assets.index("S002")]))[-1])
    assert max(before) <= last < min(after)


def test_a_company_that_enters_late_already_had_prices(panel: Panel) -> None:
    column = panel.assets.index("S009")
    assert np.isfinite(panel.variance[1:, column]).all()
    enters = int(np.flatnonzero(panel.members[:, column])[0])
    assert enters > 250
    assert not panel.members[:enters, column].any()


def test_a_corrected_figure_is_not_known_before_its_correction(years: MemoryTables, panel: Panel) -> None:
    figures = everything(years, Table.MACRO_OBSERVATION).sort("event_at", "available_at")
    first, second = figures.filter(pl.col("event_at") == figures["event_at"][20]).iter_rows(named=True)
    assert first["value"] != second["value"]
    between = years.scan(Table.MACRO_OBSERVATION, second["available_at"].replace(hour=0)).collect()
    assert between.filter(pl.col("event_at") == first["event_at"])["value"].to_list() == [first["value"]]
    # the feature gives at each close the newest month as it was first told
    closes = pl.Series(panel.closes).dt.replace_time_zone("UTC")
    inside = ((closes >= first["available_at"]) & (closes < second["available_at"])).to_numpy()
    seen = panel.features["macro.release.rtdsm/payrolls/value"][inside, 0]
    assert len(seen) > 15
    np.testing.assert_allclose(seen, first["value"], rtol=1e-6)


@pytest.mark.parametrize(("month", "changes"), [(10, False), (20, True)], ids=["an older month", "the newest month"])
def test_a_correction_that_comes_alone_only_counts_for_the_newest_month(
    years: MemoryTables, panel: Panel, month: int, *, changes: bool
) -> None:
    figures = everything(years, Table.MACRO_OBSERVATION)
    months = figures["event_at"].unique().sort()
    first_told = figures.filter(pl.col("event_at") == months[20])["available_at"].min()
    assert isinstance(first_told, datetime)
    moment = pl.lit(first_told + timedelta(days=9))
    alone = figures.filter(pl.col("event_at") == months[month]).head(1)
    alone = alone.with_columns(value=pl.lit(999.0), available_at=moment, published_at=moment)
    frames = {table: everything(years, table) for table in years.versions}
    tables = MemoryTables(frames | {Table.MACRO_OBSERVATION: figures.vstack(alone)}, "corrected")
    other = assemble(tables, date(2010, 1, 4), date(2016, 12, 30), "SPX", ["macro.release"]).features
    same = [np.array_equal(values, other[name], equal_nan=True) for name, values in panel.features.items()]
    assert same == [not changes] * 2
