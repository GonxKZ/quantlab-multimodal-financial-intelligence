"""Who each price belongs to, with the cases that a list of the symbols of today gets wrong."""

from collections.abc import Callable
from datetime import date

import polars as pl

from quantlab.contracts.tables import Table, check
from quantlab.universe.identity import Identity, identify
from quantlab.universe.lists import Change, Company, Lists, ShareClass

type Rows = Callable[..., pl.DataFrame]

PAPER = "0000000001-20-000001"


def names(identity: Identity, asset: str) -> list[tuple[str, int | None, date, date | None]]:
    check(Table.ASSET_SYMBOL, identity.names)
    rows = identity.names.filter(pl.col("asset_id") == asset).sort("valid_from")
    return rows.select("symbol", "cik", "valid_from", "valid_to").rows()


def quarterly(cik: int, symbol: str, first: int, last: int) -> list[tuple[str, int, str]]:
    """The reports of whole years."""
    return [
        (f"{year}-{month}", cik, symbol) for year in range(first, last + 1) for month in ("02-20", "05-05", "08-05")
    ]


def test_meta_was_a_fund_until_facebook_took_the_symbol(trades: Rows, filings: Rows) -> None:
    traded = trades(
        {
            "FB": [(date(2012, 5, 18), date(2022, 6, 8), 190)],
            "META": [(date(2021, 6, 30), date(2022, 1, 31), 15), (date(2022, 6, 9), date(2023, 6, 30), 195)],
        }
    )
    reports = filings(
        [*quarterly(1326801, "FB", 2013, 2021), ("2022-04-28", 1326801, "FB"), ("2022-07-28", 1326801, "META")]
    )
    found = identify(traded, reports, Lists())
    assert set(found.assets) == {"FB@2012-05-18", "META@2021-06-30"}
    assert names(found, "FB@2012-05-18") == [
        ("FB", 1326801, date(2012, 5, 18), date(2022, 6, 8)),
        ("META", 1326801, date(2022, 6, 9), None),
    ]
    assert names(found, "META@2021-06-30") == [("META", None, date(2021, 6, 30), date(2022, 1, 31))]


def test_the_evidence_is_the_first_report_that_names_the_symbol(trades: Rows, filings: Rows) -> None:
    reports = filings([("2013-02-01", 1326801, "FB"), ("2013-05-02", 1326801, "FB")])
    found = identify(trades({"FB": [(date(2012, 5, 18), date(2013, 12, 31), 25)]}), reports, Lists())
    assert found.names["evidence"].to_list() == reports["accession"].to_list()[:1]


def test_a_symbol_that_comes_back_with_another_company_is_another_asset(trades: Rows, filings: Rows) -> None:
    traded = trades({"SNDK": [(date(2010, 1, 4), date(2016, 5, 11), 76), (date(2025, 2, 24), date(2025, 12, 31), 50)]})
    reports = filings([*quarterly(1000180, "SNDK", 2010, 2016), ("2025-03-07", 2023554, "SNDK")])
    found = identify(traded, reports, Lists())
    assert names(found, "SNDK@2010-01-04") == [("SNDK", 1000180, date(2010, 1, 4), date(2016, 5, 11))]
    assert names(found, "SNDK@2025-02-24") == [("SNDK", 2023554, date(2025, 2, 24), None)]


def test_a_hole_in_the_file_does_not_make_another_company(trades: Rows, filings: Rows) -> None:
    traded = trades({"MMM": [(date(2015, 1, 2), date(2017, 12, 5), 238), (date(2018, 3, 1), date(2018, 12, 31), 231)]})
    found = identify(traded, filings(quarterly(66740, "MMM", 2015, 2018)), Lists())
    assert names(found, "MMM@2015-01-02") == [("MMM", 66740, date(2015, 1, 2), None)]
    assert len(found.assets["MMM@2015-01-02"]) == 2


def test_two_silent_stretches_are_not_joined_when_nobody_says_whose_they_are(trades: Rows, filings: Rows) -> None:
    traded = trades({"DTV": [(date(2015, 1, 2), date(2015, 7, 24), 93), (date(2016, 10, 12), date(2017, 4, 25), 52)]})
    assert set(identify(traded, filings([]), Lists()).assets) == {"DTV@2015-01-02", "DTV@2016-10-12"}


def test_a_symbol_that_changes_hands_from_one_day_to_the_next_needs_somebody_to_write_it(
    trades: Rows, filings: Rows
) -> None:
    traded = trades(
        {
            "IR": [(date(2018, 3, 28), date(2020, 2, 28), 129), (date(2020, 3, 2), date(2020, 12, 31), 32)],
            "TT": [(date(2020, 3, 2), date(2020, 12, 31), 130)],
            "GDI": [(date(2018, 3, 28), date(2020, 2, 28), 33)],
        }
    )
    reports = filings(
        [
            *quarterly(1466258, "IR", 2018, 2019),
            *quarterly(1699150, "GDI", 2018, 2019),
            ("2020-02-18", 1466258, "IR"),
            ("2020-02-19", 1699150, "GDI"),
            ("2020-05-05", 1699150, "IR"),
            ("2020-05-06", 1466258, "TT"),
        ]
    )
    written = Lists(changes=(Change(symbol="IR", day=date(2020, 3, 2), proof=PAPER, why="it bought its name"),))
    found = identify(traded, reports, written)
    assert names(found, "IR@2018-03-28") == [
        ("IR", 1466258, date(2018, 3, 28), date(2020, 3, 1)),
        ("TT", 1466258, date(2020, 3, 2), None),
    ]
    assert names(found, "GDI@2018-03-28") == [
        ("GDI", 1699150, date(2018, 3, 28), date(2020, 3, 1)),
        ("IR", 1699150, date(2020, 3, 2), None),
    ]


def test_a_holding_that_takes_the_place_of_its_company_changes_the_number_and_not_the_asset(
    trades: Rows, filings: Rows
) -> None:
    reports = filings(
        [
            *quarterly(1288776, "GOOG", 2014, 2015),
            ("2015-10-29", 1288776, "GOOG"),
            ("2015-10-29", 1652044, "GOOG"),
            *quarterly(1652044, "GOOG", 2016, 2017),
        ]
    )
    found = identify(trades({"GOOG": [(date(2014, 3, 27), date(2017, 12, 29), 560)]}), reports, Lists())
    assert names(found, "GOOG@2014-03-27") == [
        ("GOOG", 1288776, date(2014, 3, 27), date(2015, 10, 28)),
        ("GOOG", 1652044, date(2015, 10, 29), None),
    ]


def test_a_subsidiary_that_uses_the_symbol_of_its_parent_does_not_own_it(trades: Rows, filings: Rows) -> None:
    reports = filings(sorted([*quarterly(886982, "GS", 2012, 2016), *quarterly(1559289, "GS", 2013, 2014)]))
    found = identify(trades({"GS": [(date(2012, 1, 3), date(2016, 12, 30), 160)]}), reports, Lists())
    assert found.names["cik"].to_list() == [886982]


def test_a_class_of_shares_has_the_company_of_the_symbol_that_the_reports_name(trades: Rows, filings: Rows) -> None:
    traded = trades({"GOOGL": [(date(2012, 1, 3), date(2017, 12, 29), 570)]})
    reports = filings([*quarterly(1288776, "GOOG", 2012, 2015), *quarterly(1652044, "GOOG", 2016, 2017)])
    alone = identify(traded, reports, Lists())
    assert alone.names["cik"].to_list() == [None]
    assert alone.names["evidence"].item() == "no report names GOOGL from 2012-01-03 to 2017-12-29"
    written = Lists(classes=(ShareClass(symbol="GOOGL", named="GOOG", proof=PAPER),))
    assert identify(traded, reports, written).names["cik"].to_list() == [1288776, 1652044]


def test_what_somebody_wrote_rules_over_the_reports_of_those_days(trades: Rows, filings: Rows) -> None:
    """Quandl gave to Actavis, for all its past, the symbol that it took from Allergan in 2015."""
    reports = filings([*quarterly(850693, "AGN", 2012, 2014), *quarterly(1578845, "AGN", 2016, 2017)])
    traded = trades({"AGN": [(date(2012, 1, 3), date(2017, 12, 29), 165)]})
    assert identify(traded, reports, Lists()).names["cik"].to_list() == [850693, 1578845]
    line = Company(
        symbol="AGN",
        since=date(2012, 1, 3),
        until=date(2015, 6, 14),
        cik=1578845,
        proof=PAPER,
        why="Actavis until then",
    )
    found = identify(traded, reports, Lists(companies=(line,)))
    assert names(found, "AGN@2012-01-03") == [("AGN", 1578845, date(2012, 1, 3), None)]
    assert found.names["evidence"].item() == PAPER


def test_one_series_under_its_old_and_its_new_symbol_is_a_single_asset(trades: Rows, filings: Rows) -> None:
    old = trades({"TYC": [(date(2012, 1, 3), date(2016, 9, 2), 45)]})
    new = trades({"JCI": [(date(2012, 1, 3), date(2016, 9, 2), 45), (date(2016, 9, 6), date(2017, 12, 29), 48)]})
    reports = filings(
        [
            *quarterly(833444, "TYC", 2012, 2015),
            *quarterly(53669, "JCI", 2012, 2015),
            ("2016-11-23", 53669, "JCI"),
            ("2016-11-23", 833444, "JCI"),
            *quarterly(833444, "JCI", 2017, 2017),
        ]
    )
    found = identify(pl.concat([old, new]), reports, Lists())
    assert names(found, "TYC@2012-01-03") == [
        ("TYC", 833444, date(2012, 1, 3), date(2016, 9, 5)),
        ("JCI", 833444, date(2016, 9, 6), None),
    ]
    assert len(found.assets) == 1


def test_of_two_classes_that_end_together_the_most_traded_one_goes_on(trades: Rows, filings: Rows) -> None:
    classes = trades(
        {"DISCA": [(date(2020, 1, 2), date(2022, 4, 8), 24)], "DISCK": [(date(2020, 1, 2), date(2022, 4, 8), 23)]}
    )
    traded = pl.concat([classes, trades({"WBD": [(date(2022, 4, 11), date(2022, 12, 30), 24.5)]})])
    reports = filings([*quarterly(1437107, "DISCA", 2020, 2021), ("2022-05-05", 1437107, "WBD")])
    written = Lists(classes=(ShareClass(symbol="DISCK", named="DISCA", proof=PAPER),))
    found = identify(traded, reports, written)
    assert [name[0] for name in names(found, "DISCA@2020-01-02")] == ["DISCA", "WBD"]
    assert [name[0] for name in names(found, "DISCK@2020-01-02")] == ["DISCK"]
