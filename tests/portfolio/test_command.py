"""`quantlab portfolio` on the invented market, from the forecasts of a method to the file that is published."""

import shutil
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quantlab import demo
from quantlab.cli import main
from quantlab.commands.portfolio import departures, simulated
from quantlab.config import digest, read
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Permit, Plan
from quantlab.contracts.tables import MemoryTables, Table
from quantlab.experiments import run_all, settings_digest
from quantlab.portfolio.costs import Assumptions
from quantlab.portfolio.report import Published
from quantlab.synthetic import invent
from quantlab.walkforward import SealedPeriodError
from quantlab.workspace import MissingRunError, Workspace

DEMO = Path(demo.__file__).parent
FILE = Path(__file__).parents[2] / "configs/portfolio/default.toml"
METHOD = "reference.average"
ORDER = ["portfolio", METHOD, "--span", "B", "--assumptions", str(FILE)]
FAR = datetime(2030, 1, 1, tzinfo=UTC)  # when everything of the invented market is known


@pytest.fixture(autouse=True)
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An empty place to work, with the short study as configuration."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(DEMO))
    return tmp_path


def test_it_simulates_what_a_method_said_and_publishes_every_case(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for part in ("reference.ewma", "reference.log_har"):
        assert main(["run", part, "--span", "B"]) == 0
    runs = {file.parent.name for file in (folder / "runs").glob("*/run.json")}
    capsys.readouterr()
    assert main(ORDER) == 0
    said = capsys.readouterr().out
    place = Path("results/portfolio/B.json")
    assert said.endswith(f"Every case is in {place}\n")
    published = Published.model_validate_json(place.read_text(encoding="utf-8"))
    assert (published.span, published.data_version, set(published.runs)) == ("B", "synthetic-0", runs)
    assert [method.id for method in published.methods] == [METHOD]
    assert set(published.tables) == {
        "daily_bar", "corporate_action", "asset_symbol", "universe_member", "filing_event"
    }  # fmt: skip
    found = published.comparison
    assert (found.first, found.last) == (date(2014, 1, 2), date(2014, 12, 31))
    assert [(each.rule, each.method) for each in found.portfolios] == [
        ("buy_and_hold", None),
        ("equal_weights", None),
        ("volatility_target", METHOD),
        ("inverse_variance", METHOD),
    ]
    assert "The market is invented" in said
    for each in found.portfolios:
        main_case = each.outcomes[0]
        assert main_case.traded > 0
        assert main_case.growth is not None
        line = next(line for line in said.splitlines() if line.startswith(each.rule))
        assert f"{100 * main_case.growth.net:.2f}" in line.split()
    assert f"return_sign: {METHOD}" in said  # none of these models says anything of the return
    assert main(ORDER) == 0  # again, over the same file
    assert [file.name for file in Path("results/portfolio").iterdir()] == ["B.json"]


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (f"{METHOD} --span B", "error: reference.ewma has not said anything over B"),
        (f"{METHOD} --span test", "error: prices from 2015-01-02 on wait for a plan that nobody has opened"),
        ("../../protocol --span B", "error: '../../protocol' is neither a method nor an experiment"),
        ("nothing --span B", "error: 'nothing' is neither a method nor an experiment"),
        (f"{METHOD} --span B --data-version newest", "error: 'newest' is not the seed"),
        (f"{METHOD} --span B --assumptions none.toml", "error: none.toml: No such file"),
        (f"{METHOD} --span B --assumptions .", "error: .: Is a directory"),
    ],
)
def test_a_mistake_is_explained_and_leaves_nothing(
    folder: Path, capsys: pytest.CaptureFixture[str], order: str, message: str
) -> None:
    given = order.split()
    assert main(["portfolio", *given, *([] if "--assumptions" in given else ["--assumptions", str(FILE)])]) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith(message)
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("order", [["portfolio"], ["portfolio", METHOD], ["portfolio", METHOD, "--span", "stack"]])
def test_an_order_that_is_not_complete_shows_how_it_is_used(
    capsys: pytest.CaptureFixture[str], order: list[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(order)
    assert stopped.value.code == 2
    assert "usage: quantlab portfolio" in capsys.readouterr().err


def test_the_assumptions_live_with_the_rest_of_the_settings(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = shutil.copytree(DEMO, folder / "configs")
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(configs))
    assert main(["portfolio", METHOD, "--span", "B"]) == 1
    assert f"{configs}/portfolio/default.toml: No such file" in capsys.readouterr().err
    (configs / "portfolio").mkdir()
    (configs / "portfolio/default.toml").write_text(FILE.read_text(encoding="utf-8").replace("capital = ", "capitl = "))
    assert main(["portfolio", METHOD, "--span", "B"]) == 1
    assert "capitl" in capsys.readouterr().err


@pytest.fixture(scope="module")
def longer() -> MemoryTables:
    """The same market with other dates: S002 goes bankrupt in February of 2014, inside what B scores."""
    return invent(date(2010, 1, 4), date(2015, 6, 30)).tables


type Study = Callable[..., Workspace]


def test_a_bankruptcy_goes_from_its_notice_to_the_report(study: Study, longer: MemoryTables) -> None:
    space = study(tables=longer)
    method = space.method(METHOD)
    for part in method.parts:
        run_all(space, space.experiment(part), "B")
    found = simulated(space, [method], "B", read(FILE, Assumptions)).comparison
    (gone,) = found.gone
    assert (gone.asset, gone.reason) == ("S002", "bankrupt")
    last = longer.scan(Table.ASSET_SYMBOL, FAR).filter(pl.col("asset_id") == "S002").collect()["valid_to"][0]
    assert last < gone.since <= last + timedelta(days=4)
    held = next(each for each in found.portfolios if each.rule == "equal_weights")
    main_case, worse = held.outcomes[0], next(each for each in held.outcomes if each.case.bankrupt == 1)
    assert main_case.growth is not None
    assert worse.growth is not None
    assert worse.growth.net < main_case.growth.net


def test_with_its_permit_the_sealed_period_is_simulated_whole(space: Workspace) -> None:
    """Both windows at once, and the runs of the span before it are named too: the forecasts lean on them."""
    method = space.method(METHOD)
    parts = [space.experiment(part) for part in method.parts]
    for part in parts:
        run_all(space, part, "B")
    given = read(FILE, Assumptions)
    with pytest.raises(SealedPeriodError):
        simulated(space, [method], "test", given)
    plan = Plan(
        protocol_sha256=digest(space.protocol),
        data_version=space.tables.version,
        experiments={part.id: settings_digest(part) for part in parts},
        weights={},
        methods=(method,),
        studies=(),
        contrasts=(),
    )
    span = space.protocol.spans["test"]
    permit = Permit(
        plan_sha256=digest(plan),
        commit="0" * 40,
        experiments=plan.experiments,
        first=span.first,
        last=span.last,
        opened_at=FAR,
        reason="a rehearsal",
    )
    space.results.mkdir()
    (space.results / "plan.json").write_text(plan.model_dump_json())
    (space.results / "openings.jsonl").write_text(permit.model_dump_json() + "\n")
    with pytest.raises(MissingRunError):  # the permit opens the period, and somebody has to go in first
        simulated(space, [method], "test", given)
    for part in parts:
        run_all(space, part, "test")
    published = simulated(space, [method], "test", given)
    found = published.comparison
    assert (found.first, found.last) == (date(2015, 1, 2), date(2016, 12, 30))
    assert len(published.runs) == 4
    assert [(gone.asset, gone.reason) for gone in found.gone] == [("S002", "bankrupt")]


def told(market: MemoryTables, *notices: tuple[str, int, int]) -> MemoryTables:
    """The symbols of a market with other notices: item, company, and days after the last price of S002."""
    symbols, events = (market.scan(table, FAR).collect() for table in (Table.ASSET_SYMBOL, Table.FILING_EVENT))
    last = symbols.filter(pl.col("asset_id") == "S002")["valid_to"][0]
    rows = [
        events[:1].with_columns(
            pl.lit(f"{item}-{cik}-{days}").alias("accession"),
            pl.lit(item).alias("item"),
            pl.lit(cik, pl.Int64).alias("cik"),
            *(
                pl.lit(datetime.combine(last, time(22), UTC) + timedelta(days=days))
                .cast(events.schema[name])
                .alias(name)
                for name in ("event_at", "published_at", "available_at")
            ),
        )
        for item, cik, days in notices
    ]
    return MemoryTables({Table.ASSET_SYMBOL: symbols, Table.FILING_EVENT: pl.concat([events[:0], *rows])}, "told")


@pytest.mark.parametrize(
    ("notices", "reason"),
    [
        ([("1.03", 1002, -2)], "bankrupt"),
        ([("1.03", 1002, 31)], "bankrupt"),
        ([("1.03", 1002, 32)], "unexplained"),
        ([("1.03", 1002, -32)], "unexplained"),
        ([("1.03", 1001, 0)], "unexplained"),  # of another company
        ([("2.01", 1002, 0)], "bought"),
        ([("2.01", 1002, 0), ("1.03", 1002, -20)], "bankrupt"),  # it sold what it had, and not for its owners
        ([("3.01", 1002, 0), ("2.02", 1002, 0)], "unexplained"),
        ([], "unexplained"),
    ],
)
def test_the_notices_say_why_a_company_stopped_trading(
    market: MemoryTables, small_panel: Panel, notices: list[tuple[str, int, int]], reason: str
) -> None:
    (left,) = departures(small_panel, told(market, *notices))
    assert (small_panel.assets[left.column], left.reason) == ("S002", reason)
    prices = np.isfinite(small_panel.returns[:, left.column])
    assert prices[left.row - 1]
    assert not prices[left.row :].any()


def test_a_notice_that_nobody_had_read_yet_does_not_count(market: MemoryTables, small_panel: Panel) -> None:
    (left,) = departures(small_panel, told(market, ("1.03", 1002, 9)))
    assert left.reason == "bankrupt"
    early = small_panel.until(left.row + 3)
    (left,) = departures(early, told(market, ("1.03", 1002, 9)))
    assert left.reason == "unexplained"
    assert departures(small_panel.until(left.row - 1), told(market)) == ()  # and then it had not left


def test_a_new_symbol_is_not_the_end_of_a_company(market: MemoryTables, small_panel: Panel) -> None:
    symbols = market.scan(Table.ASSET_SYMBOL, FAR).collect()
    changed = pl.concat(
        [
            symbols.filter(pl.col("asset_id") != "S001"),
            symbols.filter(pl.col("asset_id") == "S001").with_columns(valid_to=pl.lit(date(2015, 3, 31))),
            symbols.filter(pl.col("asset_id") == "S001").with_columns(
                valid_from=pl.lit(date(2015, 4, 1)), symbol=pl.lit("NEW")
            ),
        ]
    )
    events = market.scan(Table.FILING_EVENT, FAR).collect()
    tables = MemoryTables({Table.ASSET_SYMBOL: changed, Table.FILING_EVENT: events}, "changed")
    assert {small_panel.assets[left.column] for left in departures(small_panel, tables)} == {"S002"}
