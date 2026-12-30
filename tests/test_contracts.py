"""Rules that every component must meet. A new module is tested as soon as its file exists."""

import argparse
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from quantlab import discovery, models, postprocess, sessions
from quantlab.assemble import assemble, delayed, with_forecast
from quantlab.config import Refit, Schedule
from quantlab.contracts.components import Command, PlaceboSpec, SourceSpec
from quantlab.contracts.forecasts import FIELDS, Cleanliness, Forecast
from quantlab.contracts.models import FitReport, FitWindow, Forecaster, ModelSpec, Runtime
from quantlab.contracts.panel import HORIZONS, Documents, Panel, Rows, future_variance
from quantlab.contracts.tables import MemoryTables, Quality, Table, TableError, check
from quantlab.models.reference import ewma
from quantlab.sessions import instant
from quantlab.synthetic import ENCODERS, World, invent
from quantlab.walkforward import LookAheadError, SealedPeriodError, walk, walk_forward

FIRST, LAST = date(2014, 1, 2), date(2016, 12, 30)
MARKET, TEXTS = "SPX", ("filing", "headline")
FEATURES = discovery.names("quantlab.features")
MODELS = discovery.names("quantlab.models")
STEPS = discovery.names("quantlab.postprocess")
PLACEBOS = discovery.names("quantlab.placebos")
SOURCES = discovery.names("quantlab.sources")
COMMANDS = discovery.names("quantlab.commands")
SEALED = date(2016, 10, 1)
LATER = instant(np.datetime64("2030-01-01"))

type Arrays = Mapping[str, np.ndarray[tuple[int, ...], np.dtype[Any]]]


@pytest.fixture(scope="session")
def world() -> World:
    return invent(FIRST, LAST)


def built(tables: MemoryTables, last: date = LAST, features: tuple[str, ...] = FEATURES) -> Panel:
    return assemble(tables, FIRST, last, MARKET, features, TEXTS, ENCODERS[0])


@pytest.fixture(scope="session")
def panel(world: World) -> Panel:
    return built(world.tables)


def altered(tables: MemoryTables, change: str, moment: datetime) -> MemoryTables:
    """The same tables with a future of nonsense, or with their rows in another order."""
    frames: dict[Table, pl.DataFrame] = {}
    for table in tables.versions:
        rows = tables.scan(table, LATER).collect()
        if change == "poison" and "available_at" in rows.columns:
            numbers = [c for c, kind in rows.schema.items() if kind == pl.Float64]
            late = pl.col("available_at") > moment
            rows = rows.with_columns(
                pl.when(late).then(pl.col(c) * 1e3 + 7).otherwise(pl.col(c)).alias(c) for c in numbers
            )
        frames[table] = rows.sample(fraction=1.0, shuffle=True, seed=1) if change == "shuffle" else rows
    return MemoryTables(frames, tables.version)


def edited(tables: MemoryTables, table: Table, change: Callable[[pl.DataFrame], pl.DataFrame]) -> MemoryTables:
    """The same tables, with one of them changed."""
    frames = {name: tables.scan(name, LATER).collect() for name in tables.versions}
    return MemoryTables(frames | {table: change(frames[table])}, "edited")


def arrays(part: Panel | Documents) -> Arrays:
    """Every field that is an array. They are found, not listed: a new one is compared from its first day."""
    values: dict[str, Any] = {field.name: getattr(part, field.name) for field in fields(part)}
    return {name: values[name] for name in values if isinstance(values[name], np.ndarray)}


def _same_panel(one: Panel, two: Panel) -> None:
    assert (one.assets, one.symbols, one.kinds, one.market) == (two.assets, two.symbols, two.kinds, two.market)
    assert (one.features.keys(), one.documents.keys()) == (two.features.keys(), two.documents.keys())
    groups: list[tuple[str, Arrays, Arrays]] = [
        ("", arrays(one), arrays(two)),
        ("features.", one.features, two.features),
        *((f"{kind}.", arrays(texts), arrays(two.documents[kind])) for kind, texts in one.documents.items()),
    ]
    for group, mine, other in groups:
        for name, values in mine.items():
            np.testing.assert_array_equal(values, other[name], err_msg=group + name)


@pytest.mark.parametrize("name", FEATURES)
@pytest.mark.parametrize("change", ["cut", "poison", "shuffle"])
def test_a_feature_never_reads_the_future(world: World, panel: Panel, name: str, change: str) -> None:
    last = 300  # a split, a correction and a company that already trades are still to come
    if change == "cut":
        other = built(world.tables, panel.sessions[last].item(), (name,))
    else:
        other = built(altered(world.tables, change, instant(panel.closes[last])), LAST, (name,))
    columns = [panel.assets.index(asset) for asset in other.assets]  # who enters later is not in the shorter panel
    assert other.features
    for label, values in other.features.items():
        np.testing.assert_array_equal(values[: last + 1], panel.features[label][: last + 1, columns])


def _row(whole: Forecast, k: int) -> Forecast:
    given = {name: getattr(whole, name) for name in FIELDS}
    cut = {name: None if values is None else values[k : k + 1] for name, values in given.items()}
    return replace(whole, origins=whole.origins[k : k + 1], cleanliness=whole.cleanliness[k : k + 1], **cut)


def _same(one: Forecast, two: Forecast, tolerance: float, columns: list[int] | None = None) -> None:
    for name in FIELDS:
        a, b = getattr(one, name), getattr(two, name)
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_allclose(a, b if columns is None else b[:, columns], rtol=tolerance, atol=1e-12)


@pytest.mark.parametrize("name", MODELS)
def test_a_model_keeps_its_contract(panel: Panel, name: str, tmp_path: Path) -> None:
    spec = models.get(name)
    model = spec.create(spec.smoke, Runtime())
    report = model.fit(panel.until(499), FitWindow(0, 499), HORIZONS, seed=0)
    origins = np.arange(500, 520)
    whole = model.predict(panel.until(519), origins)
    assert report.parameters >= 0
    for k in (0, 7, 18):
        _same(_row(whole, k), model.predict(panel.until(500 + k), origins[k : k + 1]), 1e-5)
    _same(whole, model.predict(panel.until(519), origins), 0)
    model.save(tmp_path)
    _same(whole, spec.read(tmp_path, Runtime()).predict(panel.until(519), origins), 0)
    if whole.quantiles is not None:
        assert (np.diff(whole.quantiles, axis=-1) >= 0).all()


@pytest.mark.parametrize("name", MODELS)
def test_a_model_learns_nothing_from_a_company_that_enters_later(world: World, panel: Panel, name: str) -> None:
    """Fitted with the panel of that day, or with one built years later and cut at that day, it is the same model."""
    last = 300
    that_day = built(world.tables, panel.sessions[last].item())
    later = [column for column, asset in enumerate(panel.assets) if asset not in that_day.assets]
    assert np.isfinite(panel.variance[:last, later]).any()  # one of them already trades: there is something to learn
    spec, answers = models.get(name), list[Forecast]()
    for seen in (that_day, panel.until(last)):
        model = spec.create(spec.smoke, Runtime())
        model.fit(seen, FitWindow(0, last), HORIZONS, seed=0)
        answers.append(model.predict(seen, np.arange(last, last + 1)))
    _same(answers[0], answers[1], 1e-5, [panel.assets.index(asset) for asset in that_day.assets])


@pytest.mark.parametrize("name", STEPS)
def test_a_step_only_uses_outcomes_that_were_known(panel: Panel, name: str) -> None:
    model = ewma.Ewma(ewma.Params(), Runtime())
    model.fit(panel, FitWindow(0, 0), HORIZONS, seed=0)
    step, whole = postprocess.get(name).build({}), model.predict(panel, np.arange(30, 700))
    after = step(whole, panel)
    short = replace(whole, origins=whole.origins[:500], cleanliness=whole.cleanliness[:500], **_first(whole, 500))
    before = step(short, panel.until(int(short.origins[-1])))
    _same(before, replace(after, origins=short.origins, cleanliness=short.cleanliness, **_first(after, 500)), 1e-6)


def _first(whole: Forecast, count: int) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None]:
    return {name: None if (values := getattr(whole, name)) is None else values[:count] for name in FIELDS}


@pytest.mark.parametrize("name", PLACEBOS)
def test_a_substitute_does_not_know_the_future_either(panel: Panel, name: str) -> None:
    spec, seen = discovery.load("quantlab.placebos", name, PlaceboSpec), panel.until(500)
    broken = spec.apply(seen, 0)
    _same_panel(broken, spec.apply(panel, 0).until(500))
    assert broken.features.keys() == seen.features.keys()
    # it breaks variables and texts: prices and universe decide the outcomes, and those are the same for everybody
    _same_panel(replace(broken, features=seen.features, documents=seen.documents), seen)


@pytest.mark.parametrize("name", SOURCES)
def test_a_source_has_a_card_and_every_file_a_digest(name: str) -> None:
    card = discovery.load("quantlab.sources", name, SourceSpec).card
    assert card.license
    assert card.citation
    assert all(file.sha256 or file.sha1 or file.revised for file in card.files)


@pytest.mark.parametrize("name", COMMANDS)
def test_a_command_explains_itself(name: str) -> None:
    command, parser = discovery.load("quantlab.commands", name, Command), argparse.ArgumentParser(prog=name)
    command.configure(parser)
    assert command.help[0].islower()
    assert parser.format_help()


def test_the_test_period_is_sealed(panel: Panel) -> None:
    spec = models.get("reference.ewma")
    refit = Refit(window="rolling", every=21, length=252, least=252)
    schedule = Schedule(first=date(2016, 9, 1), last=SEALED, refit=refit)
    with pytest.raises(SealedPeriodError):
        walk_forward(spec, {}, panel, schedule, 0, Runtime(), SEALED)


def posing(kind: type[ewma.Ewma]) -> ModelSpec[ewma.Params]:
    """A model written for one test, as the walk receives any other."""

    def create(params: ewma.Params, runtime: Runtime) -> Forecaster:
        return kind(params, runtime)

    return ModelSpec(card=ewma.SPEC.card, params=ewma.Params, create=create, read=ewma.read, smoke=ewma.Params())


def test_a_model_never_holds_a_later_session(panel: Panel) -> None:
    """Only this makes a fit wait for its labels: with one more row in memory it would learn from an outcome."""
    held: list[tuple[str, int]] = []

    class Witness(ewma.Ewma):
        def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
            held.append(("fit", len(panel.sessions) - 1))
            return super().fit(panel, window, horizons, seed)

        def predict(self, panel: Panel, origins: Rows) -> Forecast:
            held.append(("whole" if len(origins) > 1 else "alone", len(panel.sessions) - 1))
            assert len(panel.sessions) - 1 == origins[-1]
            return super().predict(panel, origins)

    schedule = Schedule(first=date(2016, 1, 4), last=date(2016, 6, 30), refit=Refit(window="rolling", every=21))
    walk_forward(posing(Witness), {}, panel, schedule, 0, Runtime(), SEALED)
    first, last = (int(np.searchsorted(panel.sessions, np.datetime64(day))) for day in (schedule.first, schedule.last))
    starts = list(range(first, last + 1, 21))
    assert [row for what, row in held if what == "fit"] == starts
    assert [row for what, row in held if what == "whole"] == [min(start + 20, last) for start in starts]


def test_a_cut_panel_keeps_nothing_later(panel: Panel) -> None:
    news = panel.documents["filing"].row
    last = int(news[len(news) // 2]) - 1  # there is a text on the next day
    assert {"closes", "rank", "variance", "quality"} < arrays(panel).keys()
    by_hand = replace(
        panel,
        **{name: values[: last + 1] for name, values in arrays(panel).items()},
        features={name: values[: last + 1] for name, values in panel.features.items()},
        documents={
            kind: replace(texts, **{name: values[texts.row <= last] for name, values in arrays(texts).items()})
            for kind, texts in panel.documents.items()
        },
    )
    _same_panel(panel.until(last), by_hand)


class Cheat(ewma.Ewma):
    """It reads the next session whenever the block leaves it in memory."""

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        honest = super().predict(panel, origins)
        ahead = np.minimum(origins + 1, len(panel.sessions) - 1)
        assert honest.variance is not None
        return replace(
            honest, variance=honest.variance * (1 + panel.variance[ahead][..., None]).astype(np.float32) ** 99
        )


def test_a_model_that_reads_the_rest_of_its_block_is_caught(panel: Panel) -> None:
    schedule = Schedule(first=date(2016, 1, 4), last=date(2016, 6, 30), refit=Refit(window="rolling", every=21))
    walk_forward(ewma.SPEC, {}, panel, schedule, 0, Runtime(), SEALED)
    with pytest.raises(LookAheadError):
        walk_forward(posing(Cheat), {}, panel, schedule, 0, Runtime(), SEALED)


def test_labels_wait_for_their_horizon(panel: Panel) -> None:
    known = future_variance(panel.until(400), 21).value
    assert np.isnan(known[380:]).all()
    assert np.isfinite(known[379, 0])
    np.testing.assert_allclose(known[:380, 0], future_variance(panel, 21).value[:380, 0])


def test_a_company_that_stops_trading_keeps_its_last_labels(panel: Panel) -> None:
    column = panel.assets.index("S002")
    last = int(np.flatnonzero(np.isfinite(panel.variance[:, column]))[-1])
    target = future_variance(panel, 5)
    assert target.truncated[last - 4 : last, column].all()
    assert np.isfinite(target.value[last - 1, column])
    assert not target.truncated[last - 5, column]
    assert not panel.members[last + 1 :, column].any()


def test_splits_and_dividends_are_not_moves(world: World, panel: Panel) -> None:
    columns = [world.names.index(asset) for asset in panel.assets]
    traded = np.isfinite(panel.dollar_volume)
    follows = traded & (traded.cumsum(0) > 1)  # the first price of a company has none before it
    np.testing.assert_allclose(panel.returns, np.where(follows, world.returns[:, columns], np.nan), atol=1e-12)
    # the range of a price seen every five minutes falls short of the true one, so the average stays below one
    assert 0.75 < np.nanmean(panel.variance / world.daily_variance[:, columns]) < 1.0


def test_a_split_or_a_dividend_on_a_day_without_a_price_is_not_lost(world: World) -> None:
    """The night lasts until the next price, and everything that happened in it counts."""
    happened = world.tables.scan(Table.CORPORATE_ACTION, LATER).select("asset_id", session="ex_date").collect()

    def with_gaps(bars: pl.DataFrame) -> pl.DataFrame:
        return bars.join(happened, on=["asset_id", "session"], how="anti").sample(fraction=0.7, seed=0)

    gaps = built(edited(world.tables, Table.DAILY_BAR, with_gaps), LAST, ())
    traded, columns = np.isfinite(gaps.dollar_volume), [world.names.index(asset) for asset in gaps.assets]
    assert (np.isfinite(gaps.returns).sum(0) == traded.sum(0) - 1).all()
    total = world.returns[:, columns].cumsum(0)
    since_the_first = total - total[traded.argmax(0), np.arange(len(columns))]
    # what was paid would have moved with a price that nobody saw: it is worth less than a thousandth
    np.testing.assert_allclose(np.nancumsum(gaps.returns, 0)[traded], since_the_first[traded], atol=1e-3)


def test_a_payment_on_the_day_of_a_split_is_in_the_new_shares(world: World) -> None:
    """With no price on the eve of the split, a dollar paid then is a quarter of a dollar paid on the day."""
    eve, day, mine = date(2015, 7, 2), date(2015, 7, 6), pl.col("asset_id") == "S000"
    tables = edited(world.tables, Table.DAILY_BAR, lambda bars: bars.remove(mine & (pl.col("session") == eve)))
    paid = mine & (pl.col("kind") == "dividend")
    a_quarter = [
        pl.when(paid).then(pl.lit(day)).otherwise(pl.col("ex_date")).alias("ex_date"),
        pl.when(paid).then(pl.col("cash") / 4).otherwise(pl.col("cash")).alias("cash"),
    ]
    other = edited(tables, Table.CORPORATE_ACTION, lambda rows: rows.with_columns(a_quarter))
    assert other.versions[Table.CORPORATE_ACTION] != tables.versions[Table.CORPORATE_ACTION]
    np.testing.assert_allclose(built(other, LAST, ()).returns, built(tables, LAST, ()).returns, atol=1e-12)


def test_a_split_that_nobody_confirmed_leaves_one_night_without_a_value(world: World, panel: Panel) -> None:
    unknown = pl.when(pl.col("kind") == "split").then(np.nan).otherwise(pl.col("factor")).alias("factor")
    other = built(edited(world.tables, Table.CORPORATE_ACTION, lambda rows: rows.with_columns(unknown)), LAST, ())
    expected = panel.returns.copy()
    expected[len(panel.sessions) // 2, panel.assets.index("S000")] = np.nan
    np.testing.assert_array_equal(other.returns, expected)


def test_a_split_on_a_day_without_a_session_counts_on_the_next_one(world: World, panel: Panel) -> None:
    holiday = pl.col("ex_date").replace(date(2015, 7, 6), date(2015, 7, 3))
    other = edited(world.tables, Table.CORPORATE_ACTION, lambda rows: rows.with_columns(holiday))
    assert other.versions[Table.CORPORATE_ACTION] != world.tables.versions[Table.CORPORATE_ACTION]
    np.testing.assert_array_equal(built(other, LAST, ()).returns, panel.returns)


def test_a_price_of_a_day_without_a_session_is_refused(world: World) -> None:
    sunday = pl.col("session").replace(date(2015, 3, 9), date(2015, 3, 8))
    with pytest.raises(TableError, match="a day without a session"):
        built(edited(world.tables, Table.DAILY_BAR, lambda bars: bars.with_columns(sunday)), LAST, ())


def test_a_bar_with_an_invalid_range_keeps_its_return_and_has_no_variance(world: World, panel: Panel) -> None:
    row, column = 300, panel.assets.index("S001")
    marked = (pl.col("asset_id") == "S001") & (pl.col("session") == panel.sessions[row].item())
    quality = pl.when(marked).then(Quality.RANGE_INVALID.value).otherwise(pl.col("quality")).cast(pl.UInt16)
    bars = edited(world.tables, Table.DAILY_BAR, lambda rows: rows.with_columns(quality.alias("quality")))
    other, variance = built(bars, LAST, ()), panel.variance.copy()
    variance[row, column] = np.nan
    np.testing.assert_array_equal(other.variance, variance)
    np.testing.assert_array_equal(other.returns, panel.returns)
    assert np.argwhere(other.quality).tolist() == [[row, column]]


@pytest.mark.parametrize("ahead", [0, 30])
def test_a_panel_built_later_says_the_same_about_an_earlier_day(world: World, ahead: int) -> None:
    """Also when the universe of a quarter is decided `ahead` days before it starts to count."""
    decided = pl.col("formation") - timedelta(days=ahead)
    tables = edited(world.tables, Table.UNIVERSE_MEMBER, lambda rows: rows.with_columns(decided))
    starts = tables.scan(Table.UNIVERSE_MEMBER, LATER).filter(pl.col("asset_id") == "S009").collect()["valid_from"]
    later = built(tables, LAST, ())
    last = later.locate(np.datetime64(min(starts))) - 1
    that_day, later = built(tables, later.sessions[last].item(), ()), later.until(last)
    there = [later.assets.index(asset) for asset in that_day.assets]
    for name, values in arrays(that_day).items():
        same = arrays(later)[name]
        np.testing.assert_array_equal(values, same if same.ndim == 1 else same[:, there], err_msg=name)
    others = np.delete(later.rank, there, 1)
    assert others.shape[1]
    assert not others.any()


def test_who_left_the_universe_before_the_first_session_is_not_in_the_panel(world: World, panel: Panel) -> None:
    left = date(2016, 7, 1)  # S002 stopped trading in April
    assert "S002" in panel.assets
    assert "S002" not in assemble(world.tables, left, LAST, MARKET).assets


def test_a_row_used_before_it_exists_is_rejected(world: World) -> None:
    rows = world.tables.scan(Table.DAILY_BAR, LATER).collect()
    with pytest.raises(TableError, match="used before it happened"):
        check(Table.DAILY_BAR, rows.with_columns(pl.col("event_at") + timedelta(hours=1)))


@pytest.mark.parametrize(
    ("table", "column", "day"),
    [(Table.DAILY_BAR, "session", date(2015, 3, 4)), (Table.CORPORATE_ACTION, "ex_date", date(2015, 7, 6))],
)
def test_what_arrived_late_does_not_enter_its_own_session(world: World, table: Table, column: str, day: date) -> None:
    moment = pl.col("available_at")
    late = pl.when(pl.col(column) == day).then(moment + timedelta(days=5)).otherwise(moment)
    with pytest.raises(TableError, match=rf"{table}: \d+ rows were not known at the close"):
        built(edited(world.tables, table, lambda rows: rows.with_columns(late)), LAST, ())


def test_a_text_that_gives_a_number_and_a_symbol_enters_once(world: World, panel: Panel) -> None:
    symbol = pl.when(pl.col("cik") == 1000).then(pl.lit("AAA")).otherwise(pl.col("symbol")).alias("symbol")
    other = built(edited(world.tables, Table.DOCUMENT, lambda rows: rows.with_columns(symbol)), LAST, ())
    _same_panel(other, replace(panel, features={}))


def test_a_text_enters_at_the_first_close_that_knew_it(world: World, panel: Panel) -> None:
    texts = world.tables.scan(Table.DOCUMENT, LATER).collect().sort("available_at")
    moments = {
        kind: rows["available_at"].to_list() for (kind,), rows in texts.partition_by("kind", as_dict=True).items()
    }
    assert {moment.astimezone(ZoneInfo("America/New_York")).time() for moment in moments["filing"]} == {time(17, 45)}
    for kind, documents in panel.documents.items():
        assert len(documents.row)
        assert (np.diff(documents.row) >= 0).all()
        known = panel.closes[documents.row]
        before = panel.closes[documents.row - 1]
        mine = np.asarray([moment.replace(tzinfo=None) for moment in moments[kind]], "datetime64[us]")
        assert all(((mine > low) & (mine <= high)).any() for low, high in zip(before, known, strict=True))


def test_nobody_expected_a_sudden_closure() -> None:
    sandy = sessions.expected(np.asarray(["2012-10-26"], "datetime64[D]"), 3)
    assert sandy.astype(str).tolist() == [["2012-10-29", "2012-10-30", "2012-10-31"]]
    days, _ = sessions.between(date(2012, 10, 26), date(2012, 10, 31))
    assert days.astype(str).tolist() == ["2012-10-26", "2012-10-31"]
    with pytest.raises(ValueError, match="the calendar goes from"):
        sessions.between(date(1999, 1, 4), date(2003, 1, 3))


def test_a_stored_forecast_can_be_the_offset_of_a_network(panel: Panel) -> None:
    model = ewma.Ewma(ewma.Params(), Runtime())
    model.fit(panel, FitWindow(0, 0), HORIZONS, seed=0)
    said = model.predict(panel, np.arange(200, 520))
    seen = with_forecast(panel, "base", replace(said, cleanliness=np.full(320, Cleanliness.BUILT.value)))
    spec = models.get("neural.gru")
    network = spec.build({"network": {"width": 8}, "offset": "base", "training": {"epochs": 0}}, Runtime())
    report = network.fit(seen.until(499), FitWindow(0, 499), HORIZONS, seed=0)
    answer = network.predict(seen.until(519), np.arange(510, 520))
    assert report.details["windows"]
    assert said.variance is not None
    assert answer.variance is not None
    np.testing.assert_allclose(answer.variance, said.variance[310:], rtol=1e-4)


def test_a_delay_moves_what_is_known_and_not_the_prices(panel: Panel) -> None:
    late = delayed(panel, 1)
    _same_panel(replace(late, features=panel.features, documents=panel.documents), panel)
    for name, values in late.features.items():
        assert np.isnan(values[0]).all()
        np.testing.assert_array_equal(values[1:], panel.features[name][:-1])
    for kind, texts in panel.documents.items():
        still = texts.row + 1 < len(panel.sessions)
        np.testing.assert_array_equal(late.documents[kind].row, texts.row[still] + 1)
        np.testing.assert_array_equal(late.documents[kind].column, texts.column[still])
        np.testing.assert_array_equal(late.documents[kind].vectors, texts.vectors[still])


def test_a_walk_goes_on_where_it_was_cut(panel: Panel) -> None:
    spec, refit = models.get("reference.log_har"), Refit(window="rolling", every=63)
    schedule = Schedule(first=date(2016, 1, 4), last=date(2016, 9, 30), refit=refit)
    whole = list(walk(spec, {}, panel, schedule, 0, Runtime(), SEALED))
    rest = list(walk(spec, {}, panel, schedule, 0, Runtime(), SEALED, done=2))
    assert [piece.block.window for piece in rest] == [piece.block.window for piece in whole[2:]]
    for one, two in zip(rest, whole[2:], strict=True):
        _same(one.forecast, two.forecast, 0)
