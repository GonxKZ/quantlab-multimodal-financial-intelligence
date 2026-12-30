"""A registered version says what the study says, at the closes that its runs saw and at the ones that came later."""

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from quantlab.contracts.forecasts import FIELDS, Forecast
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Method, Permit
from quantlab.registry.loaded import Loaded, UnknownOriginError, load
from quantlab.registry.store import AlteredVersionError, Registry
from quantlab.walkforward import SealedPeriodError
from quantlab.workspace import Workspace

NAME = "volatility"
LAST = date(2014, 10, 31)  # of the runs of the version


@pytest.fixture(scope="module")
def loaded(filled: Registry, short: Workspace) -> Loaded:
    return load(filled, NAME, 1, short)


def at(panel: Panel, forecast: Forecast, day: date, field: str) -> dict[str, list[float]]:
    """What a forecast says of each asset at one close, by its identifier."""
    (row,) = np.flatnonzero(panel.sessions[forecast.origins] == np.datetime64(day))
    values = getattr(forecast, field)[row]
    return {asset: values[column].tolist() for column, asset in enumerate(panel.assets)}


@pytest.mark.parametrize("day", [date(2013, 1, 2), date(2014, 3, 5), LAST])
def test_at_a_stored_close_it_says_the_same_numbers(
    loaded: Loaded, longer: Workspace, mixed: Method, day: date
) -> None:
    """Also at the first one: the panel ends there, so nobody can have read what came later."""
    panel = longer.panel("B")
    study = longer.forecast(mixed, "B", panel)
    seen, said = loaded.forecast(day)
    assert seen.sessions[-1] == panel.sessions[said.origins[-1]] == np.datetime64(day)
    for field in ("variance", "quantiles", "shortfall"):
        wanted, found = at(panel, study, day, field), at(seen, said, day, field)
        for asset in found:
            if asset in at_that_day(longer, day):
                np.testing.assert_array_equal(found[asset], wanted[asset], err_msg=f"{asset} {field}")


def at_that_day(space: Workspace, day: date) -> tuple[str, ...]:
    return space.panel("B", last=day).assets


@pytest.mark.parametrize("day", [date(2014, 11, 3), date(2014, 12, 19)])
def test_later_it_says_what_the_study_would_have_said(
    loaded: Loaded, longer: Workspace, mixed: Method, day: date
) -> None:
    panel = longer.panel("B")
    study = longer.forecast(mixed, "B", panel)
    seen, said = loaded.forecast(day)
    for field in ("variance", "quantiles", "shortfall"):
        wanted, found = at(panel, study, day, field), at(seen, said, day, field)
        assert found.keys() == wanted.keys()
        for asset, values in found.items():
            np.testing.assert_allclose(values, wanted[asset], rtol=1e-5, err_msg=f"{asset} {field}")
        assert np.isfinite([*found.values()]).any()


def test_who_enters_later_moves_nobody_from_his_place(loaded: Loaded, short: Workspace) -> None:
    """S003 joins the universe in 2016, and its column goes in the middle. A regression keeps its numbers by column."""
    before, after = date(2015, 6, 30), date(2016, 6, 30)
    joined = set(short.panel("B", last=after).assets) - set(short.panel("B", last=before).assets)
    assert joined == {"S003"}
    seen, said = loaded.forecast(before)
    later, then = loaded.forecast(after)
    assert seen.assets == later.assets == loaded.card.assets
    assert "S003" not in later.assets
    assert then.variance is not None
    assert said.variance is not None
    np.testing.assert_allclose(then.variance[: len(said.origins)], said.variance, rtol=1e-6)
    assert np.isfinite(then.variance[-1][later.members[-1]]).all()


def test_it_says_nothing_of_the_days_before_its_first_origin(loaded: Loaded) -> None:
    with pytest.raises(UnknownOriginError, match="2013-01-02"):
        loaded.forecast(date(2012, 12, 31))


def test_the_sealed_period_waits_for_a_published_plan(loaded: Loaded, short: Workspace) -> None:
    sealed = short.protocol.sealed_from
    with pytest.raises(SealedPeriodError, match="2016-07-01"):
        loaded.forecast(sealed)
    permit = Permit(
        plan_sha256="0" * 64,
        commit="0" * 40,
        experiments={},
        first=sealed,
        last=date(2016, 12, 30),
        opened_at=datetime(2026, 12, 30, tzinfo=UTC),
        reason="the plan is published",
    )
    short.results.mkdir()
    openings = short.results / "openings.jsonl"
    openings.write_text(permit.model_dump_json() + "\n")
    try:
        panel, _ = loaded.forecast(sealed)
    finally:
        openings.unlink()
    assert panel.sessions[-1] == np.datetime64(sealed)


def test_it_does_not_look_at_the_settings_of_today(filled: Registry, longer: Workspace, loaded: Loaded) -> None:
    """The study has gone on and its dates are others: the version keeps the ones that it was trained with."""
    _, mine = loaded.forecast(LAST)
    _, other = load(filled, NAME, 1, longer).forecast(LAST)
    for field in FIELDS:
        if (values := getattr(mine, field)) is not None:
            np.testing.assert_array_equal(values, getattr(other, field))


def _files(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def test_no_changed_file_is_loaded(registry: Registry, short: Workspace) -> None:
    folder = registry.place(NAME, 1)
    names = _files(folder)
    assert {"card.json", "SHA256SUMS"} < set(names)
    assert sum(name.endswith("/forecasts.parquet") for name in names) == 4  # log_har also said the years of `stack`
    assert not any(name.endswith((".pkl", ".pickle", ".joblib")) for name in names)
    for name in names:
        file = folder / name
        good = file.read_bytes()
        middle = len(good) // 2
        file.write_bytes(good[:middle] + bytes([good[middle] ^ 1]) + good[middle + 1 :])
        with pytest.raises(AlteredVersionError):
            load(registry, NAME, 1, short)
        file.write_bytes(good)
    load(registry, NAME, 1, short)


def test_a_version_moved_to_another_number_is_noticed(registry: Registry, short: Workspace) -> None:
    (registry.folder / NAME / "000001").rename(registry.folder / NAME / "000002")
    with pytest.raises(AlteredVersionError, match="volatility 1"):
        load(registry, NAME, 2, short)
