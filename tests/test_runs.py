"""What a run leaves on disk: it appears complete, nobody changes it, and it is read back as it was."""

import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quantlab.contracts.forecasts import ALPHAS, FIELDS, LEVELS, Cleanliness, Forecast
from quantlab.contracts.models import FitReport
from quantlab.contracts.panel import HORIZONS, Panel
from quantlab.contracts.runs import RunRecord
from quantlab.contracts.tables import Table
from quantlab.errors import UserError
from quantlab.files import sha256
from quantlab.runs import AlteredRunError, RunStore, StoredBlock

type Records = Callable[..., RunRecord]


def said(panel: Panel, first: int = 500, last: int = 520) -> Forecast:
    """Every quantity that a model can give, with one asset that it does not speak of."""
    rng, shape = np.random.default_rng(0), (last - first, len(panel.assets), len(HORIZONS))
    variance = rng.random(shape, np.float32)
    variance[:, 3] = np.nan
    clean = np.full(last - first, Cleanliness.BUILT.value)
    clean[:5] = Cleanliness.EXPOSED.value
    return Forecast(
        origins=np.arange(first, last),
        horizons=HORIZONS,
        cleanliness=clean,
        variance=variance,
        mean=rng.random(shape, np.float32),
        degrees=np.full(shape, np.inf, np.float32),
        quantiles=rng.random((*shape, len(LEVELS)), np.float32),
        shortfall=rng.random((*shape, len(ALPHAS)), np.float32),
    )


def same(one: Forecast, two: Forecast) -> None:
    assert one.horizons == two.horizons
    np.testing.assert_array_equal(one.origins, two.origins)
    np.testing.assert_array_equal(one.cleanliness, two.cleanliness)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))


def keep(folder: Path) -> None:
    (folder / "weights").mkdir()
    (folder / "model.json").write_text("{}")
    (folder / "weights/one.bin").write_bytes(b"1")


def test_a_run_is_read_back_as_it_was_written(tmp_path: Path, small_panel: Panel, a_record: Records) -> None:
    store, forecast = RunStore(tmp_path / "runs"), said(small_panel)
    reports = [FitReport(parameters=3, curves={"loss": (2.0, 1.0)}), FitReport(parameters=3, curves={"loss": (0.5,)})]
    record = store.publish(a_record(), small_panel, forecast, reports, keep)
    same(store.forecast(record.id, small_panel), forecast)
    assert store.curves(record.id).rows() == [(0, "loss", 0, 2.0), (0, "loss", 1, 1.0), (1, "loss", 0, 0.5)]
    assert (store.model(record.id) / "model.json").read_text() == "{}"
    assert store.record(record.id) == record
    folder = tmp_path / "runs" / record.id
    assert {artifact.path for artifact in record.artifacts} == {
        "forecasts.parquet",
        "curves.parquet",
        "model/model.json",
        "model/weights/one.bin",
    }
    for artifact in record.artifacts:
        assert artifact.sha256 == sha256(folder / artifact.path)
        assert artifact.bytes == (folder / artifact.path).stat().st_size
    assert [path.name for path in (tmp_path / "runs").iterdir() if not path.name.startswith(".")] == [record.id]


def test_a_model_that_gives_only_the_variance_is_read_back_with_only_that(
    tmp_path: Path, small_panel: Panel, a_record: Records
) -> None:
    forecast = replace(said(small_panel), mean=None, degrees=None, quantiles=None, shortfall=None)
    store = RunStore(tmp_path)
    same(store.forecast(store.publish(a_record(), small_panel, forecast, ()).id, small_panel), forecast)


def test_a_forecast_moves_to_the_rows_and_columns_of_another_panel(
    tmp_path: Path, small_panel: Panel, a_record: Records
) -> None:
    store, forecast = RunStore(tmp_path), said(small_panel)
    store.publish(a_record(), small_panel, forecast, ())
    cut = small_panel.until(509)
    other = replace(
        cut,
        sessions=cut.sessions[100:],
        assets=("NEW@2016-01-04", *reversed(small_panel.assets[1:])),
    )
    moved = store.forecast(a_record().id, other)
    np.testing.assert_array_equal(moved.origins, np.arange(400, 410))
    assert moved.variance is not None
    assert forecast.variance is not None
    assert np.isnan(moved.variance[:, 0]).all()
    np.testing.assert_array_equal(moved.variance[:, 1:], forecast.variance[:10, :0:-1])
    assert moved.cleanliness.tolist() == ["C"] * 5 + ["A"] * 5


def test_a_run_of_other_dates_says_nothing_here(tmp_path: Path, small_panel: Panel, a_record: Records) -> None:
    store = RunStore(tmp_path)
    store.publish(a_record(), small_panel, said(small_panel), ())
    with pytest.raises(ValueError, match="no origin in this panel"):
        store.forecast(a_record().id, small_panel.until(400))


def test_the_newest_run_comes_first_and_the_failed_ones_too(
    tmp_path: Path, small_panel: Panel, a_record: Records
) -> None:
    store = RunStore(tmp_path)
    assert list(store.records()) == []
    for number, (experiment, span, state) in enumerate(
        [("a", "A", "finished"), ("a", "B", "finished"), ("b", "B", "finished"), ("a", "B", "failed")]
    ):
        name = f"20261228T10150{number}Z-{number:08x}"
        fingerprint, error = f"{number:08x}" + "0" * 56, "it broke" if state == "failed" else None
        record = a_record(id=name, experiment=experiment, span=span, state=state, fingerprint=fingerprint, error=error)
        store.publish(record, small_panel, None, ())
    assert [record.id[14] for record in store.records()] == ["3", "2", "1", "0"]
    assert [record.id[14] for record in store.records("a")] == ["3", "1", "0"]
    assert [record.id[14] for record in store.records("a", "B")] == ["3", "1"]
    assert next(store.records()).error == "it broke"


def test_a_run_is_done_while_it_would_read_the_same(tmp_path: Path, a_record: Records) -> None:
    store, asked = RunStore(tmp_path), a_record().fingerprint
    versions = {Table.DAILY_BAR: "one", Table.ASSET_SYMBOL: "two", Table.MACRO_OBSERVATION: "three"}
    assert store.finished(asked, versions, ()) is None
    done = store.publish(a_record(), None, None, ())
    assert store.finished(asked, versions, ()) == done
    assert store.finished(asked, versions | {Table.MACRO_OBSERVATION: "another"}, ()) == done  # it never read that one
    assert store.finished(asked, versions | {Table.DAILY_BAR: "another"}, ()) is None
    assert store.finished(asked, {Table.DAILY_BAR: "one"}, ()) is None
    assert store.finished(asked, versions, ("20261228T101400Z-00000000",)) is None
    assert store.finished("9f3a1c2e" + "1" * 56, versions, ()) is None


def test_a_failed_run_is_not_done(tmp_path: Path, a_record: Records) -> None:
    store = RunStore(tmp_path)
    failed = store.publish(a_record(state="failed", error="it broke"), None, None, ())
    versions = {Table.DAILY_BAR: "one", Table.ASSET_SYMBOL: "two"}
    assert store.finished(failed.fingerprint, versions, ()) is None


def test_a_file_that_somebody_changed_is_not_read(tmp_path: Path, small_panel: Panel, a_record: Records) -> None:
    store = RunStore(tmp_path)
    run = store.publish(a_record(), small_panel, said(small_panel), (), keep).id
    (tmp_path / run / "model/model.json").write_text('{"decay": 2}')
    with pytest.raises(AlteredRunError, match=r"model/model\.json is not the file that the run wrote"):
        store.model(run)
    with (tmp_path / run / "forecasts.parquet").open("ab") as file:
        file.write(b"0")
    with pytest.raises(AlteredRunError, match=r"forecasts\.parquet is not the file that the run wrote"):
        store.forecast(run, small_panel)


def test_a_file_that_the_run_did_not_write_is_not_loaded_with_the_model(
    tmp_path: Path, small_panel: Panel, a_record: Records
) -> None:
    store = RunStore(tmp_path)
    run = store.publish(a_record(), small_panel, None, (), keep).id
    (tmp_path / run / "model/extra.py").write_text("print('mine')")
    with pytest.raises(AlteredRunError, match=r"model/extra\.py is not the file that the run wrote"):
        store.model(run)


def test_a_run_without_model_says_so(tmp_path: Path, a_record: Records) -> None:
    store = RunStore(tmp_path)
    store.publish(a_record(), None, None, ())
    with pytest.raises(UserError, match="did not keep its model"):
        store.model(a_record().id)


@pytest.mark.parametrize("name", ["../outside", "/etc", ".partial", "", "20261228T101500Z-9f3a1c2e/../../outside"])
def test_no_name_leaves_the_folder(tmp_path: Path, a_record: Records, name: str) -> None:
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/run.json").write_text(a_record().model_dump_json())
    store = RunStore(tmp_path / "runs")
    store.publish(a_record(), None, None, ())
    for ask in (store.record, store.curves, store.model):
        with pytest.raises(UserError, match="there is no run called"):
            ask(name)


def test_two_runs_never_share_a_folder(tmp_path: Path, a_record: Records) -> None:
    store = RunStore(tmp_path)
    store.publish(a_record(), None, None, ())
    with pytest.raises(FileExistsError):
        store.publish(a_record(seed=1), None, None, ())
    assert store.record(a_record().id).seed == 0


KILLED = """
import os, signal, sys
from pathlib import Path
from quantlab.contracts.runs import RunRecord
from quantlab.runs import RunStore

def killed(folder):
    (folder / "model.json").write_text("{}")
    os.kill(os.getpid(), signal.SIGKILL)

RunStore(Path(sys.argv[1])).publish(RunRecord.model_validate_json(sys.argv[2]), None, None, (), killed)
"""


def test_a_process_killed_while_it_writes_publishes_nothing(tmp_path: Path, a_record: Records) -> None:
    record = a_record()
    done = subprocess.run([sys.executable, "-c", KILLED, str(tmp_path), record.model_dump_json()], check=False)
    assert done.returncode == -signal.SIGKILL
    assert [path.name for path in tmp_path.iterdir()] == [".partial"]
    store = RunStore(tmp_path)
    assert list(store.records()) == []
    assert store.publish(record, None, None, (), keep) == next(store.records())
    assert list((tmp_path / ".partial").iterdir()) == []


def test_blocks_come_back_as_they_were(tmp_path: Path, small_panel: Panel) -> None:
    whole = said(small_panel)
    curves = {"loss": (0.5, 0.25)}
    details = {"epochs": 2, "order": "(1, 0, 1)"}
    report = FitReport(parameters=7, details=details, curves=curves, precision="float32", deterministic=False)
    blocks = [StoredBlock(whole, report, 1.5), StoredBlock(replace(whole, mean=None, quantiles=None), report, 2.5)]
    store = RunStore(tmp_path)
    with store.unfinished("9f3a1c2e" + "0" * 56) as pending:
        assert pending.blocks({"tables": "one"}) == []
        for block in blocks:
            pending.add(block)
    with store.unfinished("9f3a1c2e" + "0" * 56) as pending:
        again = pending.blocks({"tables": "one"})
    assert len(again) == 2
    for one, two in zip(blocks, again, strict=True):
        same(one.forecast, two.forecast)
        assert (one.report, one.seconds) == (two.report, two.seconds)


def test_blocks_made_with_something_else_are_thrown_away(tmp_path: Path, small_panel: Panel) -> None:
    store, name = RunStore(tmp_path), "9f3a1c2e" + "0" * 56
    with store.unfinished(name) as pending:
        pending.blocks({"tables": "one"})
        pending.add(StoredBlock(said(small_panel), FitReport(parameters=0), 1.0))
    with store.unfinished(name) as pending:
        assert pending.blocks({"tables": "two"}) == []
    with store.unfinished(name) as pending:
        assert pending.blocks({"tables": "one"}) == []


def test_a_block_that_was_being_written_does_not_count(tmp_path: Path, small_panel: Panel) -> None:
    store, name = RunStore(tmp_path), "9f3a1c2e" + "0" * 56
    with store.unfinished(name) as pending:
        pending.blocks({})
        pending.add(StoredBlock(said(small_panel), FitReport(parameters=0), 1.0))
    folder = tmp_path / ".partial/9f3a1c2e"
    (folder / "block-0001.npz.new").write_bytes((folder / "block-0000.npz").read_bytes()[:100])
    with store.unfinished(name) as pending:
        assert len(pending.blocks({})) == 1
        pending.add(StoredBlock(said(small_panel), FitReport(parameters=0), 1.0))
        assert len(pending.blocks({})) == 2


def test_a_finished_run_leaves_no_blocks_and_a_failed_one_keeps_them(
    tmp_path: Path, small_panel: Panel, a_record: Records
) -> None:
    store = RunStore(tmp_path)
    with store.unfinished(a_record().fingerprint) as pending:
        pending.blocks({})
        pending.add(StoredBlock(said(small_panel), FitReport(parameters=0), 1.0))
        store.publish(a_record(state="failed", error="it broke"), None, None, ())
        assert len(pending.blocks({})) == 1
        store.publish(a_record(id="20261228T101600Z-9f3a1c2e"), None, None, ())
    assert list((tmp_path / ".partial").iterdir()) == []


def test_two_runs_with_the_same_settings_never_share_a_name(tmp_path: Path, a_record: Records) -> None:
    store = RunStore(tmp_path)
    fingerprint = a_record().fingerprint
    names: list[str] = []
    for _ in range(2):
        name, moment = store.start(fingerprint)
        assert name == f"{moment:%Y%m%dT%H%M%SZ}-{fingerprint[:8]}"
        store.publish(a_record(id=name, started_at=moment), None, None, [])
        names.append(name)
    assert names[0] < names[1]
