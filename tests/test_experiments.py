"""Run, go on after a cut, do not repeat what is done, and leave the sealed period closed."""

import errno
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch

from quantlab import demo, provenance
from quantlab.config import ExperimentConfig, Protocol, digest
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import HORIZONS, future_variance
from quantlab.contracts.runs import Permit, Plan, RunRecord, SpanName
from quantlab.contracts.tables import MemoryTables, Table
from quantlab.errors import ConfigError, UserError
from quantlab.evaluation.losses import qlike
from quantlab.experiments import run, run_all, search, settings_digest
from quantlab.models.reference.log_har import LogHar
from quantlab.sessions import instant
from quantlab.training.interfaces import TrainingParams
from quantlab.walkforward import SealedPeriodError
from quantlab.workspace import Workspace

DEMO = Path(demo.__file__).parent
LATER = instant(np.datetime64("2030-01-01"))

type Study = Callable[..., Workspace]


def changed(experiment: ExperimentConfig, **changes: Any) -> ExperimentConfig:
    return ExperimentConfig.model_validate(experiment.model_dump() | changes)


def everything(space: Workspace) -> set[str]:
    folder = space.runs.folder
    return {file.relative_to(folder).as_posix() for file in folder.rglob("*")} if folder.exists() else set()


def content(record: RunRecord) -> dict[str, str]:
    return {artifact.path: artifact.sha256 for artifact in record.artifacts}


def test_a_run_writes_down_all_that_it_was_made_with(space: Workspace) -> None:
    experiment = space.experiment("reference.log_har")
    before = datetime.now(UTC)
    record = run(space, experiment, "A", 0)
    stored = json.loads((space.runs.folder / record.id / "run.json").read_text())
    assert stored.keys() == RunRecord.model_fields.keys()
    assert record == space.runs.record(record.id)
    assert record.id == f"{record.started_at:%Y%m%dT%H%M%SZ}-{record.fingerprint[:8]}"
    assert (record.experiment, record.hypothesis) == ("reference.log_har", experiment.hypothesis)
    assert (record.state, record.error, record.permit_sha256, record.inputs) == ("finished", None, None, ())
    assert before <= record.started_at.replace(microsecond=999_999)
    assert 0 < record.seconds < (datetime.now(UTC) - before).total_seconds() + 1
    assert record.config["model"] == {
        "name": "reference.log_har",
        "params": {"averages": [1, 5, 22], "floor_quantile": 0.01, "least_rows": 250},
    }
    checkout = provenance.checkout()
    assert (record.commit, record.lock_sha256) == (checkout.commit, checkout.lock_sha256)
    assert record.command[0]
    assert record.protocol_sha256 == digest(space.protocol)
    assert len(record.code) == 64
    assert (record.span, record.seed, record.data_version) == ("A", 0, "synthetic-0")
    assert record.tables == {name: space.tables.versions[Table(name)] for name in record.tables}
    assert set(record.tables) == {"asset_symbol", "corporate_action", "daily_bar", "universe_member"}
    assert len(space.panel("A").assets) == 10
    assert record.card.name == "log_har"
    assert record.parameters == 10 * 3 * 5  # assets, horizons, and three averages with a constant and a variance
    assert (record.precision, record.deterministic) == ("float64", True)
    assert (record.first_origin, record.last_origin) == (date(2012, 1, 3), date(2012, 12, 31))
    assert record.hardware.versions["numpy"] == np.__version__
    assert content(record).keys() == {"curves.parquet", "forecasts.parquet", "model/model.json", "model/model.npz"}
    first = record.fits[0]
    assert (first["fit_from"], first["fit_to"]) == ("2010-01-04", "2012-01-03")
    assert (first["origins_from"], first["origins_to"], first["parameters"]) == ("2012-01-03", "2012-04-02", 150)
    assert record.fits[-1]["origins_to"] == "2012-12-31"
    assert all(isinstance(fit["seconds"], float) and fit["seconds"] > 0 for fit in record.fits)
    assert list((space.runs.folder / ".partial").iterdir()) == []


def test_the_quick_scores_are_the_mean_loss_over_the_scored_rows(space: Workspace) -> None:
    record = run(space, space.experiment("reference.log_har"), "A", 0)
    panel = space.panel("A")
    said = space.runs.forecast(record.id, panel)
    assert said.variance is not None
    inside = space.protocol.scored_rows(panel, "A")[said.origins]
    assert record.metrics.keys() == {"qlike_1", "qlike_5", "qlike_21"}
    for h, horizon in enumerate(HORIZONS):
        loss = qlike(future_variance(panel, horizon).value[said.origins], said.variance[..., h])[inside]
        assert record.metrics[f"qlike_{horizon}"] == pytest.approx(np.nanmean(loss))


def test_a_span_that_nobody_scores_has_no_scores(space: Workspace) -> None:
    assert run(space, space.experiment("reference.ewma"), "stack", 0).metrics == {}


def test_what_is_done_is_not_repeated(space: Workspace, tmp_path: Path) -> None:
    experiment = space.experiment("reference.ewma")
    record = run(space, experiment, "A", 0)
    before = everything(space)
    assert run(space, experiment, "A", 0) == record
    assert run(space, changed(experiment, id="another", hypothesis="It will win"), "A", 0) == record
    assert everything(space) == before
    different = changed(experiment, model={"name": "reference.ewma", "params": {"decay": 0.9}})
    assert run(space, different, "A", 0).id != record.id
    assert len(list(space.runs.records())) == 2


def moved(protocol: Protocol, span: SpanName, **dates: date) -> Protocol:
    spans = protocol.spans | {span: protocol.spans[span].model_copy(update=dates)}
    return protocol.model_copy(update={"spans": spans})


def test_a_date_or_a_default_that_changes_makes_another_run(space: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab.models.reference import ewma  # noqa: PLC0415 - the next lines change it

    experiment = space.experiment("reference.ewma")
    record = run(space, experiment, "A", 0)
    later = Workspace(space.settings, moved(space.protocol, "A", first=date(2012, 1, 4)), space.tables, space.runs)
    assert run(later, experiment, "A", 0).id != record.id

    class Params(ewma.Params):
        decay: float = 0.9

    monkeypatch.setattr(ewma, "SPEC", ewma.ModelSpec(ewma.SPEC.card, Params, ewma.Ewma, ewma.read, Params()))
    assert run(space, experiment, "A", 0).id != record.id
    assert len(list(space.runs.records())) == 3


def corrected(tables: MemoryTables, table: Table, column: str) -> MemoryTables:
    frames = {name: tables.scan(name, LATER).collect() for name in tables.versions}
    return MemoryTables(frames | {table: frames[table].with_columns(pl.col(column) * 1.01)}, tables.version)


def test_only_a_table_that_the_run_read_makes_it_run_again(study: Study, years: MemoryTables) -> None:
    space = study()
    plain, macro = space.experiment("reference.ewma"), space.experiment("reference.ewma")
    macro = changed(macro, data={"features": ["macro.release"]})
    records = [run(space, experiment, "A", 0) for experiment in (plain, macro)]
    assert records[1].tables.keys() - records[0].tables.keys() == {"macro_observation"}
    other = study(tables=corrected(years, Table.MACRO_OBSERVATION, "value"))
    assert run(other, plain, "A", 0) == records[0]
    assert run(other, macro, "A", 0).id != records[1].id
    prices = study(tables=corrected(years, Table.DAILY_BAR, "volume"))
    assert run(prices, plain, "A", 0).id != records[0].id


def test_asked_again_it_gives_the_same_numbers(space: Workspace) -> None:
    experiment = space.experiment("reference.log_har")
    one, two = run(space, experiment, "A", 0), run(space, experiment, "A", 0, again=True)
    assert one.id != two.id
    assert content(one) == content(two)
    assert run(space, experiment, "A", 0) == two


def test_code_that_changed_brings_a_warning_and_not_a_new_run(
    space: Workspace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    experiment = space.experiment("reference.ewma")
    record = run(space, experiment, "A", 0)
    assert run(space, experiment, "A", 0) == record
    assert not [entry for entry in caplog.records if entry.levelno >= logging.WARNING]

    def other_code(*roots: str) -> str:
        return "1" * 64

    monkeypatch.setattr(provenance, "code", other_code)
    assert run(space, experiment, "A", 0) == record
    assert f"{record.id} was made with other code" in caplog.text


CUT = """
import os, signal, sys
from quantlab import runs
from quantlab.cli import main

add = runs.Unfinished.add

def last(self, block):
    add(self, block)
    os.kill(os.getpid(), signal.SIGKILL)

runs.Unfinished.add = last
main(sys.argv[1:])
"""


def order(space: Workspace, *arguments: str, script: str = "from quantlab.cli import main; main()") -> int:
    """`quantlab …` in a process of its own, with the folders of `space`."""
    places = {f"QUANTLAB_{name.upper()}": str(getattr(space.settings, name)) for name in ("configs", "runs", "results")}
    command = [sys.executable, "-c", script, *arguments]
    return subprocess.run(command, env=os.environ | places, check=False).returncode


def test_a_run_that_was_killed_goes_on_and_ends_with_the_same_numbers(
    study: Study, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = study()
    experiment = space.experiment("reference.log_har")
    for blocks in (1, 2):
        assert order(space, "run", "reference.log_har", "--span", "A", script=CUT) == -signal.SIGKILL
        assert len(list(space.runs.folder.glob(".partial/*/block-*.npz"))) == blocks
        assert list(space.runs.records()) == []
    fits: list[int] = []
    fit = LogHar.fit

    def counted(self: LogHar, *arguments: Any) -> Any:
        fits.append(1)
        return fit(self, *arguments)

    monkeypatch.setattr(LogHar, "fit", counted)
    resumed = run(space, experiment, "A", 0)
    assert len(fits) == 2  # the walk has four blocks
    whole = run(
        Workspace(space.settings, space.protocol, space.tables, type(space.runs)(tmp_path / "other")),
        experiment,
        "A",
        0,
    )
    assert len(fits) == 6
    assert content(resumed) == content(whole)
    assert [{**fit, "seconds": 0} for fit in resumed.fits] == [{**fit, "seconds": 0} for fit in whole.fits]
    assert resumed.metrics == whole.metrics


def test_blocks_made_with_other_tables_are_not_used(study: Study, years: MemoryTables) -> None:
    space = study()
    assert order(space, "run", "reference.log_har", "--span", "A", script=CUT) == -signal.SIGKILL
    other = study(tables=corrected(years, Table.DAILY_BAR, "open"))
    record = run(other, other.experiment("reference.log_har"), "A", 0)
    again = run(other, other.experiment("reference.log_har"), "A", 0, again=True)
    assert content(record) == content(again)


@pytest.mark.parametrize(("raised", "state"), [(ValueError, "failed"), (KeyboardInterrupt, "interrupted")])
def test_a_run_that_does_not_end_leaves_its_reason_and_its_blocks(
    space: Workspace, monkeypatch: pytest.MonkeyPatch, raised: type[BaseException], state: str
) -> None:
    fits: list[int] = []
    fit = LogHar.fit

    def third_time(self: LogHar, *arguments: Any) -> Any:
        fits.append(1)
        if len(fits) == 3:
            raise raised("the third fit broke")
        return fit(self, *arguments)

    monkeypatch.setattr(LogHar, "fit", third_time)
    experiment = space.experiment("reference.log_har")
    with pytest.raises(raised, match="the third fit broke"):
        run(space, experiment, "A", 0)
    (record,) = space.runs.records()
    assert (record.state, record.error) == (state, f"{raised.__name__}: the third fit broke")
    assert (len(record.fits), record.metrics) == (2, {})
    assert content(record).keys() == {"curves.parquet"}
    (key,) = space.runs.folder.glob(".partial/*/key.json")
    made_with = json.loads(key.read_text())
    assert made_with == {"fingerprint": record.fingerprint, "tables": record.tables, "inputs": [], "code": record.code}
    done = run(space, experiment, "A", 0)
    assert (done.state, len(done.fits), len(fits)) == ("finished", 4, 5)


def test_a_model_that_cannot_be_saved_is_a_failed_run_and_loses_no_block(
    space: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits: list[int] = []
    fit, save = LogHar.fit, LogHar.save

    def counted(self: LogHar, *arguments: Any) -> Any:
        fits.append(1)
        return fit(self, *arguments)

    def full(self: LogHar, folder: Path) -> None:
        save(self, folder)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(LogHar, "fit", counted)
    monkeypatch.setattr(LogHar, "save", full)
    experiment = space.experiment("reference.log_har")
    with pytest.raises(OSError, match="No space left"):
        run(space, experiment, "A", 0)
    (record,) = space.runs.records()
    assert (record.state, len(record.fits), record.metrics) == ("failed", 4, {})
    assert record.error == "OSError: [Errno 28] No space left on device"
    assert content(record).keys() == {"curves.parquet"}
    monkeypatch.setattr(LogHar, "save", save)
    done = run(space, experiment, "A", 0)
    assert (done.state, len(done.fits)) == ("finished", 4)
    assert len(fits) == 4 + 1  # only the last block is walked again, because its model is the one that is kept
    whole = run(space, experiment, "A", 0, again=True)
    assert content(done) == content(whole)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"data": {"features": ["market.nothing"]}}, "market.nothing"),
        ({"refit": {"window": "expanding", "every": 63, "least": 5000}}, "5000 sessions are needed"),
    ],
    ids=["a feature that nobody has", "too little history"],
)
def test_a_run_that_cannot_start_is_also_a_failed_run(space: Workspace, changes: dict[str, Any], reason: str) -> None:
    with pytest.raises(UserError, match=reason):
        run(space, changed(space.experiment("reference.ewma"), **changes), "A", 0)
    (record,) = space.runs.records()
    assert (record.state, record.fits) == ("failed", ())
    assert record.error is not None
    assert reason in record.error


def test_a_cut_while_the_blocks_are_deleted_leaves_the_run_finished(
    space: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    delete, experiment = shutil.rmtree, space.experiment("reference.log_har")

    def cut(folder: Path, *, ignore_errors: bool) -> None:
        if (folder / "block-0000.npz").exists():
            (folder / "block-0000.npz").unlink()
            raise KeyboardInterrupt
        delete(folder, ignore_errors=ignore_errors)

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "rmtree", cut)
        with pytest.raises(KeyboardInterrupt):
            run(space, experiment, "A", 0)
    (record,) = space.runs.records()
    assert record.state == "finished"
    assert run(space, experiment, "A", 0) == record
    # the blocks that are left lack the first one: nobody may go on from them
    assert content(run(space, experiment, "A", 0, again=True)) == content(record)
    assert list((space.runs.folder / ".partial").iterdir()) == []


def test_notes_that_cannot_be_written_are_a_failed_run_too(space: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    fit = LogHar.fit

    def careless(self: LogHar, *arguments: Any) -> Any:
        return replace(fit(self, *arguments), details={"window": np.arange(2)})

    monkeypatch.setattr(LogHar, "fit", careless)
    with pytest.raises(TypeError, match="ndarray is not JSON serializable"):
        run(space, space.experiment("reference.log_har"), "A", 0)
    (record,) = space.runs.records()
    assert (record.state, record.error) == ("failed", "TypeError: Object of type ndarray is not JSON serializable")


def test_settings_that_the_model_does_not_know_never_start(space: Workspace) -> None:
    experiment = changed(space.experiment("reference.ewma"), model={"name": "reference.ewma", "params": {"dcay": 1}})
    with pytest.raises(ConfigError, match=r"reference\.ewma.*\n?.*dcay"):
        run(space, experiment, "A", 0)
    assert everything(space) == set()


def test_what_is_not_a_number_does_not_spoil_a_long_run(space: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    fit = LogHar.fit

    def odd(self: LogHar, *arguments: Any) -> Any:
        return replace(fit(self, *arguments), details={"likelihood": float("nan"), "chosen": [1, float("inf")]})

    monkeypatch.setattr(LogHar, "fit", odd)
    record = run(space, space.experiment("reference.log_har"), "A", 0)
    assert record.fits[0]["details"] == {"likelihood": None, "chosen": [1, None]}


def test_a_network_writes_down_how_it_was_trained(space: Workspace) -> None:
    record, epochs = run(space, space.experiment("neural.gru"), "B", 1), 2
    written = ExperimentConfig.model_validate(record.config).model.params["training"]
    assert isinstance(written, dict)
    assert written.keys() == TrainingParams.model_fields.keys()  # optimiser, pace and loss, also what nobody changed
    assert written["epochs"] == epochs
    assert (record.seed, record.precision, record.deterministic) == (1, "float32", True)
    assert record.hardware.versions["torch"] == torch.__version__
    curves = space.runs.curves(record.id)
    for number, fit in enumerate(record.fits):
        assert isinstance(fit["details"], dict)
        assert {"windows", "steps"} <= fit["details"].keys()
        loss = curves.filter((pl.col("fit") == number) & (pl.col("name") == "loss"))
        assert loss["step"].to_list() == list(range(epochs))
    assert {"model/model.json", "model/model.safetensors"} <= content(record).keys()


def test_who_reads_another_run_waits_for_it_and_writes_down_which(space: Workspace) -> None:
    experiment = space.experiment("neural.gru_on_log_har")
    (record,) = run_all(space, experiment, "B")
    said = {(other.span, other.id) for other in space.runs.records("reference.log_har")}
    assert {span for span, _ in said} == {"stack", "B"}
    assert set(record.inputs) == {name for _, name in said}
    assert (record.precision, record.deterministic) == ("float32", True)
    assert "loss" in space.runs.curves(record.id)["name"]
    assert run(space, experiment, "B", 0) == record
    run(space, space.experiment("reference.log_har"), "B", 0, again=True)
    assert run(space, experiment, "B", 0).id != record.id


def test_a_search_walks_what_is_scored_or_the_whole_span(space: Workspace) -> None:
    config = space.search("reference.log_har")
    whole = search(space, config, "A")
    assert [record.experiment for record in whole] == ["reference.log_har-00", "reference.log_har-01"]
    assert {record.first_origin for record in whole} == {date(2012, 1, 3)}
    short = search(space, config.model_copy(update={"whole": False}), "A")
    assert {record.first_origin for record in short} == {date(2012, 7, 2)}
    assert search(space, config, "A") == whole
    with pytest.raises(UserError, match="nothing is scored in stack"):
        search(space, config, "stack")


def test_who_is_scored_in_one_window_starts_shortly_before_it(space: Workspace) -> None:
    experiment = changed(space.experiment("reference.ewma"), only="B")
    assert run(space, experiment, "B", 0).first_origin == date(2013, 1, 2)
    with pytest.raises(UserError, match="only scored in window 2, and A ends before"):
        run(space, changed(experiment, only="2"), "A", 0)


def test_the_digest_of_a_plan_is_of_the_settings_and_not_of_the_words(space: Workspace) -> None:
    experiment = space.experiment("reference.log_har")
    base = settings_digest(experiment)
    explicit = {"averages": [1, 5, 22], "floor_quantile": 0.01, "least_rows": 250}
    same = changed(experiment, hypothesis="x", seeds={"B": 1}, model={"name": "reference.log_har", "params": explicit})
    assert settings_digest(same) == base
    others = [
        changed(experiment, seeds={"test": 3}),
        changed(experiment, only="2"),
        changed(experiment, data={"features": ["market.momentum"]}),
        changed(experiment, refit={"window": "rolling", "every": 21}),
        changed(experiment, model={"name": "reference.log_har", "params": {"least_rows": 251}}),
    ]
    assert len({base, *map(settings_digest, others)}) == 6


def publish(
    space: Workspace, experiments: Mapping[str, str], allowed: Mapping[str, str] | None = None, **changes: Any
) -> None:
    """A plan and its opening, as `quantlab plan` will write them, unless the opening has a list of its own."""
    plan = Plan(
        protocol_sha256=digest(space.protocol),
        data_version=space.tables.version,
        experiments=dict(experiments),
        weights={},
        methods=(),
        studies=(),
        contrasts=(),
    )
    span = space.protocol.spans["test"]
    permit = Permit(
        plan_sha256=digest(plan),
        commit="0" * 40,
        experiments=plan.experiments if allowed is None else dict(allowed),
        first=span.first,
        last=span.last,
        opened_at=datetime.now(UTC),
        reason="a rehearsal",
    )
    space.results.mkdir(exist_ok=True)
    (space.results / "plan.json").write_text(plan.model_copy(update=changes).model_dump_json())
    (space.results / "openings.jsonl").write_text(permit.model_dump_json() + "\n")


def test_nobody_enters_the_test_period_without_a_permit(space: Workspace) -> None:
    experiment = space.experiment("reference.ewma")
    with pytest.raises(SealedPeriodError, match="nobody has opened"):
        run(space, experiment, "test", 0)
    assert everything(space) == set()


@pytest.mark.parametrize(
    ("planned", "after", "message"),
    [
        ({}, {}, r"'reference\.ewma' is not in the plan"),
        ({"reference.ewma": "0" * 64}, {}, r"the settings of 'reference\.ewma' changed after"),
        (None, {"alpha": 0.1}, "the plan changed after"),
        (None, {"data_version": "synthetic-1"}, "the plan and the data changed after"),
    ],
)
def test_the_permit_is_only_for_what_was_planned(
    space: Workspace, planned: dict[str, str] | None, after: dict[str, Any], message: str
) -> None:
    experiment = space.experiment("reference.ewma")
    publish(space, {experiment.id: settings_digest(experiment)} if planned is None else planned, **after)
    with pytest.raises(SealedPeriodError, match=message):
        run(space, experiment, "test", 0)
    assert everything(space) == set()


@pytest.mark.parametrize(
    ("planned", "message"),
    [
        ({}, r"'reference\.ewma' is not in the plan"),
        ({"reference.ewma": "0" * 64}, r"the list of experiments and the settings of 'reference\.ewma' changed after"),
        ({"reference.ewma": None, "another": "0" * 64}, "the list of experiments changed after"),
    ],
)
def test_a_permit_allows_nothing_that_its_plan_does_not_say(
    space: Workspace, planned: dict[str, str | None], message: str
) -> None:
    """The permit has the settings of today, and the plan that it names has none, or others, or one more."""
    experiment = space.experiment("reference.ewma")
    today = settings_digest(experiment)
    publish(space, {name: said or today for name, said in planned.items()}, allowed={experiment.id: today})
    with pytest.raises(SealedPeriodError, match=message):
        run(space, experiment, "test", 0)
    assert everything(space) == set()


def test_the_permit_is_for_some_dates(space: Workspace) -> None:
    experiment = space.experiment("reference.ewma")
    publish(space, {experiment.id: settings_digest(experiment)})
    file = space.results / "openings.jsonl"
    file.write_text(file.read_text().replace('"last":"2016-12-30"', '"last":"2015-12-31"'))
    with pytest.raises(SealedPeriodError, match="the dates changed after"):
        run(space, experiment, "test", 0)
    assert everything(space) == set()


def test_the_permit_ends_when_the_protocol_or_the_data_change(study: Study, years: MemoryTables) -> None:
    space = study()
    experiment = space.experiment("reference.ewma")
    publish(space, {experiment.id: settings_digest(experiment)})
    protocol = space.protocol.model_copy(update={"evaluated_rank": 3})
    with pytest.raises(SealedPeriodError, match="the protocol changed after"):
        run(Workspace(space.settings, protocol, space.tables, space.runs), experiment, "test", 0)
    frames = {table: years.scan(table, LATER).collect() for table in years.versions}
    with pytest.raises(SealedPeriodError, match="the data changed after"):
        run(study(tables=MemoryTables(frames, "synthetic-9")), experiment, "test", 0)
    assert everything(space) == set()


def test_with_its_permit_a_planned_run_speaks_and_nobody_scores_it(space: Workspace) -> None:
    experiment = space.experiment("reference.ewma")
    publish(space, {experiment.id: settings_digest(experiment)})
    record = run(space, experiment, "test", 0)
    permit = space.permit()
    assert permit is not None
    assert (record.metrics, record.permit_sha256) == ({}, permit.plan_sha256)
    assert (record.first_origin, record.last_origin) == (date(2015, 1, 2), date(2016, 12, 30))


def test_the_history_of_the_test_period_is_the_validation(space: Workspace) -> None:
    experiment = space.experiment("reference.ewma")
    publish(space, {experiment.id: settings_digest(experiment)})
    records = [run(space, experiment, span, 0) for span in ("B", "test")]
    method = space.method("reference.average").model_copy(update={"parts": ("reference.ewma",)})
    panel = space.panel("test")
    said = space.forecast(method, "test", panel)
    parts: list[Forecast] = [space.runs.forecast(record.id, panel) for record in records]
    np.testing.assert_array_equal(said.origins, np.concatenate([part.origins for part in parts]))
    assert (np.diff(said.origins) == 1).all()
    assert panel.sessions[said.origins[0]] == np.datetime64("2013-01-02")
    assert said.variance is not None
    assert parts[1].variance is not None
    np.testing.assert_array_equal(said.variance[-len(parts[1].origins) :], parts[1].variance)
