"""What every command opens: settings, protocol, tables and the runs that are already there."""

import json
import shutil
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from quantlab import demo, workspace
from quantlab.assemble import assemble, delayed
from quantlab.config import DataConfig, digest
from quantlab.contracts.components import PlaceboSpec
from quantlab.contracts.models import Component
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Method, Permit, Plan, Study
from quantlab.contracts.tables import MemoryTables
from quantlab.errors import ConfigError, UserError
from quantlab.experiments import run_all
from quantlab.methods import average
from quantlab.workspace import MissingRunError, Workspace

DEMO = Path(demo.__file__).parent


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(DEMO))
    monkeypatch.setenv("QUANTLAB_RUNS", str(tmp_path / "mine"))
    return tmp_path


def test_it_opens_what_the_environment_says(environment: Path) -> None:
    space = Workspace.open()
    assert space.protocol.market == "SPX"
    assert space.tables.version == "synthetic-0"
    assert space.runs.folder == environment / "mine"
    assert space.results == Path("results")


def test_newer_data_do_not_touch_the_protocol(environment: Path) -> None:
    space = Workspace.open(data_version="3")
    assert space.tables.version == "synthetic-3"
    assert space.protocol.data_version == "0"


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("QUANTLAB_THREADS", "many", "^QUANTLAB_THREADS: Input should be a valid integer"),
        ("QUANTLAB_DEVICE", "tpu", "^QUANTLAB_DEVICE: Input should be 'cpu' or 'cuda'$"),
        ("QUANTLAB_CONFIGS", "nowhere", "nowhere/protocol.toml: No such file"),
    ],
)
def test_a_wrong_environment_is_explained(
    environment: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=message):
        Workspace.open()


def test_the_version_of_the_invented_market_is_a_number(environment: Path) -> None:
    with pytest.raises(UserError, match="'newest' is not the seed of an invented market"):
        Workspace.open(data_version="newest")


def test_models_know_the_machine_and_only_weights_that_are_there(space: Workspace) -> None:
    assert (space.runtime.device, space.runtime.threads, space.runtime.weights) == ("cpu", 1, None)
    space.settings.weights.mkdir()
    assert space.runtime.weights == space.settings.weights


def test_a_method_is_a_file_or_an_experiment_on_its_own(space: Workspace) -> None:
    assert space.method("reference.average").parts == ("reference.ewma", "reference.log_har")
    alone = space.method("reference.log_har")
    assert alone == Method(id="reference.log_har", parts=("reference.log_har",), part_steps=(Component(name="level"),))
    with pytest.raises(UserError, match=r"'nothing' is neither a method nor an experiment; .*reference\.average"):
        space.method("nothing")
    with pytest.raises(UserError, match="is not a name"):
        space.method("../x")


def test_searches_and_studies_are_read_by_their_name(study: Callable[..., Workspace], tmp_path: Path) -> None:
    configs = shutil.copytree(DEMO, tmp_path / "configs")
    (configs / "studies").mkdir()
    (configs / "studies/first.toml").write_text(
        'id = "first"\nwindow = "B"\nreference = "reference.log_har"\nmethods = ["reference.average"]\n'
    )
    space = study(configs=configs)
    assert space.study("first") == Study(
        id="first", window="B", reference="reference.log_har", methods=("reference.average",)
    )
    assert space.search("reference.log_har").trials == 2


def test_the_permit_is_the_last_opening(space: Workspace) -> None:
    assert space.permit() is None
    with pytest.raises(UserError, match="there is no plan"):
        space.plan()
    plan = Plan(
        protocol_sha256=digest(space.protocol),
        data_version="0",
        experiments={},
        weights={},
        methods=(),
        studies=(),
        contrasts=(),
    )
    space.results.mkdir()
    (space.results / "plan.json").write_text(plan.model_dump_json())
    assert space.plan() == plan
    for reason in ("first", "a fault in the code"):
        permit = Permit(
            plan_sha256=digest(plan),
            commit="0" * 40,
            experiments={},
            first=date(2015, 1, 2),
            last=date(2016, 12, 30),
            opened_at=datetime(2026, 12, 28, tzinfo=UTC),
            reason=reason,
        )
        with (space.results / "openings.jsonl").open("a") as lines:
            lines.write(permit.model_dump_json() + "\n")
        found = space.permit()
        assert found is not None
        assert found.reason == reason


def test_a_panel_goes_from_the_first_day_of_its_span_to_the_last(space: Workspace) -> None:
    panel = space.panel("B")
    assert (panel.sessions[0], panel.sessions[-1]) == (np.datetime64("2010-01-04"), np.datetime64("2014-12-31"))
    assert panel.features == {}
    assert space.panel("test", last=date(2015, 3, 4)).sessions[-1] == np.datetime64("2015-03-04")


def test_the_substitute_replaces_what_would_arrive_late_and_spares_other_runs(
    space: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_all(space, space.experiment("reference.ewma"), "A")
    seen: list[tuple[Panel, int]] = []

    def blank(panel: Panel, seed: int) -> Panel:
        seen.append((panel, seed))
        return assemble(space.tables, date(2010, 1, 4), date(2012, 12, 31), "SPX")

    def load(package: str, name: str, kind: type) -> PlaceboSpec:
        assert (package, name, kind) == ("quantlab.placebos", "market.blank", PlaceboSpec)
        return PlaceboSpec(blank)

    monkeypatch.setattr(workspace, "load", load)
    data = DataConfig(
        features=("market.momentum",), delay=2, placebo="market.blank", stacked={"base": ("reference.ewma",)}
    )
    panel = space.panel("A", data, seed=5)
    whole = assemble(space.tables, date(2010, 1, 4), date(2012, 12, 31), "SPX", ["market.momentum"])
    ((given, seed),) = seen
    assert seed == 5
    np.testing.assert_array_equal(
        given.features["market.momentum.21"], delayed(whole, 2).features["market.momentum.21"]
    )
    assert set(panel.features) == {f"forecast.base.variance_{h}" for h in (1, 5, 21)}


def test_what_another_run_said_covers_the_years_before(space: Workspace) -> None:
    """The network that corrects a model learns from its forecasts of `stack` before it speaks in `B`."""
    for span in ("stack", "B"):
        run_all(space, space.experiment("reference.ewma"), span)
    panel = space.panel("B", DataConfig(stacked={"base": ("reference.ewma",)}))
    known = np.isfinite(panel.features["forecast.base.variance_5"][:, panel.market])
    first = panel.sessions[known][0]
    assert first == np.datetime64("2012-01-03")
    assert known[panel.sessions >= first].all()


def test_a_missing_run_says_the_order_that_makes_it(space: Workspace) -> None:
    with pytest.raises(MissingRunError, match=r"quantlab run reference\.ewma --span stack"):
        space.panel("B", DataConfig(stacked={"base": ("reference.ewma",)}))
    method = Method(id="one", parts=("reference.ewma",))
    with pytest.raises(MissingRunError, match=r"quantlab run reference\.ewma --span B"):
        space.forecast(method, "B", space.panel("B"))


def test_an_experiment_cannot_feed_itself(study: Callable[..., Workspace], tmp_path: Path) -> None:
    configs = shutil.copytree(DEMO, tmp_path / "configs")
    text = (configs / "experiments/neural/gru_on_log_har.toml").read_text()
    for one, other in (("one", "two"), ("two", "one")):
        changed = text.replace("neural.gru_on_log_har", one).replace("reference.log_har", other)
        (configs / f"experiments/{one}.toml").write_text(changed)
    space = study(configs=configs)
    with pytest.raises(ConfigError, match="'one' feeds itself"):
        space.stored(space.experiment("one"), "B")


def test_a_method_averages_its_seeds_and_then_its_parts(space: Workspace) -> None:
    spoken = [run_all(space, space.experiment(name), "B") for name in ("reference.log_har", "neural.gru")]
    assert [len(records) for records in spoken] == [1, 2]
    panel = space.panel("B")
    said = space.forecast(Method(id="both", parts=("reference.log_har", "neural.gru")), "B", panel)
    parts = [average([space.runs.forecast(record.id, panel) for record in records]) for records in spoken]
    assert said.variance is not None
    np.testing.assert_array_equal(said.variance, average(parts).variance)
    assert panel.sessions[said.origins[0]] == np.datetime64("2013-01-02")


def test_a_changed_experiment_has_no_run_until_it_is_run_again(space: Workspace, tmp_path: Path) -> None:
    configs = shutil.copytree(DEMO, tmp_path / "configs")
    run_all(space, space.experiment("reference.ewma"), "A")
    assert len(space.stored(space.experiment("reference.ewma"), "A")) == 1
    file = configs / "experiments/reference/ewma.toml"
    file.write_text(
        file.read_text().replace('name = "reference.ewma"', 'name = "reference.ewma"\nparams = { decay = 0.9 }')
    )
    other = Workspace(space.settings.model_copy(update={"configs": configs}), space.protocol, space.tables, space.runs)
    with pytest.raises(MissingRunError):
        other.stored(other.experiment("reference.ewma"), "A")


def test_the_openings_are_lines_of_json(space: Workspace) -> None:
    space.results.mkdir()
    (space.results / "openings.jsonl").write_text(json.dumps({"plan_sha256": "x"}) + "\n")
    with pytest.raises(ConfigError, match=r"openings\.jsonl"):
        space.permit()


def test_newer_tables_make_a_run_missing_only_if_it_read_them(
    study: Callable[..., Workspace], years: MemoryTables
) -> None:
    space = study()
    run_all(space, space.experiment("reference.ewma"), "A")
    versions = dict(years.versions)

    class Later:
        """The same tables under other digests, as another release would give them."""

        version = "later"

        def __init__(self, **changed: str) -> None:
            self.versions = {table: changed.get(table.name, digest) for table, digest in versions.items()}
            self.scan = years.scan

    experiment = space.experiment("reference.ewma")
    assert len(study(tables=Later(MACRO_OBSERVATION="new")).stored(experiment, "A")) == 1
    with pytest.raises(MissingRunError):
        study(tables=Later(DAILY_BAR="new")).stored(experiment, "A")
