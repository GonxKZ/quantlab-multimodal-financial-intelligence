"""Two copies of the short study: one that somebody registers, and one that goes on for seven weeks to compare with."""

import shutil
from pathlib import Path

import pytest

from quantlab import postprocess
from quantlab.config import Protocol, Settings, read
from quantlab.contracts.models import Component
from quantlab.contracts.runs import Method
from quantlab.contracts.tables import MemoryTables
from quantlab.experiments import run_all
from quantlab.registry.enrol import register
from quantlab.registry.store import Registry
from quantlab.runs import RunStore
from quantlab.workspace import Workspace

REHEARSAL = Path(__file__).parents[1] / "serving/rehearsal"
STEPS = [*postprocess.__path__, str(REHEARSAL / "steps")]

# a network that corrects a regression, as small as it can be: here it only matters what it reads
NETWORK = """
id = "neural.small"
data.stacked.base = ["reference.log_har"]
model.name = "neural.gru"
model.params.offset = "base"
model.params.network.width = 4
model.params.training = { context = 5, batch = 64, epoch_windows = 64, epochs = 1 }
refit = { window = "expanding", every = 504, least = 250 }
"""
MIXED = Method(id="mixed", parts=("reference.ewma", "neural.small"), steps=(Component(name="spread"),))


def a_study(folder: Path, tables: MemoryTables, last: str = "2014-10-31") -> Workspace:
    """The rehearsal with one network more, where B ends on `last` and nothing has been run."""
    configs = shutil.copytree(REHEARSAL / "configs", folder / "configs")
    (configs / "experiments/neural").mkdir()
    (configs / "experiments/neural/small.toml").write_text(NETWORK)
    protocol = configs / "protocol.toml"
    protocol.write_text(protocol.read_text().replace("last = 2014-10-31", f"last = {last}"))
    settings = Settings(
        configs=configs,
        runs=folder / "runs",
        registry=folder / "registry",
        results=folder / "results",
        weights=folder / "weights",
    )
    return Workspace(settings, read(protocol, Protocol), tables, RunStore(settings.runs))


def trained(space: Workspace) -> Workspace:
    for name in MIXED.parts:
        run_all(space, space.experiment(name), "B")
    return space


@pytest.fixture(autouse=True)
def rehearsal_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The step that stands for the ones of `quantlab.postprocess`."""
    monkeypatch.setattr(postprocess, "__path__", STEPS)


@pytest.fixture(scope="session")
def mixed() -> Method:
    return MIXED


@pytest.fixture(scope="session")
def short(tmp_path_factory: pytest.TempPathFactory, years: MemoryTables) -> Workspace:
    """B ends on 2014-10-31, in the middle of a block of each experiment."""
    return trained(a_study(tmp_path_factory.mktemp("short"), years))


@pytest.fixture(scope="session")
def longer(tmp_path_factory: pytest.TempPathFactory, years: MemoryTables) -> Workspace:
    """B ends on 2014-12-19, in those same blocks: its last fits are the ones of the short study."""
    return trained(a_study(tmp_path_factory.mktemp("longer"), years, "2014-12-19"))


@pytest.fixture
def fresh(tmp_path: Path, years: MemoryTables) -> Workspace:
    """The same study without a run, for whoever writes in it."""
    return a_study(tmp_path / "fresh", years)


@pytest.fixture(scope="session")
def filled(tmp_path_factory: pytest.TempPathFactory, short: Workspace) -> Registry:
    """The method of the short study as `volatility 1`, for whoever only reads."""
    registry = Registry(tmp_path_factory.mktemp("filled") / "registry")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(postprocess, "__path__", STEPS)
        assert register(short, registry, MIXED, "B", "volatility", "me") == 1
    return registry


@pytest.fixture
def registry(tmp_path: Path, filled: Registry) -> Registry:
    """A copy of it, for whoever changes something."""
    return Registry(shutil.copytree(filled.folder, tmp_path / "registry"))
