"""The short study with three methods registered: one that works, one that believes too much, and the reference."""

import shutil
from pathlib import Path

import pytest

from quantlab import postprocess
from quantlab.config import Protocol, Settings, read
from quantlab.contracts.tables import MemoryTables
from quantlab.experiments import run_all
from quantlab.registry.enrol import register
from quantlab.registry.promotion import move
from quantlab.registry.store import Registry
from quantlab.runs import RunStore
from quantlab.workspace import Workspace

REHEARSAL = Path(__file__).parent / "rehearsal"
MONITORING = Path(__file__).parents[2] / "configs/monitoring"
STEPS = [*postprocess.__path__, str(REHEARSAL / "steps")]


@pytest.fixture(autouse=True)
def rehearsal_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The step that stands for the ones of `quantlab.postprocess`."""
    monkeypatch.setattr(postprocess, "__path__", STEPS)


@pytest.fixture(scope="session")
def rehearsal(tmp_path_factory: pytest.TempPathFactory, years: MemoryTables) -> Workspace:
    """B ends on 2014-10-31 and the sealed period starts on 2016-07-01: in between, the models are in service."""
    folder = tmp_path_factory.mktemp("rehearsal")
    configs = shutil.copytree(REHEARSAL / "configs", folder / "configs")
    shutil.copytree(MONITORING, configs / "monitoring")
    settings = Settings(
        configs=configs,
        data=folder / "data",
        runs=folder / "runs",
        registry=folder / "registry",
        results=folder / "results",
        weights=folder / "weights",
    )
    space = Workspace(settings, read(configs / "protocol.toml", Protocol), years, RunStore(settings.runs))
    run_all(space, space.experiment("reference.log_har"), "B")
    return space


@pytest.fixture(scope="session")
def shelf(rehearsal: Workspace) -> Registry:
    """`volatility 1` works and is the champion, `volatility 2` is 30 % short. Only to read."""
    registry = Registry(rehearsal.settings.registry)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(postprocess, "__path__", STEPS)
        for method, name in (
            ("steady", "volatility"),
            ("narrow", "volatility"),
            ("reference.log_har", "reference.log_har"),
        ):
            register(rehearsal, registry, rehearsal.method(method), "B", name, "me")
        for name in registry.names():
            move(registry, rehearsal, name, "champion", 1, "the first one", "me")
    return registry


@pytest.fixture
def registry(tmp_path: Path, shelf: Registry) -> Registry:
    """A copy of it, for whoever changes something."""
    return Registry(shutil.copytree(shelf.folder, tmp_path / "registry"))
