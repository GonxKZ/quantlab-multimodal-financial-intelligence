"""The short study with three methods registered: one that works, one that believes too much, and the reference."""

import shutil
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Thread

import httpx
import polars as pl
import pytest
import uvicorn

from quantlab import postprocess
from quantlab.config import Protocol, Settings, read
from quantlab.contracts.tables import MemoryTables, Table, TableReader, visible
from quantlab.experiments import run_all
from quantlab.monitoring.rules import rules
from quantlab.registry.enrol import register
from quantlab.registry.promotion import move
from quantlab.registry.store import Registry
from quantlab.runs import RunStore
from quantlab.serving.app import create
from quantlab.serving.service import Service
from quantlab.serving.settings import Limits
from quantlab.workspace import Workspace

REHEARSAL = Path(__file__).parent / "rehearsal"
MONITORING = Path(__file__).parents[2] / "configs/monitoring"
STEPS = [*postprocess.__path__, str(REHEARSAL / "steps")]


@pytest.fixture(autouse=True)
def rehearsal_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The step that stands for the ones of `quantlab.postprocess`."""
    monkeypatch.setattr(postprocess, "__path__", STEPS)


def a_study(folder: Path, tables: MemoryTables, last: str) -> Workspace:
    configs = shutil.copytree(REHEARSAL / "configs", folder / "configs")
    shutil.copytree(MONITORING, configs / "monitoring")
    protocol = configs / "protocol.toml"
    protocol.write_text(protocol.read_text().replace("last = 2014-10-31", f"last = {last}"))
    settings = Settings(
        configs=configs,
        data=folder / "data",
        runs=folder / "runs",
        registry=folder / "registry",
        results=folder / "results",
        weights=folder / "weights",
    )
    space = Workspace(settings, read(protocol, Protocol), tables, RunStore(settings.runs))
    run_all(space, space.experiment("reference.log_har"), "B")
    return space


@pytest.fixture(scope="session")
def rehearsal(tmp_path_factory: pytest.TempPathFactory, years: MemoryTables) -> Workspace:
    """B ends on 2014-10-31 and the sealed period starts on 2016-07-01: in between, the models are in service."""
    return a_study(tmp_path_factory.mktemp("rehearsal"), years, "2014-10-31")


@pytest.fixture(scope="session")
def longer(tmp_path_factory: pytest.TempPathFactory, years: MemoryTables) -> Workspace:
    """The same study with seven weeks more, inside the block of its last fit: what the service has to say later."""
    return a_study(tmp_path_factory.mktemp("longer"), years, "2014-12-19")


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


class Prices:
    """The same tables with other prices, as somebody left them: nobody has looked inside."""

    def __init__(self, tables: TableReader, change: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
        self._tables = tables
        self._bars = change(tables.scan(Table.DAILY_BAR, datetime(2017, 1, 1, tzinfo=UTC)).collect()).lazy()

    @property
    def version(self) -> str:
        return "changed"

    @property
    def versions(self) -> Mapping[Table, str]:
        return self._tables.versions

    def scan(self, table: Table, known_by: datetime) -> pl.LazyFrame:
        return visible(table, self._bars, known_by) if table is Table.DAILY_BAR else self._tables.scan(table, known_by)


type Change = Callable[[pl.DataFrame], pl.DataFrame]
type Build = Callable[..., Service]
type Serve = Callable[..., AbstractContextManager[httpx.Client]]


@pytest.fixture
def build(rehearsal: Workspace, registry: Registry) -> Build:
    """A service over the copy of the registry: `build(prices=…)` breaks its tables and `build(wait=…)`, its limits."""

    def built(prices: Change | None = None, **changes: float) -> Service:
        space = replace(rehearsal, tables=Prices(rehearsal.tables, prices)) if prices else rehearsal
        return Service(space, registry, rules(rehearsal.settings.configs), Limits(**changes))

    return built


@pytest.fixture
def serve(build: Build) -> Serve:
    """The same on a port of this machine, with a client: `with serve(key="…") as client`."""

    @contextmanager
    def served(service: Service | None = None, key: str | None = None) -> Generator[httpx.Client]:
        app = create(service or build(), key, 4096)
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        until = time.monotonic() + 60
        while not server.started:
            assert thread.is_alive(), "the server did not start"
            assert time.monotonic() < until, "the server takes too long"
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=60) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join()

    return served
