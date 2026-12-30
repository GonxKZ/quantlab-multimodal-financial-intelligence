"""What several tests share: the invented market, the short study on it, and a record to start from."""

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from quantlab import demo
from quantlab.assemble import assemble
from quantlab.config import Protocol, Settings, read
from quantlab.contracts.models import ModelCard
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Hardware, RunRecord
from quantlab.contracts.tables import MemoryTables, TableReader
from quantlab.runs import RunStore
from quantlab.synthetic import invent
from quantlab.workspace import Workspace

DEMO = Path(demo.__file__).parent


@pytest.fixture(scope="session")
def market() -> MemoryTables:
    return invent(date(2014, 1, 2), date(2016, 12, 30)).tables


@pytest.fixture(scope="session")
def small_panel(market: MemoryTables) -> Panel:
    return assemble(market, date(2014, 1, 2), date(2016, 12, 30), "SPX")


@pytest.fixture(scope="session")
def years() -> MemoryTables:
    """The market of the short protocol, from 2010 to 2016."""
    return invent(date(2010, 1, 4), date(2016, 12, 30)).tables


type Study = Callable[..., Workspace]


def short_study(folder: Path, tables: TableReader, configs: Path = DEMO) -> Workspace:
    settings = Settings(
        configs=configs,
        data=folder / "data",
        runs=folder / "runs",
        registry=folder / "registry",
        weights=folder / "weights",
        results=folder / "results",
    )
    return Workspace(settings, read(configs / "protocol.toml", Protocol), tables, RunStore(settings.runs))


@pytest.fixture
def space(tmp_path: Path, years: MemoryTables) -> Workspace:
    """The short study with nothing done yet."""
    return short_study(tmp_path, years)


@pytest.fixture
def study(tmp_path: Path, years: MemoryTables) -> Study:
    """The same with other tables or other files: `study(tables=…)`, `study(configs=…)`."""

    def build(tables: TableReader = years, configs: Path = DEMO) -> Workspace:
        return short_study(tmp_path, tables, configs)

    return build


@pytest.fixture
def a_record() -> Callable[..., RunRecord]:
    """Build a record from what one test cares about."""

    def build(**changes: Any) -> RunRecord:
        values: dict[str, Any] = {
            "id": "20261228T101500Z-9f3a1c2e",
            "experiment": "reference.ewma",
            "hypothesis": None,
            "state": "finished",
            "started_at": datetime(2026, 12, 28, 10, 15, tzinfo=UTC),
            "seconds": 1.0,
            "commit": None,
            "clean_tree": False,
            "command": ("quantlab", "run"),
            "config": {},
            "protocol_sha256": "0" * 64,
            "lock_sha256": None,
            "fingerprint": "9f3a1c2e" + "0" * 56,
            "code": "0" * 64,
            "inputs": (),
            "span": "B",
            "data_version": "synthetic-0",
            "tables": {"daily_bar": "one", "asset_symbol": "two"},
            "truth": "0" * 64,
            "card": ModelCard(name="ewma", family="reference", summary="An average"),
            "parameters": 0,
            "seed": 0,
            "precision": "float64",
            "deterministic": True,
            "first_origin": date(2016, 1, 4),
            "last_origin": date(2016, 12, 30),
            "hardware": Hardware(
                cpu="a", threads=1, gpu=None, driver=None, versions={}, peak_ram_mib=1, peak_gpu_mib=None
            ),
            "fits": (),
            "metrics": {},
            "artifacts": (),
            "permit_sha256": None,
            "error": None,
        }
        return RunRecord.model_validate(values | changes)

    return build
