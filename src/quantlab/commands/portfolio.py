"""What is left of a forecast after paying the costs of trading on it. It is a report apart: it chooses no model."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl

from quantlab.contracts.components import Command
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Method, SpanName, WindowName
from quantlab.contracts.tables import OUTCOMES, Table, TableReader

if TYPE_CHECKING:
    from quantlab.portfolio.costs import Assumptions
    from quantlab.portfolio.report import Departure, Published
    from quantlab.workspace import Workspace

WINDOWS: Final[Mapping[SpanName, tuple[WindowName, ...]]] = {"A": ("A",), "B": ("B",), "test": ("1", "2")}
NEAR: Final = 31  # days between the last price and the notice that explains it, which may come before or after


def configure(parser: ArgumentParser) -> None:
    parser.add_argument("methods", nargs="+", metavar="method", help="a file under configs/methods, or an experiment")
    parser.add_argument("--span", required=True, choices=tuple(WINDOWS), help="what to go over; test is sealed")
    parser.add_argument("--assumptions", type=Path, help="costs and rules; if not, configs/portfolio/default.toml")
    parser.add_argument("--data-version", help="other tables than the ones of the protocol")


def run(arguments: Namespace) -> int:
    from quantlab.config import read
    from quantlab.portfolio.costs import Assumptions
    from quantlab.portfolio.text import text
    from quantlab.workspace import Workspace

    space = Workspace.open(data_version=arguments.data_version)
    assumptions = read(arguments.assumptions or space.settings.configs / "portfolio" / "default.toml", Assumptions)
    methods = [space.method(name) for name in dict.fromkeys(arguments.methods)]
    published = simulated(space, methods, arguments.span, assumptions)
    place = space.results / "portfolio" / f"{arguments.span}.json"
    place.parent.mkdir(parents=True, exist_ok=True)
    written = place.with_suffix(".new")
    written.write_text(published.model_dump_json(indent=1) + "\n", encoding="utf-8")
    written.replace(place)
    if space.protocol.reader == "synthetic":
        print("The market is invented: no price in it is real.")
    print(text(published.comparison))
    print(f"\nEvery case is in {place}")
    return 0


def simulated(space: "Workspace", methods: Sequence[Method], span: SpanName, assumptions: "Assumptions") -> "Published":
    """Every portfolio over the dates of a span that are scored."""
    import sys
    import time
    from datetime import UTC, datetime

    from quantlab import provenance
    from quantlab.config import digest
    from quantlab.portfolio.report import Published, compare
    from quantlab.walkforward import SealedPeriodError
    from quantlab.workspace import HISTORY

    started, clock, protocol = datetime.now(UTC), time.perf_counter(), space.protocol
    if span == "test" and space.permit() is None:
        raise SealedPeriodError(f"prices from {protocol.sealed_from} on wait for a plan that nobody has opened")
    windows = [protocol.scored[name] for name in WINDOWS[span]]
    panel = space.panel(span)
    comparison = compare(
        panel,
        {method.id: space.forecast(method, span, panel) for method in methods},
        np.any([protocol.scored_rows(panel, name) for name in WINDOWS[span]], axis=0),
        departures(panel, space.tables),
        assumptions,
        int(np.searchsorted(panel.sessions, np.datetime64(windows[0].first))),
        panel.locate(np.datetime64(windows[-1].last)),
    )
    made, parts = provenance.checkout(), dict.fromkeys(name for method in methods for name in method.parts)
    return Published(
        command=(Path(sys.argv[0]).name, *sys.argv[1:]),
        commit=made.commit,
        clean_tree=made.clean,
        lock_sha256=made.lock_sha256,
        started_at=started,
        seconds=time.perf_counter() - clock,
        hardware=provenance.hardware(space.runtime),
        protocol_sha256=digest(protocol),
        data_version=space.tables.version,
        tables={str(table): space.tables.versions[table] for table in (*OUTCOMES, Table.FILING_EVENT)},
        span=span,
        methods=tuple(methods),
        runs=tuple(
            record.id
            for part in map(space.experiment, parts)
            for before in (HISTORY[span] if part.only is None else (span,))
            for record in space.stored(part, before)
        ),
        comparison=comparison,
    )


def departures(panel: Panel, tables: TableReader) -> "tuple[Departure, ...]":
    """Who stopped trading before the last session, and why according to its notices to the SEC (form 8-K).

    Item 1.03 is a bankruptcy, and item 2.01 the end of a purchase. A company may change its symbol and go on: only the
    end of its last symbol counts.
    """
    from quantlab.portfolio.report import Departure
    from quantlab.sessions import instant

    known = instant(panel.closes[-1])
    symbols = tables.scan(Table.ASSET_SYMBOL, known).collect().sort("asset_id", "valid_from")
    last = symbols.group_by("asset_id", maintain_order=True).last()
    ended = last.filter(pl.col("valid_to").is_not_null() & pl.col("asset_id").is_in(panel.assets))
    notices: defaultdict[int, list[tuple[date, str]]] = defaultdict(list)
    told = tables.scan(Table.FILING_EVENT, known).filter(pl.col("item").is_in(["1.03", "2.01"]))
    for cik, day, item in told.select("cik", pl.col("available_at").dt.date(), "item").collect().iter_rows():
        notices[cik].append((day, item))
    found: list[Departure] = []
    for asset, cik in ended.select("asset_id", "cik").iter_rows():
        column = panel.assets.index(asset)
        priced = np.flatnonzero(np.isfinite(panel.dollar_volume[:, column]))
        if len(priced) == 0 or priced[-1] == len(panel.sessions) - 1:
            continue
        end = panel.sessions[priced[-1]].item()
        items = {item for day, item in notices[cik] if abs((day - end).days) <= NEAR}
        reason = "bankrupt" if "1.03" in items else "bought" if "2.01" in items else "unexplained"
        found.append(Departure(int(priced[-1]) + 1, column, reason))
    return tuple(found)


SPEC = Command("simulate portfolios that follow a forecast, with their costs", configure, run)
