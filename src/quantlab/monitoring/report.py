"""What a watch leaves written: `report.json`, `signals.csv` with a number per line and `signals.svg` to look at."""

import time
from datetime import date
from pathlib import Path
from typing import Final, Literal

import matplotlib as mpl
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure

from quantlab.contracts.models import Strict
from quantlab.contracts.tables import TableReader
from quantlab.monitoring.arrival import Fault, faults
from quantlab.monitoring.drift import Shift, limit
from quantlab.monitoring.rules import Rules
from quantlab.monitoring.simulation import Delay, table
from quantlab.monitoring.watch import Alarm, Standing, Watched, look, threshold
from quantlab.registry.loaded import Loaded
from quantlab.registry.made import Made, made
from quantlab.sessions import between
from quantlab.workspace import Workspace

INK, QUIET, HAIR = "#191919", "#666666", "#e2e2e2"
SERIES: Final = ("#257de0", "#f47230", "#00b894")  # told apart by who does not see every colour
BAD: Final = "#dc3c3d"


class Report(Strict):
    schema_version: Literal[1] = 1
    model: str
    version: int
    reference: str
    reference_version: int
    data_version: str
    first: date  # first forecast that counts
    last: date  # what is known at this close
    rules: Rules
    threshold: int  # of the detector of each horizon
    faults: tuple[Fault, ...]  # of the prices, from `first` on
    alarms: tuple[Alarm, ...]
    standings: tuple[Standing, ...]  # at the last close, from the last alarm on
    psi_limit: float
    moved: tuple[Shift, ...]
    delays: tuple[Delay, ...]  # how long these thresholds take when something breaks
    made: Made


def watch(
    space: Workspace, loaded: Loaded, reference: Loaded, rules: Rules, first: date, last: date
) -> tuple[Report, Watched]:
    """Look at a version from the forecasts of `first` to the close of `last`."""
    clock = time.perf_counter()
    broken = arrived(space.tables, loaded.card.protocol.market, rules, first, last)
    watched = look(loaded, reference, rules, first, last)
    limits = threshold(rules, watched.horizons)
    waits = table(watched.horizons, limits)
    report = Report(
        model=loaded.card.name,
        version=loaded.card.version,
        reference=reference.card.name,
        reference_version=reference.card.version,
        data_version=space.tables.version,
        first=first,
        last=last,
        rules=rules,
        threshold=limits,
        faults=broken,
        alarms=watched.alarms,
        standings=watched.standings,
        psi_limit=limit(rules.drift),
        moved=watched.moved,
        delays=waits,
        made=made(space.runtime, clock),
    )
    return report, watched


def arrived(tables: TableReader, market: str, rules: Rules, first: date, last: date) -> tuple[Fault, ...]:
    """The faults of every price between two dates, and not only of the last ones."""
    days, _ = between(first, last)
    return faults(tables, market, last, rules.arrival.model_copy(update={"sessions": len(days)}))


def write(folder: Path, report: Report, watched: Watched) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(report.model_dump_json(indent=1) + "\n", encoding="utf-8")
    signals(watched).write_csv(folder / "signals.csv", float_precision=6)
    draw(folder / "signals.svg", report, watched)


def signals(watched: Watched) -> pl.DataFrame:
    """Columns `session`, `signal`, `name` and `value`: the detectors, the daily losses and the index of each month."""
    days = pl.Series("session", watched.sessions)
    frames = [
        pl.DataFrame({"session": days, "signal": signal, "name": str(horizon), "value": values[:, h]})
        for signal, values in (("detector", watched.detector), ("qlike_over_reference", watched.lost))
        for h, horizon in enumerate(watched.horizons)
    ]
    rows = [(day, "psi", shift.name, shift.psi) for day, found in watched.monthly for shift in found]
    frames.append(pl.DataFrame(rows, schema=frames[0].schema, orient="row"))
    return pl.concat(frames).filter(pl.col("value").is_not_nan())


def draw(file: Path, report: Report, watched: Watched) -> None:
    """The four signals over the same dates."""
    with mpl.rc_context({"font.size": 9, "svg.hashsalt": "quantlab", "font.family": "DejaVu Sans"}):
        figure = Figure(figsize=(9, 8.2), layout="constrained", facecolor="white")
        arrival, calibration, performance, drift = figure.subplots(4, 1, sharex=True, height_ratios=[0.25, 2, 1.5, 1.2])
        days = watched.sessions.astype("datetime64[D]")
        _arrival(arrival, report)
        named = ", ".join(str(horizon) for horizon in watched.horizons)
        rung = f"{len(report.alarms)} alarm{'' if len(report.alarms) == 1 else 's'}" if report.alarms else "no alarm"
        first = f", the first one on {report.alarms[0].session}" if report.alarms else ""
        _dress(calibration, f"Calibration: detectors of the forecasts at {named} sessions, {rung}{first}")
        calibration.set_yscale("log")
        for h, horizon in enumerate(watched.horizons):
            line = {"color": SERIES[h % 3], "linewidth": 1.6, "solid_capstyle": "round"}
            calibration.plot(days, np.maximum(watched.detector[:, h], 0.5), label=f"{horizon} ahead", **line)
            performance.plot(days, np.nancumsum(watched.lost[:, h]), **line)
        _limit(calibration, report.threshold, f"alarm at {report.threshold}")
        for alarm in report.alarms:
            standing = next(each for each in alarm.standings if each.horizon == alarm.horizon)
            calibration.plot(
                [np.datetime64(alarm.session)], [standing.detector], "o", color=BAD, markersize=6, mec="white", zorder=5
            )
        calibration.legend(loc="upper left", ncols=3, frameon=False, labelcolor=INK)
        _dress(
            performance, f"Performance: QLIKE minus the one of {report.reference}, added up. Above zero, it does worse"
        )
        performance.axhline(0, color=QUIET, linewidth=0.8)
        _dress(drift, "Drift: how much two months look like the two years before (PSI). It explains and gives no alarm")
        drift.set_yscale("log")
        for name, color in (("return", INK), ("variance", "#9c9c9c")):
            points = [(day, shift.psi) for day, found in watched.monthly for shift in found if shift.name == name]
            if points:
                when, values = zip(*points, strict=True)
                drift.plot(when, np.maximum(values, 0.01), color=color, linewidth=1.6, marker="o", markersize=3)
                drift.annotate(name, (when[-1], max(values[-1], 0.01)), (5, 0), textcoords="offset points", color=INK)
        _limit(drift, report.psi_limit, f"1 out of 20 by chance: {report.psi_limit:.2f}")
        locator = AutoDateLocator()
        drift.xaxis.set_major_locator(locator)
        drift.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        figure.suptitle(
            f"{report.model} {report.version}, {report.first} to {report.last}, data {report.data_version}",
            x=0.01,
            ha="left",
            color=INK,
        )
        figure.savefig(file, metadata={"Date": None, "Creator": None})


def _arrival(axes: Axes, report: Report) -> None:
    days = sorted({day for fault in report.faults for day in fault.days})
    _dress(axes, f"Arrival: {f'{len(days)} sessions with a fault' if days else 'every session came whole'}")
    axes.set_yticks([])
    axes.set_ylim(0, 1)
    axes.grid(visible=False)
    axes.vlines([np.datetime64(day) for day in days], 0, 1, color=BAD, linewidth=1.6)


def _dress(axes: Axes, title: str) -> None:
    axes.set_title(title, loc="left", fontsize=9, color=INK)
    axes.tick_params(colors=QUIET, length=0)
    axes.grid(visible=True, axis="y", color=HAIR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(HAIR)


def _limit(axes: Axes, value: float, name: str) -> None:
    axes.axhline(value, color=QUIET, linewidth=1.2, dashes=(5, 3))
    axes.annotate(
        name,
        (1, value),
        (0, 3),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        ha="right",
        color=QUIET,
    )
