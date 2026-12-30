"""What a step of each network costs on this machine, and how far apart two fits with the same seed end.

    python -m quantlab.training.cost results/neural/cost.json
    python -m quantlab.training.cost results/neural/twice.json --twice

The market is invented, with the size of the one of the study, and the loop is the one of every experiment. The networks
take turns, because what else the machine is doing changes from one minute to the next.
"""

import argparse
import gc
import json
import os
import shlex
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from quantlab import discovery, models, provenance, sessions
from quantlab.contracts.models import FitReport, FitWindow, Runtime, Strict
from quantlab.contracts.panel import HORIZONS, AssetKind, Compact, Panel
from quantlab.rolling import smooth
from quantlab.training._tensors import card, compile_whole
from quantlab.training.forecaster import Lesson, NeuralForecaster
from quantlab.training.interfaces import TrainingParams

SLOW = 16  # variables that move once a month, for the networks whose experiment reads some
ASKED: Mapping[str, Mapping[str, object]] = {"neural.tft": {"slow": {"macro": ["macro."]}}}


def invented(length: int = 2520, assets: int = 346, places: int = 145) -> Panel:
    """Each asset has a level of variance of its own and moves around it. Every day has `places` members."""
    rng, shape = np.random.default_rng(0), (length, assets)
    days, closes = sessions.between(date(2005, 1, 3), date(2018, 12, 31))
    expected = 2e-4 * np.exp(smooth(rng.normal(rng.normal(0, 0.5, assets), 2, shape), 0.95))
    place = np.arange(assets) - np.arange(length)[:, None] * (assets - places + 1) // length
    monthly = np.repeat(rng.normal(size=(length // 21 + 1, SLOW)), 21, axis=0)[:length]
    names = tuple(f"A{n:03d}" for n in range(assets))
    return Panel(
        sessions=days[:length],
        closes=closes[:length],
        assets=names,
        symbols=names,
        kinds=(AssetKind.STOCK,) * assets,
        market=0,
        rank=np.where((place >= 0) & (place < places), place + 1, 0).astype(np.int16),
        variance=expected * rng.chisquare(5, shape) / 5,
        returns=np.sqrt(expected) * rng.normal(size=shape),
        overnight=np.zeros(shape),
        dollar_volume=np.ones(shape),
        quality=np.zeros(shape, np.uint16),
        features={f"macro.{k}": np.broadcast_to(monthly[:, [k]], shape).astype(np.float32) for k in range(SLOW)},
        documents={},
        version="invented",
    )


def built(name: str, runtime: Runtime, training: Mapping[str, object]) -> NeuralForecaster[Strict]:
    return cast(
        "NeuralForecaster[Strict]", models.get(name).build({"training": training, **ASKED.get(name, {})}, runtime)
    )


@dataclass(frozen=True, slots=True)
class Epochs:
    """Two in a row of a new network, in milliseconds per step."""

    first: float  # with all that a new network has to prepare, its compilation included
    second: float
    parameters: int
    mib: int | None  # the most memory of the card, with the panel in it


def epochs(
    name: str, panel: Panel, runtime: Runtime, training: Mapping[str, object], *, compiled: bool = False
) -> Epochs:
    if runtime.device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = built(name, runtime, {**training, "epochs": 1})
    lesson = model.prepare(panel, FitWindow(0, len(panel.sessions) - 1))
    if compiled:
        compile_whole(model.network)
    (first, _), (second, report) = _timed(model, lesson), _timed(model, lesson)
    return Epochs(first, second, report.parameters or 0, card()[1] if runtime.device == "cuda" else None)


def _timed(model: NeuralForecaster[Strict], lesson: Lesson) -> tuple[float, FitReport]:
    """The loop reads the losses of each epoch, so it does not end before the card does."""
    start = time.perf_counter()
    report = model.learn(lesson)
    return 1000 * (time.perf_counter() - start) / len(report.curves["gradient"]), report


def twice(name: str, panel: Panel, runtime: Runtime, training: Mapping[str, object]) -> dict[str, float]:
    """Two whole fits with the same seed: distance between what they say of the last year, and between their weights."""
    last = len(panel.sessions) - 1
    origins = np.arange(max(last - 251, 0), last + 1)
    seconds, said, weights = list[float](), list[Compact](), list[dict[str, torch.Tensor]]()
    for _ in range(2):
        model = built(name, runtime, training)
        start = time.perf_counter()
        model.fit(panel, FitWindow(0, last), HORIZONS, seed=0)
        seconds.append(time.perf_counter() - start)
        variance = cast("Compact", model.predict(panel, origins).variance)
        said.append(np.log(variance[panel.members[origins] & np.isfinite(variance).all(-1)]))
        weights.append(model.parts.state_dict())
    apart = np.abs(said[0] - said[1])
    return {
        "seconds": statistics.mean(seconds),
        "log_variance_rms": float(np.sqrt((apart**2).mean())),
        "log_variance_max": float(apart.max()),
        "weight_max": max(float((weights[0][key] - weights[1][key]).abs().max()) for key in weights[0]),
    }


def busy() -> dict[str, float]:
    """Load of the machine and median speed of its processor, which is who launches the operations of the card."""
    cores = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")
    speeds = [int(file.read_text()) / 1000 for file in cores]
    return {"load": os.getloadavg()[0], "mhz": statistics.median(speeds) if speeds else float("nan")}


def measure(
    names: Sequence[str],
    panel: Panel,
    runtime: Runtime,
    training: Mapping[str, object],
    *,
    turns: int = 3,
    compiled: bool = False,
) -> dict[str, Any]:
    """Milliseconds of a step and memory of each network, and how busy the machine was around each turn."""
    done, machine = {name: list[Epochs]() for name in names}, [busy()]
    for _ in range(turns):
        for name, measured in done.items():
            measured.append(epochs(name, panel, runtime, training, compiled=compiled))
        machine.append(busy())
    batch = training.get("batch", TrainingParams().batch)
    return {
        f"{name.removeprefix('neural.')} {batch}": {
            "fastest": min(each.second for each in measured),
            "median": statistics.median(each.second for each in measured),
            "first": [each.first for each in measured],
            "mib": measured[-1].mib,
            "parameters": measured[-1].parameters,
        }
        for name, measured in done.items()
    } | {"machine": machine}


def main(arguments: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(prog="python -m quantlab.training.cost", description="Cost of each network here")
    parser.add_argument("output", type=Path)
    parser.add_argument("names", nargs="*", help="`neural.gru` and the like; all of them when there is none")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--compiled", action="store_true", help="with `torch.compile`, to see whether it is worth it")
    parser.add_argument("--twice", action="store_true", help="fit each network twice with the same seed and compare")
    asked = parser.parse_args(arguments)
    names = asked.names or [f"neural.{name}" for name in discovery.names("quantlab.models.neural")]
    start, code, machine = time.perf_counter(), provenance.checkout(), busy()
    runtime, panel = Runtime(device="cuda" if torch.cuda.is_available() else "cpu"), invented()
    if asked.twice:
        found: dict[str, Any] = {name: twice(name, panel, runtime, {}) for name in names}
        found["machine"] = [machine, busy()]
    else:
        found = measure(names, panel, runtime, {}, turns=asked.turns, compiled=asked.compiled)
    made = {
        "command": shlex.join(["python", "-m", "quantlab.training.cost", *arguments]),
        "commit": code.commit,
        "clean": code.clean,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": time.perf_counter() - start,
        "hardware": provenance.hardware(runtime).model_dump(mode="json"),
    }
    asked.output.parent.mkdir(parents=True, exist_ok=True)
    asked.output.write_text(json.dumps({"made": made} | found, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
