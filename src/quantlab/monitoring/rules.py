"""The thresholds of `configs/monitoring/thresholds.toml`."""

from datetime import date
from pathlib import Path

from pydantic import Field

from quantlab.config import read
from quantlab.contracts.models import Strict


class Arrival(Strict):
    sessions: int = Field(ge=1)  # how many it looks at, the origin included
    known_gaps: tuple[date, ...] = ()  # somebody looked at them and there is nothing to be done


class Calibration(Strict):
    patience: int = Field(ge=1)  # sessions until a false alarm, on average and at least


class Performance(Strict):
    reference: str  # a model of the registry
    sessions: int = Field(ge=1)


class Drift(Strict):
    recent: int = Field(ge=20)  # with less than two for each of its ten bins, it only measures the noise
    before: int = Field(ge=20)


class Rules(Strict):
    arrival: Arrival
    calibration: Calibration
    performance: Performance
    drift: Drift


def rules(configs: Path) -> Rules:
    return read(configs / "monitoring/thresholds.toml", Rules)
