"""Corrections applied to stored forecasts with outcomes already known at each origin, one module each."""

from typing import Any, cast

from quantlab.contracts.components import StepSpec
from quantlab.discovery import load


def get(name: str) -> StepSpec[Any]:
    return cast("StepSpec[Any]", load("quantlab.postprocess", name, StepSpec))
