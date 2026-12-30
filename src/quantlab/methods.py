"""What competes: experiments averaged, with the corrections applied to them. Everybody who needs one comes here."""

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from quantlab import postprocess
from quantlab.contracts.forecasts import FIELDS, Forecast, together
from quantlab.contracts.models import Component
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.runs import Method


def average(parts: Sequence[Forecast]) -> Forecast:
    """Mean of each quantity. An asset without a number in one part has none in the mean.

    The degrees of freedom are averaged through their inverse, where zero is the normal.
    """
    first = parts[0]
    if any(part.horizons != first.horizons or not np.array_equal(part.origins, first.origins) for part in parts):
        raise ValueError("only forecasts of the same origins and horizons can be averaged")

    def mean(name: str) -> Compact | None:
        values = together(parts, name)
        return None if values is None else np.mean(values, axis=0, dtype=np.float64).astype(np.float32)

    heavy = together(parts, "degrees")
    with np.errstate(divide="ignore"):
        degrees = None if heavy is None else (1 / np.mean([1 / d for d in heavy], axis=0)).astype(np.float32)
    return Forecast(
        origins=first.origins,
        horizons=first.horizons,
        cleanliness=np.sort(np.stack([part.cleanliness for part in parts]), axis=0)[-1],  # the worst of them
        variance=mean("variance"),
        mean=mean("mean"),
        degrees=degrees,
        quantiles=mean("quantiles"),
        shortfall=mean("shortfall"),
    )


def corrected(forecast: Forecast, steps: Sequence[Component], panel: Panel) -> Forecast:
    for step in steps:
        forecast = postprocess.get(step.name).build(step.params)(forecast, panel)
    return forecast


def combine(method: Method, panel: Panel, seeds_of: Callable[[str], Sequence[Forecast]]) -> Forecast:
    """`seeds_of` gives the forecasts of one experiment, one per seed, on the rows of `panel` and with their history.

    Each part is corrected with all of its history. Who is scored in one window starts later than the others, so the
    average begins where every part has spoken.
    """
    parts = [corrected(average(seeds_of(name)), method.part_steps, panel) for name in method.parts]
    first, last = max(part.origins[0] for part in parts), min(part.origins[-1] for part in parts)
    if first > last:
        raise ValueError(f"{method.id}: {', '.join(method.parts)} have no origin in common")
    return corrected(average([rows(part, first, last) for part in parts]), method.steps, panel)


def rows(forecast: Forecast, first: int, last: int) -> Forecast:
    """The same forecast without the origins outside `first` and `last`, both included."""
    keep = (forecast.origins >= first) & (forecast.origins <= last)
    cut = {name: values[keep] for name in FIELDS if (values := getattr(forecast, name)) is not None}
    return replace(forecast, origins=forecast.origins[keep], cleanliness=forecast.cleanliness[keep], **cut)
