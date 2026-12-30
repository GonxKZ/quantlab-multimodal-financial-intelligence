"""What a network reads of a panel: which numbers, with which scale, and at which pairs of origin and asset."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from quantlab import sessions
from quantlab.contracts.models import FitWindow, Strict
from quantlab.contracts.panel import HORIZONS, Compact, Days, Mask, Panel, Rows
from quantlab.errors import ConfigError
from quantlab.rolling import smooth
from quantlab.training._tensors import chunks, tensor
from quantlab.training.interfaces import OWN, STEPS, Batch, NeuralParams, Sizes

FAR = 8.0  # deviations; a larger number adds nothing and can break a fit
WEEK = 5


class Scale(Strict):
    """Of one number over the members of the fit window. The usual one is of a number that nobody saw: always zero."""

    mean: float = 0.0
    deviation: float = 1.0
    low: float = 0.0  # extremes that it reached, in deviations; a later value beyond them counts as the nearest one
    high: float = 0.0


class Reading(Strict):
    """What a fit decided to read, in the order of the inputs of the network. It is stored next to the weights."""

    channels: tuple[str, ...]
    slow: dict[str, tuple[str, ...]]
    scales: dict[str, Scale]

    @classmethod
    def of(cls, panel: Panel, window: FitWindow, params: NeuralParams[Any]) -> Self:
        """Only observed values of who was in the universe count: neither a gap nor a later company moves a scale."""
        channels = OWN + _starting(panel, params.channels)
        slow = {modality: _starting(panel, prefixes) for modality, prefixes in params.slow.items()}
        inside = slice(window.first, window.last + 1)
        members = panel.members[inside]
        names = dict.fromkeys((*channels, *(name for group in slow.values() for name in group)))
        scales = {name: _scale(panel.features[name][inside][members]) for name in names}
        return cls(channels=channels, slow=slow, scales=scales)

    def sizes(self, length: int) -> Sizes:
        slow = {modality: len(names) for modality, names in self.slow.items()}
        return Sizes(length=length, channels=len(self.channels), calendar=WEEK + 2, slow=slow)

    def load(self, panel: Panel, path: Compact, context: int, device: torch.device) -> "Inputs":
        """The whole panel on the device, where a batch is only a list of positions."""

        def stack(names: Sequence[str]) -> Tensor:
            out = np.empty((*panel.variance.shape, len(names)), np.float32)
            for place, name in enumerate(names):
                if name not in panel.features:
                    raise ConfigError(f"the network was fitted with '{name}', and this panel does not have it")
                out[..., place] = _scaled(panel.features[name], self.scales[name], own=name in OWN)
            return tensor(out, device)

        return Inputs(
            history=stack(self.channels),
            offset=tensor(np.where(np.isfinite(path), path, 0).astype(np.float32), device),
            calendar=tensor(timetable(panel.sessions), device),
            slow={modality: stack(names) for modality, names in self.slow.items()},
            back=torch.arange(context - 1, -1, -1, device=device),
        )


@dataclass(frozen=True, slots=True)
class Places:
    """S sections of W assets each, one origin per section. A window on its own is a section of one."""

    rows: Tensor  # [S]
    columns: Tensor  # [S, W]
    present: Tensor  # [S, W] whom the others may read
    known: Tensor  # [S, W] with an outcome

    @classmethod
    def at(cls, rows: Rows, columns: Rows, present: Mask, known: Mask, device: torch.device) -> Self:
        here = rows[:, None], columns
        return cls(
            tensor(rows, device), tensor(columns, device), tensor(present[here], device), tensor(known[here], device)
        )

    def size(self, pairs: int) -> int:
        """Whole sections that make about that many pairs."""
        return max(pairs // self.columns.shape[1], 1)

    def take(self, which: Tensor | slice) -> "Places":
        return Places(self.rows[which], self.columns[which], self.present[which], self.known[which])

    def spread(self, pairs: int) -> "Places":
        """At most about that many pairs, evenly over the dates."""
        return self.take(slice(None, None, max(-(-len(self.rows) // self.size(pairs)), 1)))

    def split(self, pairs: int) -> Iterator["Places"]:
        parts = (chunks(values, self.size(pairs)) for values in (self.rows, self.columns, self.present, self.known))
        return (Places(*part) for part in zip(*parts, strict=True))


@dataclass(frozen=True, slots=True)
class Inputs:
    """A panel on the device of the network, with the scale of the fit."""

    history: Tensor  # [T, N, C]
    offset: Tensor  # [T, N, 1 or 21]
    calendar: Tensor  # [T, 21, 7]
    slow: Mapping[str, Tensor]  # [T, N, F]
    back: Tensor  # [L] how many sessions ago, oldest first

    def batch(self, at: Places, *, sections: bool) -> Batch:
        width = at.columns.shape[1]
        rows, columns = at.rows[:, None].expand(-1, width).reshape(-1), at.columns.reshape(-1)
        return Batch(
            history=self.history[rows[:, None] - self.back, columns[:, None]],
            present=at.present.reshape(-1),
            offset=self.offset[rows, columns].expand(-1, STEPS),
            calendar=self.calendar[rows],
            slow={modality: values[rows, columns] for modality, values in self.slow.items()},
            assets_per_origin=width if sections else None,
        )


def arrange(there: Mask, *, sections: bool) -> tuple[Rows, Rows]:
    """Origins [S] and assets [S, W] of the marked pairs. Every section is as wide as the largest one, with filler."""
    if not sections:
        rows, columns = np.nonzero(there)
        return rows, columns[:, None]
    rows = np.flatnonzero(there.any(1))
    width = int(there.sum(1).max(initial=1))
    return rows, np.argsort(~there[rows], 1, kind="stable")[:, :width]


def hold_out(known: Mask) -> tuple[Mask, Mask]:
    """The last tenth of the origins judges. The ones just before teach nothing: their outcomes reach into it."""
    origins = np.flatnonzero(known.any(1))
    start = origins[-max(len(origins) // 10, 1)] if len(origins) else 0
    row = np.arange(len(known))[:, None]
    return known & (row + STEPS <= start), known & (row >= start)


def daily_path(variance: NDArray[np.floating]) -> Compact:
    """[..., 21] log of the daily variance inside a forecast over 1, 5 and 21 sessions, [..., 3].

    It is constant between two horizons, and its sums give the three numbers back. Models that predict each horizon on
    their own can contradict themselves and leave nothing for the days in between: those days get at least a tenth of
    the average day, and the sums then come out larger.
    """
    edges = np.concatenate([np.zeros_like(variance[..., :1]), variance], -1)
    lengths = np.array([later - earlier for earlier, later in pairwise((0, *HORIZONS))], np.int64)
    least = 0.1 * variance / np.asarray(HORIZONS)
    daily = np.maximum(np.diff(edges, axis=-1) / lengths, least)
    with np.errstate(divide="ignore"):
        return np.repeat(np.log(daily), lengths, -1).astype(np.float32)


def with_own(panel: Panel) -> Panel:
    """The same panel with the three channels of every network: the average variance of each asset, how far the last
    session was from it, and the return in its units."""
    level = np.log(np.maximum(smooth(panel.variance, 0.94), 1e-10))
    surprise = np.log(np.maximum(panel.variance, 1e-10)) - level
    standard = panel.returns / np.exp(level / 2)
    values = (level, np.clip(surprise, -FAR, FAR), np.clip(standard, -FAR, FAR))
    own = {name: value.astype(np.float32) for name, value in zip(OWN, values, strict=True)}
    return replace(panel, features={**panel.features, **own})


def corrected(panel: Panel, offset: str) -> Compact:
    """[T, N, 1 or 21] what a network corrects: its own average, or what another model said at each close."""
    if offset == "ewma":
        return panel.features["level"][..., None]
    names = [f"forecast.{offset}.variance_{h}" for h in HORIZONS]
    if missing := [name for name in names if name not in panel.features]:
        raise ConfigError(f"the network corrects '{offset}', and the panel does not have {', '.join(missing)}")
    return daily_path(np.stack([panel.features[name] for name in names], -1))


def timetable(days: Days) -> Compact:
    """[T, 21, 7] the sessions announced at each close: the five weekdays, half session and last one of its quarter."""
    ahead = sessions.expected(days, STEPS + 1)
    weekday = (ahead.astype(np.int64) + 3) % 7  # the first of January of 1970 was a Thursday
    quarter = ahead.astype("datetime64[M]").astype(np.int64) // 3
    marks = [weekday[:, :-1] == day for day in range(WEEK)]
    marks += [sessions.half(ahead[:, :-1]), quarter[:, :-1] != quarter[:, 1:]]
    return np.stack(marks, -1).astype(np.float32)


def _starting(panel: Panel, prefixes: Sequence[str]) -> tuple[str, ...]:
    """Names of features. One prefix without any would train without what was asked for, and nobody would know."""
    found = {prefix: sorted(name for name in panel.features if name.startswith(prefix)) for prefix in prefixes}
    if empty := [prefix for prefix, names in found.items() if not names]:
        raise ConfigError(f"no feature of the panel starts with {', '.join(empty)}")
    return tuple(dict.fromkeys(name for names in found.values() for name in names))


def _scale(values: Compact) -> Scale:
    seen = values[np.isfinite(values)]
    if not len(seen):
        return Scale()
    mean, deviation = float(seen.mean(dtype=np.float64)), float(seen.std(dtype=np.float64)) + 1e-6
    low, high = (
        float(np.clip((edge - mean) / deviation, -FAR, FAR)) for edge in (float(seen.min()), float(seen.max()))
    )
    return Scale(mean=mean, deviation=deviation, low=low, high=high)


def _scaled(values: Compact, scale: Scale, *, own: bool) -> Compact:
    """A gap reads as an average day. The three own channels are already bounded, and the recipe was measured so."""
    scaled = (values - np.float64(scale.mean)) / scale.deviation
    return np.nan_to_num(scaled if own else np.clip(scaled, scale.low, scale.high)).astype(np.float32)
