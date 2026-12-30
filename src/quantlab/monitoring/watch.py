"""The four signals of a version over some sessions, as somebody would have seen them close after close.

Only the calibration gives an alarm. The rest is there to understand it: whether the prices arrived whole, how much
the version gains or loses against the reference, and which variables have moved.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Final

import numpy as np

from quantlab.config import Protocol, Window
from quantlab.contracts.forecasts import LEVELS, Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Compact, Days, Mask, Matrix, Panel, Rows, future_return, future_variance
from quantlab.errors import UserError
from quantlab.evaluation.losses import qlike
from quantlab.monitoring.calibration import Detector, places
from quantlab.monitoring.drift import Shift, shifts
from quantlab.monitoring.rules import Rules
from quantlab.registry.loaded import Loaded, UnknownOriginError

LOW, HIGH = LEVELS.index(0.05), LEVELS.index(0.95)
SHOWN: Final = 5  # assets and variables that a message names


class Standing(Strict):
    """How one horizon goes at one close."""

    horizon: int
    detector: float
    outcomes: int  # closes that brought one, from the first origin that counts
    covered: float | None  # share of them inside the interval of 90 %
    lost: float | None  # QLIKE minus the one of the reference, mean of the last sessions: above zero, it does worse


class Alarm(Strict):
    session: date  # close at which it was given
    since: date  # first origin that it counts
    horizon: int
    fault: str
    standings: tuple[Standing, ...]
    assets: dict[str, float]  # the ones with the highest detectors of their own at that horizon
    moved: tuple[Shift, ...]


@dataclass(frozen=True, slots=True)
class Watched:
    sessions: Days  # [T]
    horizons: tuple[int, ...]  # [H]
    detector: Matrix  # [T, H] after each close
    lost: Matrix  # [T, H] of the origins whose outcome each close brought
    alarms: tuple[Alarm, ...]  # after each one, everything starts again with the forecasts of that same close
    standings: tuple[Standing, ...]  # at the last close
    moved: tuple[Shift, ...]
    monthly: tuple[tuple[date, tuple[Shift, ...]], ...]  # the return and the variance at the last close of each month


def threshold(rules: Rules, horizons: Sequence[int]) -> int:
    """With this one for each horizon, all together wait for as long as one alone with `patience`."""
    return rules.calibration.patience * len(horizons)


def look(loaded: Loaded, reference: Loaded, rules: Rules, first: date, last: date) -> Watched:
    """From the forecasts of `first` on, with what is known at the close of `last`."""
    panel, said = loaded.forecast(last)
    if said.quantiles is None:
        raise UserError(f"{loaded.card.name} {loaded.card.version} gives no quantiles: nobody can say how they do")
    start = int(np.searchsorted(panel.sessions, np.datetime64(first)))
    if start < said.origins[0]:
        raise UnknownOriginError(f"it says nothing before {panel.sessions[said.origins[0]]}")
    watched = scored(panel, loaded.card.protocol)
    fell = _fell(panel, said, watched, start)
    lost = _lost(panel, said, _placed(panel, said, *reference.forecast(last)), watched, start)
    length, horizons = len(panel.sessions) - start, said.horizons
    detector = np.zeros((length, len(horizons)))
    alarms: list[Alarm] = []
    since, running = 0, [Detector(horizon, len(panel.assets)) for horizon in horizons]

    def standing(now: int, h: int) -> Standing:
        seen = fell[h][since : max(now + 1 - horizons[h], since)]
        known = seen[seen >= 0]
        return Standing(
            horizon=horizons[h],
            detector=float(detector[now, h]),
            outcomes=int((seen >= 0).any(1).sum()),
            covered=_mean(((known > LOW) & (known <= HIGH)).astype(np.float64)),
            lost=_mean(lost[max(now + 1 - rules.performance.sessions, 0) : now + 1, h]),
        )

    for now in range(length):
        for h, horizon in enumerate(horizons):
            if (origin := now - horizon) >= since:
                running[h].see(fell[h][origin])
            detector[now, h] = running[h].value
        highest = int(detector[now].argmax())
        if detector[now, highest] >= threshold(rules, horizons):
            alone = running[highest].alone
            alarms.append(
                Alarm(
                    session=panel.sessions[start + now].item(),
                    since=panel.sessions[start + since].item(),
                    horizon=horizons[highest],
                    fault=running[highest].fault,
                    standings=tuple(standing(now, h) for h in range(len(horizons))),
                    assets={panel.symbols[n]: float(alone[n]) for n in np.argsort(-alone)[:SHOWN]},
                    moved=shifts(panel, watched, start + now, rules.drift),
                )
            )
            since, running = now, [Detector(horizon, len(panel.assets)) for horizon in horizons]
    return Watched(
        sessions=panel.sessions[start:],
        horizons=horizons,
        detector=detector,
        lost=lost,
        alarms=tuple(alarms),
        standings=tuple(standing(length - 1, h) for h in range(len(horizons))),
        moved=shifts(panel, watched, len(panel.sessions) - 1, rules.drift),
        monthly=_monthly(panel, watched, start, rules),
    )


def _monthly(panel: Panel, watched: Mask, start: int, rules: Rules) -> tuple[tuple[date, tuple[Shift, ...]], ...]:
    plain = replace(panel, features={})
    months = panel.sessions[start:].astype("datetime64[M]")
    ends = start + np.flatnonzero(np.append(months[1:] != months[:-1], True))
    return tuple((panel.sessions[row].item(), shifts(plain, watched, int(row), rules.drift)) for row in ends)


def scored(panel: Panel, protocol: Protocol) -> Mask:
    """[T, N] the assets that enter the scores of the study, on any date: nobody looked at the others before."""
    always = {"B": Window(first=date.min, last=date.max)}
    return protocol.model_copy(update={"scored": always}).scored_rows(panel, "B")


def _brought(panel: Panel, horizon: int) -> Mask:
    """[T, N] who has a price on the last session of the horizon of each origin.

    Whoever has none is left out: whether it came back or was gone for good is only known later.
    """
    found = np.zeros(panel.returns.shape, np.bool_)
    found[: len(found) - horizon] = np.isfinite(panel.returns[horizon:])
    return found


def _fell(panel: Panel, said: Forecast, watched: Mask, start: int) -> list[Rows]:
    """For each horizon, [T, N] the bin where the outcome of each origin fell; -1 while it is not known."""
    if said.quantiles is None:
        raise TypeError("only for a method with quantiles")
    quantiles = said.quantiles[np.searchsorted(said.origins, np.arange(start, len(panel.sessions)))]
    found: list[Rows] = []
    for h, horizon in enumerate(said.horizons):
        bins = places(future_return(panel, horizon).value[start:], quantiles[:, :, h])
        found.append(np.where((watched & _brought(panel, horizon))[start:], bins, -1))
    return found


def _placed(panel: Panel, said: Forecast, theirs: Panel, other: Forecast) -> Compact:
    """[O, N, H] the variance of the reference on the origins and the assets of the version."""
    if other.variance is None or other.horizons != said.horizons:
        raise UserError("the reference has to say the variance at the same horizons")
    rows = {day: row for row, day in enumerate(theirs.sessions[other.origins].tolist())}
    columns = {name: column for column, name in enumerate(theirs.assets)}
    row: Rows = np.asarray([rows.get(day, -1) for day in panel.sessions[said.origins].tolist()], np.int64)
    column: Rows = np.asarray([columns.get(name, -1) for name in panel.assets], np.int64)
    known = (row >= 0)[:, None, None] & (column >= 0)[None, :, None]
    return np.where(known, other.variance[row][:, column], np.nan).astype(np.float32)


def _lost(panel: Panel, said: Forecast, theirs: Compact, watched: Mask, start: int) -> Matrix:
    """[T, H] QLIKE minus the one of the reference, mean of the assets, at the close that brought the outcome."""
    length = len(panel.sessions) - start
    found = np.full((length, len(said.horizons)), np.nan)
    if said.variance is None:
        return found
    here = np.searchsorted(said.origins, np.arange(start, len(panel.sessions)))
    for h, horizon in enumerate(said.horizons):
        outcome = future_variance(panel, horizon).value[start:]
        more = qlike(outcome, said.variance[here][..., h]) - qlike(outcome, theirs[here][..., h])
        counted = (watched & _brought(panel, horizon))[start:] & np.isfinite(more)
        some = np.flatnonzero(counted.any(1))
        found[some + horizon, h] = np.where(counted, more, 0)[some].sum(1) / counted[some].sum(1)
    return found


def _mean(values: Matrix) -> float | None:
    known = values[np.isfinite(values)]
    return float(known.mean()) if len(known) else None
