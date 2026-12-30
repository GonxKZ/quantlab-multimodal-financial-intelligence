"""What the watch says of a version, close after close, against the same thing written with lists."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from quantlab.config import read
from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.panel import future_return, future_variance
from quantlab.evaluation.losses import qlike
from quantlab.monitoring.calibration import payoffs
from quantlab.monitoring.rules import Calibration, Rules
from quantlab.monitoring.watch import look, scored, threshold
from quantlab.registry.loaded import Loaded, UnknownOriginError, load
from quantlab.registry.store import Registry
from quantlab.walkforward import SealedPeriodError
from quantlab.workspace import Workspace

FIRST = date(2014, 11, 3)  # the session after the last forecast that the runs left written
LAST = date(2016, 6, 30)
RULES = read(Path(__file__).parents[2] / "configs/monitoring/thresholds.toml", Rules)


@pytest.fixture
def steady(shelf: Registry, rehearsal: Workspace) -> Loaded:
    return load(shelf, "volatility", 1, rehearsal)


@pytest.fixture
def narrow(shelf: Registry, rehearsal: Workspace) -> Loaded:
    return load(shelf, "volatility", 2, rehearsal)


@pytest.fixture
def reference(shelf: Registry, rehearsal: Workspace) -> Loaded:
    return load(shelf, "reference.log_har", 1, rehearsal)


def by_hand(loaded: Loaded, first: date, last: date, limit: float) -> tuple[list[list[float]], list[date]]:
    """The value of each horizon after each close and the closes with an alarm, one outcome at a time."""
    panel, said = loaded.forecast(last)
    assert said.quantiles is not None
    pays, start = payoffs(LEVELS).tolist(), panel.locate(np.datetime64(first))
    watched = scored(panel, loaded.card.protocol)
    outcome = {horizon: future_return(panel, horizon).value for horizon in said.horizons}
    row_of = {origin: row for row, origin in enumerate(said.origins.tolist())}
    since, values, alarms = start, list[list[float]](), list[date]()
    kept = {horizon: [[0.0] * 9 for _ in range(horizon)] for horizon in said.horizons}
    for now in range(start, len(panel.sessions)):
        for h, horizon in enumerate(said.horizons):
            origin = now - horizon
            if origin < since:
                continue
            bins: list[int] = []
            for n in range(len(panel.assets)):
                quantiles = said.quantiles[row_of[origin], n, h].tolist()
                value = float(outcome[horizon][origin, n])
                there = watched[origin, n] and np.isfinite(panel.returns[now, n])
                if there and np.isfinite(value) and np.isfinite(quantiles).all():
                    bins.append(sum(value > quantile for quantile in quantiles))
            if bins:
                turn = kept[horizon][(origin - since) % horizon]
                for bet in range(9):
                    turn[bet] = sum(pays[k][bet] for k in bins) / len(bins) * (turn[bet] + 1)
        values.append([max(sum(turn) / 9 for turn in kept[horizon]) for horizon in said.horizons])
        if max(values[-1]) >= limit:
            alarms.append(panel.sessions[now].item())
            since, kept = now, {horizon: [[0.0] * 9 for _ in range(horizon)] for horizon in said.horizons}
    return values, alarms


def test_it_says_the_same_as_the_formula_by_hand(narrow: Loaded, reference: Loaded) -> None:
    watched = look(narrow, reference, RULES, FIRST, LAST)
    values, alarms = by_hand(narrow, FIRST, LAST, 3000)
    np.testing.assert_allclose(watched.detector, values, rtol=1e-9)
    assert [alarm.session for alarm in watched.alarms] == alarms


def test_a_version_that_believes_too_much_is_found_and_one_that_does_not_is_left_alone(
    steady: Loaded, narrow: Loaded, reference: Loaded
) -> None:
    assert look(steady, reference, RULES, FIRST, LAST).alarms == ()
    first, *others = look(narrow, reference, RULES, FIRST, LAST).alarms
    assert first.session < date(2015, 3, 1)  # less than eighty sessions
    assert first.fault == "its intervals are too narrow"
    said = {standing.horizon: standing for standing in first.standings}
    covered = said[first.horizon].covered
    assert covered is not None
    assert covered < 0.85  # and it promised 0.90
    assert len(first.assets) == 5
    # it keeps on failing, and it is told again: each time it counts from the close of the alarm before
    assert [alarm.since for alarm in (first, *others)] == [FIRST, *[alarm.session for alarm in (first, *others)][:-1]]
    assert others


def test_what_was_seen_at_a_close_does_not_change_later(narrow: Loaded, reference: Loaded) -> None:
    """S002 stops trading in April 2015. That it was for good is only known later, and nobody waits for it."""
    whole = look(narrow, reference, RULES, FIRST, LAST)
    panel, _ = narrow.forecast(LAST)
    gone = int(np.flatnonzero(np.isfinite(panel.returns[:, panel.assets.index("S002")]))[-1])
    assert scored(panel, narrow.card.protocol)[gone, panel.assets.index("S002")]
    for row in range(gone, gone + 25, 6):
        cut = look(narrow, reference, RULES, FIRST, panel.sessions[row].item())
        length = len(cut.sessions)
        np.testing.assert_allclose(cut.detector, whole.detector[:length], rtol=1e-9)
        np.testing.assert_allclose(cut.lost, whole.lost[:length], rtol=1e-5)
        assert cut.alarms == tuple(alarm for alarm in whole.alarms if alarm.session <= cut.sessions[-1].item())


def test_the_performance_is_the_loss_minus_the_one_of_the_reference(steady: Loaded, reference: Loaded) -> None:
    """The rehearsal says the variance of its reference: the difference is zero, and with one twice as high it is not."""
    same = look(steady, reference, RULES, FIRST, LAST)
    assert np.isnan(same.lost[0, 0])  # nothing was known yet of a forecast of that day
    assert np.nanmax(np.abs(same.lost)) == 0

    class Louder(Loaded):
        def __init__(self, other: Loaded) -> None:
            self._other, self.card = other, other.card

        def forecast(self, last: date) -> tuple[object, object]:  # type: ignore[override]
            panel, said = self._other.forecast(last)
            assert said.variance is not None
            return panel, replace(said, variance=2 * said.variance)

    found = look(Louder(steady), reference, RULES, FIRST, LAST)
    panel, said = reference.forecast(LAST)
    assert said.variance is not None
    start, watched = panel.locate(np.datetime64(FIRST)), scored(panel, steady.card.protocol)
    for h, horizon in enumerate(said.horizons):
        origin = start + 40
        row = int(np.searchsorted(said.origins, origin))
        real = future_variance(panel, horizon).value[origin]
        more = qlike(real, 2 * said.variance[row, :, h]) - qlike(real, said.variance[row, :, h])
        assert found.lost[40 + horizon, h] == pytest.approx(np.nanmean(more[watched[origin]]), rel=1e-5)
    assert all(standing.lost is not None and standing.lost > 0 for standing in found.standings)


def test_the_threshold_grows_with_the_horizons() -> None:
    rules = RULES.model_copy(update={"calibration": Calibration(patience=1000)})
    assert threshold(rules, (1,)) == 1000
    assert threshold(rules, (1, 5, 21)) == 3000


def test_it_only_looks_where_there_are_forecasts(steady: Loaded, reference: Loaded) -> None:
    with pytest.raises(UnknownOriginError, match="nothing before 2013-01-02"):
        look(steady, reference, RULES, date(2012, 6, 1), LAST)
    with pytest.raises(SealedPeriodError):
        look(steady, reference, RULES, FIRST, date(2016, 7, 1))
