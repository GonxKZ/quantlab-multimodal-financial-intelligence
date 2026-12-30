"""One difference between two methods, worked out from the daily losses that are published."""

import numpy as np
import polars as pl
import pytest

from quantlab.evaluation.comparison import coroneo_iacone, diebold_mariano, on_state
from quantlab.evaluation.contrasts import compare, nested

DATES = 487


@pytest.fixture(scope="module")
def tables() -> tuple[pl.DataFrame, pl.DataFrame]:
    """A candidate and a reference whose daily losses are known. Five dates have no loss at 21 sessions."""
    rng = np.random.default_rng(0)
    reference, better = rng.gamma(4, 0.05, DATES), rng.normal(0.01, 0.05, DATES)
    late = np.where(np.arange(DATES) < DATES - 5, reference, np.nan)

    def table(relative: float) -> pl.DataFrame:
        shift = relative * better
        columns = {
            "qlike_1": reference - 9 - shift,
            "relative_qlike_1": reference - shift,
            "qlike_1_unflagged": reference - 9 - 2 * shift,
            "relative_qlike_1_unflagged": reference - 2 * shift,
            "qlike_21": late - 9 - shift,
            "relative_qlike_21": late - shift,
            "fz0_1": reference - 4 - shift,
            "squared_error_1": reference**2 - shift / 100,
            "nested_squared_error_1": reference**2 - shift / 50,
        }
        return pl.DataFrame({name: pl.Series(values).fill_nan(None) for name, values in columns.items()})

    return table(1), table(0)


def daily(table: pl.DataFrame, name: str) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    return table[name].drop_nulls().to_numpy().astype(np.float64)


def test_a_gain_is_a_share_of_the_loss_of_the_reference(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    """The difference comes from the form of QLIKE that is fair, and the percentage from the one that can be zero."""
    candidate, reference = tables
    d = daily(candidate, "qlike_1") - daily(reference, "qlike_1")
    whole = daily(reference, "relative_qlike_1").mean()
    found, by_hand = compare(candidate, reference, "qlike", 1), coroneo_iacone(d)
    assert found.difference == by_hand
    assert found.gain == pytest.approx(-d.mean() / whole)
    assert found.gain > 0  # it loses less, so it gains
    assert found.noise == pytest.approx(by_hand.noise / whole)
    low, high = by_hand.interval(0.9)
    assert found.interval(0.9) == pytest.approx((-high / whole, -low / whole))
    assert found.usual == diebold_mariano(d, 1)


def test_the_tail_has_no_percentage(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    candidate, reference = tables
    found = compare(candidate, reference, "fz0", 1)
    assert found.scale == 1
    assert found.gain == pytest.approx(-(candidate["fz0_1"] - reference["fz0_1"]).to_numpy().mean())


def test_dates_without_outcome_do_not_count(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    candidate, reference = tables
    assert compare(candidate, reference, "qlike", 21).difference.sessions == DATES - 5


def test_the_rows_with_a_defect_can_be_left_out(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    candidate, reference = tables
    whole, clean = (compare(candidate, reference, "qlike", 1, flagged=flagged) for flagged in (True, False))
    assert clean.gain == pytest.approx(2 * whole.gain)


def test_a_condition_asks_whether_the_gain_is_larger_in_one_state(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    candidate, reference = tables
    state = np.random.default_rng(1).integers(0, 2, DATES).astype(np.float64)
    state[:40] = np.nan
    d = daily(candidate, "qlike_1") - daily(reference, "qlike_1")
    found = compare(candidate, reference, "qlike", 1, state=state)
    assert found.difference == on_state(d, state)
    assert found.gain == pytest.approx(-(d[state == 1].mean() - d[state == 0].mean()) / found.scale)


def test_a_larger_model_is_forgiven_the_noise_that_it_estimates(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    candidate, reference = tables
    d = daily(candidate, "nested_squared_error_1") - daily(reference, "squared_error_1")
    assert nested(candidate, reference, 1) == coroneo_iacone(d)


def test_clark_and_west_correct_what_a_useless_variable_costs() -> None:
    """The reference is right, and the candidate estimates a slope that is zero.

    Its squared error is larger by construction, so the usual difference finds it worse too often and better almost
    never. With the correction it is found better about as often as promised.
    """
    rng, times, sessions, window = np.random.default_rng(2), 1500, 240, 60
    x, y = rng.normal(size=(2, times, sessions + window))
    total_xy, total_xx = (np.cumsum(v, 1) for v in (x * y, x * x))
    slope = (total_xy[:, window - 1 : -1] - np.pad(total_xy, ((0, 0), (1, 0)))[:, : sessions]) / (
        total_xx[:, window - 1 : -1] - np.pad(total_xx, ((0, 0), (1, 0)))[:, : sessions]
    )
    said, truth = slope * x[:, window:], y[:, window:]
    plain = (truth - said) ** 2 - truth**2
    corrected = plain - said**2
    usual, fair = ([coroneo_iacone(d).p_better < 0.1 for d in series] for series in (plain, corrected))
    assert np.mean(usual) < 0.03
    assert np.mean(fair) == pytest.approx(0.1, abs=0.04)


def test_nothing_to_compare_is_told(tables: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    candidate, reference = tables
    with pytest.raises(LookupError, match="quantile_loss_1"):
        compare(candidate, reference, "quantile_loss", 1)
