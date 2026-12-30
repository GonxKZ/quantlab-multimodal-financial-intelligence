"""The tests of `arch` over many methods, on losses whose winner is known."""

import numpy as np
import pytest

from quantlab.contracts.panel import Matrix
from quantlab.evaluation import resampling
from quantlab.evaluation.resampling import resample


def losses(sessions: int, **gains: float) -> dict[str, Matrix]:
    """Methods that share the bad days and lose less than the reference by what each one says."""
    rng = np.random.default_rng(0)
    common = rng.gamma(2, 1, sessions)
    return {"reference": common + rng.normal(0, 0.3, sessions)} | {
        name: common - gain + rng.normal(0, 0.3, sessions) for name, gain in gains.items()
    }


def test_the_good_one_is_found_and_the_bad_one_is_left_out() -> None:
    found = {line["method"]: line for line in resample(losses(800, good=0.2, same=0.0, bad=-0.2), "reference")}
    assert list(found) == ["reference", "good", "same", "bad"]
    for block in resampling.BLOCKS:
        assert {name for name, line in found.items() if line[f"better_{block}"]} == {"good"}
        assert {name for name, line in found.items() if line[f"among_the_best_{block}"]} == {"good"}
        assert found["good"][f"best_is_luck_{block}"] < 0.01
    assert all(line["agree"] for line in found.values())


def test_the_best_of_many_equals_is_only_luck() -> None:
    """Thirty copies of the same skill: the best one looks better than the reference, and it is not."""
    found = resample(losses(600, **{f"m{i}": 0.0 for i in range(30)}), "reference")
    assert not any(line["better_21"] or line["better_63"] for line in found)
    assert found[0]["best_is_luck_21"] > 0.1
    assert np.mean([line["among_the_best_21"] for line in found]) > 0.8


def test_it_says_the_same_twice_and_disagreement_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    table = losses(400, one=0.05, two=0.03)
    assert resample(table, "reference") == resample(table, "reference")
    # with blocks of one session and of a third of them, a slow series gives two answers
    slow = np.repeat(np.random.default_rng(3).normal(0.35, 1, 10), 40)
    monkeypatch.setattr(resampling, "BLOCKS", (1, 130))
    lines = resample(
        {"reference": np.random.default_rng(4).normal(0, 0.1, 400) + slow, "one": np.zeros(400)}, "reference"
    )
    one = lines[1]
    assert one["better_1"] != one["better_130"]
    assert not one["agree"]


def test_too_few_sessions_have_no_answer() -> None:
    assert resample(losses(126, one=0.5), "reference") == []
    assert resample(losses(400), "reference") == []


def test_only_sessions_with_every_loss_count() -> None:
    table = losses(500, one=0.2)
    cut = {name: series.copy() for name, series in table.items()}
    cut["one"][:50] = np.nan
    assert resample(cut, "reference") == resample({name: series[50:] for name, series in table.items()}, "reference")
