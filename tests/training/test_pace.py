"""The learning rate over one fit."""

import numpy as np

from quantlab.training.interfaces import TrainingParams


def test_the_rate_rises_peaks_after_the_start_and_ends_at_zero() -> None:
    params = TrainingParams(schedule="cosine", warmup=0.1)
    path = np.array([params.pace(step / 1000) for step in range(1, 1001)])
    assert path.argmax() == 99
    assert path.max() == 1.0
    assert abs(path[-1]) < 1e-12
    assert np.all(np.diff(path[99:]) <= 0)


def test_a_constant_rate_never_moves() -> None:
    params = TrainingParams(schedule="constant")
    assert {params.pace(done) for done in (0.001, 0.5, 1.0)} == {1.0}
