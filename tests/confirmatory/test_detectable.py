"""What a test of so many sessions can see, against the figures of the plan and against simulated tests."""

import numpy as np
import pytest

from quantlab.confirmatory.detectable import detectable, factor
from quantlab.evaluation.comparison import coroneo_iacone, ordinates


@pytest.mark.parametrize(
    ("sessions", "tests", "expected"), [(1519, 1, 1.09), (487, 1, 1.14), (1519, 12, 1.60), (487, 12, 1.79)]
)
def test_the_factor_of_each_test_period(sessions: int, tests: int, expected: float) -> None:
    """How much more than a normal distribution asks for, alone and at the first step of Holm for twelve contrasts."""
    assert factor(ordinates(sessions), tests) == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize(
    ("noise", "alone", "corrected"),
    [(0.40, 3.1, 4.6), (0.47, 3.7, 5.4), (0.96, 7.5, 11.0), (0.42, 3.3, 4.8), (0.65, 5.1, 7.5)]
    + [(0.20, 1.6, 2.3), (0.45, 3.5, 5.2), (0.59, 4.6, 6.8), (1.26, 9.9, 14.5), (0.98, 7.7, 11.3)],
)
def test_the_table_of_the_plan_comes_from_this_formula(noise: float, alone: float, corrected: float) -> None:
    """Ten pairs measured in the validation years. Their noise was written with two digits."""
    slack = 0.005 / noise
    assert 100 * detectable(noise, 1519) == pytest.approx(alone, abs=0.05 + alone * slack)
    assert 100 * detectable(noise, 1519, tests=12) == pytest.approx(corrected, abs=0.05 + corrected * slack)


@pytest.mark.parametrize("sessions", [487, 1519])
def test_what_is_called_detectable_is_seen_about_four_times_in_five(sessions: int) -> None:
    """A little less than eighty per cent, because the noise is estimated with few terms."""
    gain = detectable(1.0, sessions)
    series = np.random.default_rng(0).normal(-gain, 1, (6000, sessions))
    seen = np.mean([coroneo_iacone(d).p < 0.05 for d in series])
    assert 0.74 < seen < 0.80
