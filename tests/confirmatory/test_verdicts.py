"""One example of each verdict, and who enters the correction."""

from typing import Any

import pytest

from quantlab.confirmatory.verdicts import Verdict, judge, verdict
from quantlab.contracts.runs import Contrast
from quantlab.evaluation.comparison import Comparison
from quantlab.evaluation.contrasts import Answer

SESSIONS = 1519


def answer(gain: float, error: float) -> Answer:
    """A gain, and the standard error that it has."""
    difference = Comparison(mean=-gain, noise=error * SESSIONS**0.5, sessions=SESSIONS, degrees=12)
    return Answer(difference, 1.0, difference)


def contrast(name: str, **changes: Any) -> Contrast:
    values: dict[str, Any] = {
        "id": name,
        "hypothesis": "H2",
        "study": "test",
        "quantity": "variance",
        "horizon": 1,
        "candidate": "average",
        "reference": "log_har",
        "metric": "qlike",
        "confirmatory": True,
        "ordinates": 6,
        "smallest_that_matters": 0.01,
        "expected": 0.05,
        "noise": 0.4,
        "detectable": 0.03,
        "decidable": True,
    }
    return Contrast(**(values | changes))


@pytest.mark.parametrize(
    ("gain", "error", "smallest", "expected"),
    [
        (0.040, 0.005, 0.01, Verdict.BETTER),
        (0.006, 0.001, 0.01, Verdict.SLIGHTLY_BETTER),
        (0.002, 0.002, 0.01, Verdict.EQUIVALENT),
        (-0.040, 0.005, 0.01, Verdict.WORSE),
        (0.020, 0.015, 0.01, Verdict.INCONCLUSIVE),
        # a loss that is certain is one, however small: the candidate had to win
        (-0.006, 0.001, 0.01, Verdict.WORSE),
        # without a percentage that matters only the sign speaks
        (0.006, 0.001, None, Verdict.BETTER),
        (-0.006, 0.001, None, Verdict.WORSE),
        (0.0001, 0.001, None, Verdict.INCONCLUSIVE),
    ],
)
def test_each_verdict_has_an_example(gain: float, error: float, smallest: float | None, expected: Verdict) -> None:
    found = answer(gain, error)
    assert verdict(found, found.difference.p, smallest) is expected


def test_a_gain_on_the_limit_matters() -> None:
    assert verdict(answer(0.01, 0.001), 0.01, 0.01) is Verdict.BETTER


def test_the_corrected_value_decides_and_not_the_plain_one() -> None:
    found = answer(0.04, 0.0175)
    assert found.difference.p == pytest.approx(0.0415, abs=5e-4)
    assert verdict(found, found.difference.p, 0.01) is Verdict.BETTER
    assert verdict(found, 2 * found.difference.p, 0.01) is Verdict.INCONCLUSIVE


def test_only_the_decidable_ones_are_corrected_and_judged() -> None:
    """With two in the family the first one passes. The third would have asked for more, and could never answer."""
    asked = [
        contrast("C1"),
        contrast("C2"),
        contrast("C3", decidable=False, detectable=0.2),
        contrast("look", confirmatory=False),
    ]
    answers = {"C1": answer(0.04, 0.0148), "C2": answer(0.01, 0.02), "C3": answer(0.3, 0.01), "look": answer(0.3, 0.01)}
    found = {judged.contrast.id: judged for judged in judge(asked, answers)}
    plain = answers["C1"].difference.p
    assert 0.05 / 3 < plain < 0.05 / 2
    assert found["C1"].corrected == pytest.approx(2 * plain)
    assert found["C1"].verdict is Verdict.BETTER
    assert found["C2"].verdict is Verdict.INCONCLUSIVE
    for name in ("C3", "look"):  # however good they look
        assert found[name].corrected is None
        assert found[name].verdict is None


def test_a_null_says_what_the_test_could_see() -> None:
    """With the noise that there was, which is not the one that the plan expected."""
    judged = judge([contrast("C1")], {"C1": answer(0.02, 0.015)})[0]
    assert judged.verdict is Verdict.INCONCLUSIVE
    assert judged.detectable == pytest.approx(0.015 * 3.0514, rel=1e-3)
