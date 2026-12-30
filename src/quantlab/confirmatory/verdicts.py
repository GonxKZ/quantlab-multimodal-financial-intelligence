"""What is said of each contrast of the plan once the test period is opened."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from quantlab.confirmatory.detectable import ALPHA, detectable
from quantlab.contracts.runs import Contrast
from quantlab.evaluation.comparison import holm
from quantlab.evaluation.contrasts import Answer


class Verdict(StrEnum):
    BETTER = "better"
    SLIGHTLY_BETTER = "slightly better"
    EQUIVALENT = "equivalent"
    WORSE = "worse"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class Judged:
    contrast: Contrast
    answer: Answer
    corrected: float | None  # p-value after the correction of Holm; None outside the family
    verdict: Verdict | None  # None when the plan said that the test could not decide, or that it only looked

    @property
    def detectable(self) -> float:
        """The gain that the test could see with the noise that there was, not the one that the plan expected."""
        return detectable(self.answer.noise, self.answer.difference.sessions)


def verdict(answer: Answer, corrected: float, smallest: float | None) -> Verdict:
    """`smallest` is the gain that matters, or None for the losses without a percentage: there only the sign counts."""
    if corrected < ALPHA:
        if answer.gain < 0:
            return Verdict.WORSE
        return Verdict.BETTER if smallest is None or answer.gain >= smallest else Verdict.SLIGHTLY_BETTER
    low, high = answer.interval(0.9)
    if smallest is not None and -smallest < low and high < smallest:
        return Verdict.EQUIVALENT
    return Verdict.INCONCLUSIVE


def judge(contrasts: Sequence[Contrast], answers: Mapping[str, Answer]) -> list[Judged]:
    """The confirmatory contrasts that the plan called decidable are one family, and nobody else gets a verdict."""
    family = [contrast.id for contrast in contrasts if contrast.confirmatory and contrast.decidable]
    values = holm(np.asarray([answers[name].difference.p for name in family], np.float64))
    corrected = dict(zip(family, values.tolist(), strict=True))
    return [
        Judged(
            contrast,
            answers[contrast.id],
            corrected.get(contrast.id),
            verdict(answers[contrast.id], corrected[contrast.id], contrast.smallest_that_matters)
            if contrast.id in corrected
            else None,
        )
        for contrast in contrasts
    ]
