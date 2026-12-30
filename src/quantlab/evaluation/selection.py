"""Which settings of a search go on: the best mean of both validations, among the ones that fail in neither."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

TOLERANCE = 0.01  # how much worse than the default settings a trial may be in one validation


@dataclass(frozen=True, slots=True)
class Choice:
    chosen: str
    means: Mapping[str, float]
    discarded: Mapping[str, str]  # trial -> why


def choose(relative: Mapping[str, Mapping[str, float]], default: str) -> Choice:
    """`relative` has the QLIKE of each trial over the one of the default Log-HAR, by validation.

    Both validations weigh the same. The default settings of the method compete too, so there is always an answer, and
    they win a tie: they are looked at first.
    """
    own = relative[default]
    discarded: dict[str, str] = {}
    for trial, scores in relative.items():
        if scores.keys() != own.keys():
            raise ValueError(f"{trial} is scored in {', '.join(scores)}, and the default settings in {', '.join(own)}")
        worst = max(scores, key=lambda window: _excess(scores[window], own[window]))
        excess = _excess(scores[worst], own[worst])
        if np.isinf(excess):
            discarded[trial] = f"no score in {worst}"
        elif excess > TOLERANCE:
            discarded[trial] = f"{100 * excess:.1f} % worse than the default settings in {worst}"
    if default in discarded:
        raise ValueError(f"the default settings of {default} have {discarded[default]}")
    means = {trial: float(np.mean(list(scores.values()))) for trial, scores in relative.items()}
    left = [default, *(trial for trial in relative if trial != default and trial not in discarded)]
    return Choice(min(left, key=lambda trial: means[trial]), means, discarded)


def _excess(score: float, own: float) -> float:
    """How much worse than the default settings, as a share. Infinite without a score."""
    return score / own - 1 if np.isfinite(score) and np.isfinite(own) else np.inf
