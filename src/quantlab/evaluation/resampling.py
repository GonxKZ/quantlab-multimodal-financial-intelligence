"""Tests for many methods at once, by drawing the sessions again in blocks: SPA, StepM and the model confidence set.

They ask whether the best of a list is good or only the luckiest. A block has to be longer than the memory of the
differences, and nobody knows it: each test is done with blocks of one month and of three. If they do not agree,
nothing is said.
"""

from typing import Any, Final

import numpy as np
import pandas as pd
from arch.bootstrap import MCS, SPA, StepM

from quantlab.contracts.panel import Matrix

BLOCKS: Final = (21, 63)  # sessions
TIMES = 1000
FALSE, LEFT_OUT = 0.05, 0.10  # chance of naming one that is not better, and of leaving the best one out


def resample(losses: dict[str, Matrix], reference: str, seed: int = 0) -> list[dict[str, Any]]:
    """One line per method. `losses` are daily, on the same sessions, the ones of the reference included."""
    whole = pd.DataFrame(losses).dropna()
    others = [name for name in whole.columns if name != reference]
    found: list[dict[str, Any]] = [{"method": name} for name in whole.columns]
    if not others or len(whole) <= 2 * max(BLOCKS):
        return []
    for block in BLOCKS:
        how = {"block_size": block, "reps": TIMES, "seed": seed}
        with np.errstate(divide="ignore", invalid="ignore"):  # two methods that say the same have no variance
            best = SPA(whole[reference], whole[others], **how)
            best.compute()
            better = StepM(whole[reference], whole[others], size=FALSE, **how)
            better.compute()
            left = MCS(whole, size=LEFT_OUT, **how)
            left.compute()
        chance = float(best.pvalues["consistent"])
        for line in found:
            line[f"best_is_luck_{block}"] = chance  # the same for all: it speaks of the best one
            line[f"better_{block}"] = line["method"] in better.superior_models
            line[f"among_the_best_{block}"] = line["method"] in left.included
    for line in found:
        line["agree"] = all(
            len({line[f"{what}_{block}"] for block in BLOCKS}) == 1 for what in ("better", "among_the_best")
        )
    return found
