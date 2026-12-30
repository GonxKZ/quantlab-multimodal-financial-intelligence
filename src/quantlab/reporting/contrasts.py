"""The tables of contrasts, worked out from the files of `results/` and nothing else.

`quantlab evaluate` calls the same functions when it leaves a study there, so doing them again gives the same digits.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl

from quantlab.config import digest
from quantlab.confirmatory.detectable import detectable
from quantlab.confirmatory.verdicts import judge
from quantlab.contracts.panel import HORIZONS
from quantlab.contracts.runs import Contrast, Plan
from quantlab.errors import UserError
from quantlab.evaluation.comparison import benjamini_yekutieli, fluctuation
from quantlab.evaluation.contrasts import DECIDES, Answer, Metric, Quantity, compare, nested, pair, state_of
from quantlab.evaluation.published import Published, place

FOUND = 0.10  # share of false findings that is accepted among the exploratory ones
SHARE = 0.3  # of the sessions in each window of the fluctuation test

# Gains that ask for a search of the mistake before any celebration
ALARMS: Final[dict[Quantity, float]] = {"variance": 0.08, "return": 0.01, "distribution": 0.02}
AMONG_NETWORKS = 0.05  # of the variance, when the reference is a network too: the linear layer with the same inputs

type Line = dict[str, Any]


def explored(study: Published) -> pl.DataFrame:
    """Each method of a study against its reference, at every horizon. Nothing here is a verdict: it only looks."""
    made = study.made
    reference = study.daily(made.study.reference)
    lines: list[Line] = []
    for method in made.study.methods:
        if method == made.study.reference or not study.has(f"daily/{method}"):
            continue
        candidate = study.daily(method)
        for quantity, metric in DECIDES.items():
            for horizon in HORIZONS:
                column = f"{metric}_{horizon}"
                if column not in candidate.columns or column not in reference.columns:
                    continue
                answer = compare(candidate, reference, metric, horizon)
                line: Line = {"candidate": method, "reference": made.study.reference, "quantity": quantity}
                line |= {"metric": metric, "horizon": horizon} | _numbers(answer)
                line |= _beside(candidate, reference, metric, horizon)
                line |= {"alarm": _alarm(quantity, horizon, answer.gain, made.families[made.study.reference])}
                lines.append(line)
    table = pl.DataFrame(lines, infer_schema_length=None)
    if not lines:
        return table
    corrected = benjamini_yekutieli(table["p"].to_numpy())
    return table.with_columns(p_corrected=corrected, found=pl.Series(corrected < FOUND))


def decided(results: Path, plan: Plan) -> pl.DataFrame:
    """Every contrast of the plan, with its verdict if the plan said that the test could tell.

    The exploratory ones of the plan are corrected among themselves and have no verdict.
    """
    folders = {study.id: place(results, study) for study in plan.studies}
    for name, folder in folders.items():
        if folder.made.permit_sha256 != digest(plan):
            raise UserError(f"the study '{name}' was scored with another plan than the one in {results}")
    answers = {contrast.id: _answer(folders[contrast.study], contrast) for contrast in plan.contrasts}
    looked = [contrast.id for contrast in plan.contrasts if not contrast.confirmatory]
    adjusted = benjamini_yekutieli(np.asarray([answers[name].difference.p for name in looked], np.float64))
    exploratory = dict(zip(looked, adjusted.tolist(), strict=True))
    lines: list[Line] = []
    for judged in judge(plan.contrasts, answers):
        asked = judged.contrast
        line: Line = asked.model_dump(mode="json", exclude={"ordinates", "noise", "detectable"})
        line |= {"detectable_in_plan": asked.detectable} | _numbers(judged.answer)
        line |= {"p_corrected": judged.corrected if asked.confirmatory else exploratory[asked.id]}
        line |= {"verdict": judged.verdict}
        if asked.condition is None:
            folder = folders[asked.study]
            line |= _beside(folder.daily(asked.candidate), folder.daily(asked.reference), asked.metric, asked.horizon)
        lines.append(line)
    return pl.DataFrame(lines, infer_schema_length=None)


def _answer(study: Published, contrast: Contrast) -> Answer:
    state = None if contrast.condition is None else state_of(study.table("days"))
    tables = study.daily(contrast.candidate), study.daily(contrast.reference)
    return compare(*tables, contrast.metric, contrast.horizon, state)


def _numbers(answer: Answer) -> Line:
    difference = answer.difference
    (low, high), (low_90, high_90) = answer.interval(0.95), answer.interval(0.9)
    return {
        "sessions": difference.sessions,
        "ordinates": round(difference.degrees / 2),
        "gain": answer.gain,
        "low": low,
        "high": high,
        "low_90": low_90,
        "high_90": high_90,
        "noise": answer.noise,
        "detectable": detectable(answer.noise, difference.sessions),
        "statistic": difference.statistic,
        "p": difference.p,
        "p_diebold_mariano": answer.usual.p,
    }


def _beside(candidate: pl.DataFrame, reference: pl.DataFrame, metric: Metric, horizon: int) -> Line:
    """The same without the rows that have a defect, whether the gain comes from a few months, and Clark and West."""
    clean = compare(candidate, reference, metric, horizon, flagged=False)
    both = pair(candidate, reference, metric, horizon)
    path, limit = fluctuation(-both.difference, SHARE)
    furthest = int(np.argmax(np.abs(path)))
    window = round(SHARE * len(both.difference))
    line: Line = {
        "gain_unflagged": clean.gain,
        "p_unflagged": clean.difference.p,
        "fluctuation": float(path[furthest]),
        "fluctuation_limit": limit,
        "fluctuation_until": candidate["session"].filter(pl.Series(both.there))[furthest + window - 1],
    }
    if metric == "squared_error" and f"nested_squared_error_{horizon}" in candidate.columns:
        line["p_clark_west"] = nested(candidate, reference, horizon).p_better
    return line


def _alarm(quantity: Quantity, horizon: int, gain: float, families: Sequence[str]) -> bool:
    if quantity not in ALARMS or (quantity == "return" and horizon > 1):
        return False
    among_networks = quantity == "variance" and set(families) == {"neural"}
    return gain > (AMONG_NETWORKS if among_networks else ALARMS[quantity])
