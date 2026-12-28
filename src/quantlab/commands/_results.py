"""How runs look in a terminal."""

from collections.abc import Mapping, Sequence

from quantlab.contracts.panel import HORIZONS
from quantlab.contracts.runs import RunRecord


def show(records: Sequence[RunRecord], notes: Mapping[str, str] | None = None) -> None:
    """One line per run, with what `notes` says of its experiment at the end. The sealed span shows no score."""
    print(
        f"{'run':26}{'experiment':32}{'span':6}{'seed':4}"
        + "".join(f"{f'QLIKE {horizon}':>11}" for horizon in HORIZONS)
        + f"{'seconds':>10}"
    )
    for record in records:
        scores = [record.metrics.get(f"qlike_{horizon}") for horizon in HORIZONS]
        line = f"{record.id:26}{record.experiment:32}{record.span:6}{record.seed:4}"
        line += "".join(f"{'-':>11}" if score is None else f"{score:11.4f}" for score in scores)
        print(line + f"{record.seconds:10.1f}" + (f"  {notes[record.experiment]}" if notes else ""))
