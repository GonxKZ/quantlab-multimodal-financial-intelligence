"""With what a result was made, for whoever wants to repeat it or doubts it."""

import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from quantlab import provenance
from quantlab.contracts.models import Runtime, Strict
from quantlab.contracts.runs import Hardware


class Made(Strict):
    at: datetime
    seconds: float
    command: tuple[str, ...]
    commit: str | None  # None outside a repository, as in the image
    clean_tree: bool
    lock_sha256: str | None
    hardware: Hardware


def made(runtime: Runtime, began: float) -> Made:
    """`began` is what `time.perf_counter()` said when the work started."""
    checkout = provenance.checkout()
    return Made(
        at=datetime.now(UTC).replace(microsecond=0),
        seconds=round(time.perf_counter() - began, 3),
        command=(Path(sys.argv[0]).name, *sys.argv[1:]),
        commit=checkout.commit,
        clean_tree=checkout.clean,
        lock_sha256=checkout.lock_sha256,
        hardware=provenance.hardware(runtime),
    )
