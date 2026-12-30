"""Cross-validation for a quick look at the trees, with training rows on both sides of each block.

It never chooses the model: the walk-forward does. A row after the block has seen the block in its features, and one
next to it shares days with its labels, so purging and an embargo take both away.
"""

from collections.abc import Iterator

import numpy as np

from quantlab.contracts.panel import Rows


def purged(rows: int, folds: int, horizon: int, embargo: int) -> Iterator[tuple[Rows, Rows]]:
    """Rows to learn from and rows to judge, for each contiguous block.

    The label of row s covers the sessions s + 1 to s + horizon. No session of a label that is learned is in one that
    is judged, and `embargo` more rows stay out after the block.
    """
    if folds < 2:
        raise ValueError(f"{folds} folds leave nothing on the other side")
    every: Rows = np.arange(rows, dtype=np.int64)
    for block in np.array_split(every, folds):
        first, last = int(block[0]), int(block[-1])
        learned = every[(every <= first - horizon) | (every >= last + horizon + embargo)]
        if not len(learned):
            raise ValueError(f"labels of {horizon} sessions leave nothing to learn from next to rows {first}-{last}")
        yield learned, block
