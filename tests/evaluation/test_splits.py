"""Cross-validation that trains on both sides of a block, without the rows that share days with it."""

import numpy as np
import pytest

from quantlab.evaluation.splits import purged


def test_the_case_counted_by_hand() -> None:
    """Twenty rows, blocks of five, labels over three sessions and two more of embargo.

    The block of rows 5 to 9 is judged on sessions 6 to 12. Rows 3 and 4 also have a label that ends in session 6 or 7,
    and rows 10 and 11 one that starts in session 11 or 12. The embargo takes 12 and 13 too.
    """
    folds = list(purged(20, folds=4, horizon=3, embargo=2))
    assert [test.tolist() for _, test in folds] == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [10, 11, 12, 13, 14],
        [15, 16, 17, 18, 19],
    ]
    assert folds[1][0].tolist() == [0, 1, 2, 14, 15, 16, 17, 18, 19]
    assert folds[0][0].tolist() == [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert folds[3][0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


@pytest.mark.parametrize("horizon", [1, 5, 21])
@pytest.mark.parametrize("embargo", [0, 10])
def test_no_day_is_in_a_label_of_both_sides(horizon: int, embargo: int) -> None:
    for train, test in purged(503, folds=5, horizon=horizon, embargo=embargo):
        judged = set((test[:, None] + np.arange(1, horizon + 1)).ravel().tolist())
        learned = set((train[:, None] + np.arange(1, horizon + 1)).ravel().tolist())
        assert not judged & learned
        after = train[train > test[-1]]
        if len(after):
            assert after[0] == test[-1] + horizon + embargo  # and not one row more than needed
        before = train[train < test[0]]
        if len(before):
            assert before[-1] == test[0] - horizon


def test_a_division_that_leaves_nothing_to_learn_is_refused() -> None:
    with pytest.raises(ValueError, match="folds"):
        list(purged(20, folds=1, horizon=1, embargo=0))
    with pytest.raises(ValueError, match="nothing"):
        list(purged(20, folds=2, horizon=21, embargo=0))
