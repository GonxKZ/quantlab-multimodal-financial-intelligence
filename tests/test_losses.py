"""The two forms of QLIKE, with numbers done by hand."""

import numpy as np

from quantlab.evaluation.losses import qlike, relative_qlike


def test_a_loss_is_the_one_of_its_formula() -> None:
    np.testing.assert_allclose(qlike(np.array([0.0, 2.0]), np.array([1.0, 4.0])), [0.0, np.log(4) + 0.5])
    np.testing.assert_allclose(relative_qlike(np.array([2.0, 2.0]), np.array([2.0, 4.0])), [0.0, np.log(2) - 0.5])
    assert np.isnan(relative_qlike(np.array([0.0]), np.array([1.0]))).all()


def test_both_forms_say_the_same_of_two_forecasts() -> None:
    outcome, expected = np.full(4, 2.0), np.array([0.5, 1.0, 2.0, 5.0])
    np.testing.assert_allclose(np.diff(qlike(outcome, expected)), np.diff(relative_qlike(outcome, expected)))
    assert qlike(outcome, expected).argmin() == 2  # nobody does better than the truth
