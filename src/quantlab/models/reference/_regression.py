"""One linear regression for each asset, all at once: by least squares, or by the loss that scores a variance."""

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import Mask, Matrix

type Cube = NDArray[np.float64]  # [N, T, K] asset, session, input

MOST = 50.0  # a session counts at most as if it had moved fifty times what was expected
ROUNDS, CLOSE = 50, 1e-4


def usable(inputs: Cube, target: Matrix) -> tuple[Cube, Matrix, Mask]:
    """Inputs and target with a zero in every row where something is missing, and which rows are whole."""
    use = np.isfinite(target) & np.isfinite(inputs).all(-1)
    return np.where(use[..., None], inputs, 0.0), np.where(use, target, 0.0), use


def least_squares(x: Cube, y: Matrix, weight: Matrix | None = None) -> Matrix:
    """[N, K] coefficients. An asset that never moves has the same number in every column, hence the pseudo-inverse."""
    left = np.swapaxes(x if weight is None else x * weight[..., None], 1, 2)
    return _times(_inverse(left @ x), _times(left, y))


def least_qlike(x: Cube, outcome: Matrix, use: Mask, start: Matrix) -> Matrix:
    """[N, K] coefficients b that minimise the mean of x'b + outcome * exp(-x'b), the QLIKE of a variance exp(x'b).

    It is a regression with gamma errors and a logarithmic link. Fisher scoring needs one inverse for all its steps,
    because the weights of that regression are constant.
    """
    beta, turned = start.copy(), np.swapaxes(x, 1, 2)
    inverse = _inverse(turned @ x)
    moving = np.flatnonzero(use.any(1))
    for _ in range(ROUNDS):
        if not len(moving):
            break
        excess = np.minimum(outcome[moving] * np.exp(-_times(x[moving], beta[moving])), MOST) - 1
        step = _times(inverse[moving], _times(turned[moving], np.where(use[moving], excess, 0.0)))
        beta[moving] += 0.7 * step
        moving = moving[np.abs(step).max(1) >= CLOSE]  # each asset stops on its own, whatever the others do
    return beta


def _times(matrix: Cube, vector: Matrix) -> Matrix:
    return np.asarray((matrix @ vector[..., None])[..., 0], np.float64)


def _inverse(square: Cube) -> Cube:
    return np.asarray(np.linalg.pinv(square, rcond=1e-12, hermitian=True), np.float64)
