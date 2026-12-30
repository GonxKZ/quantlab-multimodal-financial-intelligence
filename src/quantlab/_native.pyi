"""Native kernels. The source is in `native/`."""

import numpy as np
from numpy.typing import NDArray

def fit_windows(
    windows: NDArray[np.float64], tilted: bool, starts: int = 2, threads: int = 1
) -> NDArray[np.float64]: ...
def evaluate(window: NDArray[np.float64], omega: float, gain: float, loss: float, beta: float, nu: float) -> float: ...
