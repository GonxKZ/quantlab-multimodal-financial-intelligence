"""What each origin may know of the forecasts before it, and what somebody without a past takes from its class."""

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import AssetKind, Mask, Matrix, Panel, Rows
from quantlab.rolling import trailing


def ended_variance(panel: Panel, horizon: int) -> Matrix:
    """[T, N] variance of the horizon that ends at each row, scaled up when some session has no range.

    It is `future_variance` seen from the day when it is known. That function also counts the few prices of a company
    that has gone as a whole horizon, but nobody knows that it has gone until some sessions later.
    """
    return horizon * trailing(panel.variance, horizon, least=(horizon // 2 + 0.5) / horizon)


def resolved(origins: Rows, horizon: int) -> Rows:
    """[O] how many of the first origins have ended their horizon at each one."""
    return np.searchsorted(origins, origins - horizon, side="right").astype(np.int64)


def with_class(own: Matrix, panel: Panel, origins: Rows) -> Matrix:
    """[O, N, K] the same numbers, and the mean of its class, stocks or funds, for the assets that have none.

    Only the members of that day count. The panel also has columns of companies that enter later, and that is news.
    """
    whole = own.copy()
    member: Mask = panel.members[origins]
    has: Mask = np.isfinite(own).all(-1)
    for kind in AssetKind:
        there: NDArray[np.bool_] = np.asarray([each is kind for each in panel.kinds], np.bool_)
        giving = member & has & there
        many = giving.sum(1)
        total = np.where(giving[..., None], own, 0.0).sum(1)
        mean = np.divide(total, many[:, None], out=np.full(total.shape, np.nan), where=many[:, None] > 0)
        whole = np.where((there & ~has)[..., None], mean[:, None], whole)
    return whole
