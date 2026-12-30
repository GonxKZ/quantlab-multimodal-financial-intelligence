"""Numbers that a model learned for each asset: how they are stored, and how they find their asset in another panel."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.panel import Compact, Matrix, Panel, Rows

type Numbers = NDArray[np.float64]


def align(values: Numbers, assets: tuple[str, ...], panel: Panel) -> Numbers:
    """One row for each asset of the panel. Who was not there when the model was fitted gets NaN, and has no forecast.

    A panel built on another day has other columns, and the coefficients of one company are not those of its neighbour.
    """
    if assets == panel.assets:
        return values
    row = {asset: k for k, asset in enumerate(assets)}
    stranger = np.full((1, *values.shape[1:]), np.nan)
    return np.concatenate([values, stranger])[[row.get(asset, len(assets)) for asset in panel.assets]]


def since(panel: Panel, last: np.datetime64, origins: Rows) -> int:
    """Row of the last session that a model has seen. From there it follows the prices up to each origin."""
    row = panel.locate(last)
    if row < 0 or panel.sessions[row] != last or origins[0] < row:
        raise ValueError(f"a model that has seen {last} needs a panel that includes it, and origins that come later")
    return row


def lowest(past: Matrix, quantile: float) -> Numbers:
    """[N] what replaces a variance of zero before a logarithm: a low quantile of the positive ones."""
    positive = np.where(past > 0, past, np.nan)
    known = np.where(np.isfinite(positive).any(0), positive, 1e-8)
    return np.asarray(np.nanquantile(known, quantile, axis=0), np.float64)


def said(
    origins: Rows,
    horizons: tuple[int, ...],
    variance: Numbers | None = None,
    mean: Numbers | None = None,
    degrees: Numbers | None = None,
) -> Forecast:
    """The forecast of a model fitted here, on data before each origin. Every array is [O, N, H]."""

    def compact(values: Numbers | None) -> Compact | None:
        return None if values is None else values.astype(np.float32)

    clean = np.full(len(origins), Cleanliness.BUILT.value)
    return Forecast(origins, horizons, clean, compact(variance), compact(mean), compact(degrees))


def store(folder: Path, document: Mapping[str, Any], arrays: Mapping[str, Numbers]) -> None:
    np.savez(folder / "model.npz", allow_pickle=False, **arrays)
    (folder / "model.json").write_text(json.dumps(document))


def load(folder: Path) -> tuple[dict[str, Any], dict[str, Numbers]]:
    with np.load(folder / "model.npz", allow_pickle=False) as arrays:
        return json.loads((folder / "model.json").read_text()), {name: arrays[name] for name in arrays.files}
