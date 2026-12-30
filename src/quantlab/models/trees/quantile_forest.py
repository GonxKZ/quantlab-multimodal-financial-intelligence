"""Quantile regression forest: the same trees, but each leaf keeps the outcomes that fell in it."""

from pathlib import Path
from typing import Any, Final

import numpy as np
from quantile_forest import RandomForestQuantileRegressor

from quantlab.contracts.models import ModelCard
from quantlab.contracts.panel import Compact, Matrix
from quantlab.models.trees import _forests
from quantlab.models.trees._pooled import GRID, adapt

TRUSTED: Final = (
    *_forests.TRUSTED,
    "quantile_forest._quantile_forest.RandomForestQuantileRegressor",
    "quantile_forest._quantile_forest_fast.QuantileForest",
)


class QuantileForest(_forests.Forest):
    def fit(self, x: Compact, y: Matrix, seed: int) -> Any:
        # by default a leaf only keeps one outcome, and a hundred of them have no quantile of 0.25 %
        return _forests.grown(
            RandomForestQuantileRegressor, self.params, self.threads, x, y, seed, max_samples_leaf=None
        )

    def answer(self, model: Any, x: Compact) -> Matrix:
        if self.params.target == "quantiles":
            return np.asarray(model.predict(x, quantiles=list(GRID)), np.float64)
        return np.asarray(model.predict(x, quantiles="mean"), np.float64)[:, None]

    def read(self, place: Path) -> Any:
        model = _forests.read(place, TRUSTED)
        if not _closed(model):
            raise ValueError(f"{place}: a leaf points out of the outcomes, so this file was not written by the model")
        return model


def _closed(model: Any) -> bool:
    """Whether every leaf leads to outcomes that exist: the library looks for them without checking."""
    kept = model.forest_
    trees, leaves, rows = (np.asarray(part) for part in (kept.tree_offsets, kept.leaf_offsets, kept.y_train_indices))
    return bool(
        trees[0] == 0
        and len(leaves) == len(model.estimators_)
        and all(member.tree_.node_count < leaves.shape[1] for member in model.estimators_)
        and (leaves[:, 0] == 0).all()
        and (np.diff(leaves, axis=1) >= 0).all()
        and (leaves[:, -1] == np.diff(trees)).all()
        and ((rows >= 1) & (rows <= np.asarray(kept.y_train).shape[1])).all()
    )


SPEC = adapt(
    ModelCard(
        name="quantile_forest",
        family="tree",
        summary="Random forest whose leaves keep every outcome: it gives a whole distribution with one fit",
    ),
    _forests.ForestParams,
    QuantileForest,
    smoke=_forests.ForestParams(trees=5, rows_per_tree=500, least_rows=10),
)
