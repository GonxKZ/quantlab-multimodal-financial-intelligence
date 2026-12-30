"""Random forest of scikit-learn: averages of trees grown apart, each one on its own draw of rows."""

from pathlib import Path
from typing import Any, Self

import numpy as np
from pydantic import model_validator
from sklearn.ensemble import RandomForestRegressor

from quantlab.contracts.models import ModelCard
from quantlab.contracts.panel import Compact, Matrix
from quantlab.models.trees import _forests
from quantlab.models.trees._pooled import adapt


class Params(_forests.ForestParams):
    @model_validator(mode="after")
    def _only_means(self) -> Self:
        if self.target == "quantiles":
            raise ValueError("a leaf of this forest only keeps its mean: `trees.quantile_forest` keeps every outcome")
        return self


class RandomForest(_forests.Forest):
    def fit(self, x: Compact, y: Matrix, seed: int) -> Any:
        return _forests.grown(RandomForestRegressor, self.params, self.threads, x, y, seed)

    def answer(self, model: Any, x: Compact) -> Matrix:
        return np.asarray(model.predict(x), np.float64)[:, None]

    def read(self, place: Path) -> Any:
        return _forests.read(place)


SPEC = adapt(
    ModelCard(
        name="random_forest",
        family="tree",
        summary="Average of a hundred trees, each one grown on ten thousand rows of all assets",
    ),
    Params,
    RandomForest,
    smoke=Params(trees=5, rows_per_tree=500, least_rows=10),
)
