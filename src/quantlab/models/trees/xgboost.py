"""XGBoost: trees grown one after another, each one on the error that the others leave."""

from pathlib import Path
from typing import Any, Final

import numpy as np
import xgboost as xgb
from pydantic import Field

from quantlab.contracts.models import ModelCard, Precision
from quantlab.contracts.panel import Compact, Matrix
from quantlab.models.trees._pooled import GRID, BoostedParams, Quantity, adapt

LOSS: Final[dict[Quantity, dict[str, Any]]] = {
    "variance": {"objective": "reg:gamma"},  # up to a constant, half the loss of a gamma is QLIKE
    "return": {"objective": "reg:squarederror"},
    "quantiles": {"objective": "reg:quantileerror", "quantile_alpha": list(GRID)},
}


class Params(BoostedParams):
    leaves: int = Field(default=31, ge=2)
    least_rows: int = Field(default=300, ge=1)  # in a leaf, as the sum of second derivatives: with a gamma, about one


class XGBoost:
    precision: Precision = "float32"

    def __init__(self, params: Params, threads: int) -> None:
        self.params, self.threads = params, threads

    def fit(self, x: Compact, y: Matrix, seed: int) -> xgb.Booster:
        settings = LOSS[self.params.target] | {
            "tree_method": "hist",
            "grow_policy": "lossguide",
            "max_depth": 0,
            "max_leaves": self.params.leaves,
            "min_child_weight": self.params.least_rows,
            "eta": self.params.learning_rate,
            "subsample": self.params.row_share,
            "colsample_bytree": self.params.column_share,
            "nthread": self.threads,
            "seed": seed,
        }
        return xgb.train(settings, xgb.QuantileDMatrix(x, y, nthread=self.threads), self.params.trees)

    def answer(self, model: xgb.Booster, x: Compact) -> Matrix:
        return np.asarray(model.predict(xgb.DMatrix(x, nthread=self.threads)), np.float64).reshape(len(x), -1)

    def leaves(self, model: xgb.Booster) -> int:
        return sum(tree.count("leaf=") for tree in model.get_dump())

    def write(self, model: xgb.Booster, place: Path) -> None:
        model.save_model(place.with_suffix(".ubj"))

    def read(self, place: Path) -> xgb.Booster:
        return xgb.Booster({"nthread": self.threads}, model_file=place.with_suffix(".ubj"))


SPEC = adapt(
    ModelCard(
        name="xgboost",
        family="tree",
        summary="Boosted trees common to all assets, with the loss of a gamma for the variance",
        sources=("https://arxiv.org/abs/1603.02754",),
    ),
    Params,
    XGBoost,
    smoke=Params(trees=5, leaves=4, least_rows=20),
)
