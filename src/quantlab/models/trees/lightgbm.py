"""LightGBM: boosted trees that grow by the leaf that gains most. Each quantile needs its own."""

from pathlib import Path
from typing import Any, Final

import lightgbm as lgb
import numpy as np
from pydantic import Field

from quantlab.contracts.models import ModelCard, Precision
from quantlab.contracts.panel import Compact, Matrix
from quantlab.models.trees._pooled import GRID, BoostedParams, Quantity, adapt

LOSS: Final[dict[Quantity, tuple[dict[str, Any], ...]]] = {
    "variance": ({"objective": "gamma"},),
    "return": ({"objective": "regression"},),
    "quantiles": tuple({"objective": "quantile", "alpha": level} for level in GRID),
}


class Params(BoostedParams):
    leaves: int = Field(default=31, ge=2)
    least_rows: int = Field(default=300, ge=1)  # in a leaf


class LightGBM:
    precision: Precision = "float64"

    def __init__(self, params: Params, threads: int) -> None:
        self.params, self.threads = params, threads

    def fit(self, x: Compact, y: Matrix, seed: int) -> tuple[lgb.Booster, ...]:
        settings = {
            "num_leaves": self.params.leaves,
            "min_data_in_leaf": self.params.least_rows,
            "learning_rate": self.params.learning_rate,
            "bagging_fraction": self.params.row_share,
            "bagging_freq": 1,
            "feature_fraction": self.params.column_share,
            "num_threads": self.threads,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,  # otherwise it chooses by the clock, and the last bit goes with the choice
            "verbosity": -1,
        }
        data = lgb.Dataset(x, y)
        return tuple(
            lgb.train(settings | loss, data, self.params.trees)  # pyright: ignore[reportUnknownMemberType]
            for loss in LOSS[self.params.target]
        )

    def answer(self, model: tuple[lgb.Booster, ...], x: Compact) -> Matrix:
        return np.stack([np.asarray(part.predict(x, num_threads=self.threads), np.float64) for part in model], -1)

    def leaves(self, model: tuple[lgb.Booster, ...]) -> int:
        lines = (line for part in model for line in part.model_to_string().splitlines())
        return sum(int(line.removeprefix("num_leaves=")) for line in lines if line.startswith("num_leaves="))

    def write(self, model: tuple[lgb.Booster, ...], place: Path) -> None:
        for number, part in enumerate(model):
            part.save_model(f"{place}_{number:02d}.txt")

    def read(self, place: Path) -> tuple[lgb.Booster, ...]:
        count = len(LOSS[self.params.target])
        return tuple(lgb.Booster(model_file=f"{place}_{number:02d}.txt") for number in range(count))


SPEC = adapt(
    ModelCard(
        name="lightgbm",
        family="tree",
        summary="Boosted trees common to all assets that grow leaf by leaf, with the loss of a gamma for the variance",
    ),
    Params,
    LightGBM,
    smoke=Params(trees=5, leaves=4, least_rows=20),
)
