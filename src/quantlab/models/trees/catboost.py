"""CatBoost: boosted trees where every split of a level asks the same."""

from importlib import import_module
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import Field

from quantlab.contracts.models import ModelCard, Precision
from quantlab.contracts.panel import Compact, Matrix
from quantlab.models.trees._pooled import GRID, BoostedParams, Quantity, adapt

library: Any = import_module("catboost")  # it has no types

LOSS: Final[dict[Quantity, str]] = {
    # it has no gamma, which is Tweedie with a power of 2, and it accepts anything below that
    "variance": "Tweedie:variance_power=1.999",
    "return": "RMSE",
    "quantiles": f"MultiQuantile:alpha={','.join(map(str, GRID))}",
}


class Params(BoostedParams):
    depth: int = Field(default=6, ge=1, le=16)
    shrinkage: float = Field(default=3.0, ge=0)  # rows with nothing to say that are added to each leaf


class CatBoost:
    precision: Precision = "float64"

    def __init__(self, params: Params, threads: int) -> None:
        self.params, self.threads = params, threads

    def fit(self, x: Compact, y: Matrix, seed: int) -> Any:
        model = library.CatBoostRegressor(
            loss_function=LOSS[self.params.target],
            iterations=self.params.trees,
            learning_rate=self.params.learning_rate,
            depth=self.params.depth,
            l2_leaf_reg=self.params.shrinkage,
            bootstrap_type="Bernoulli",
            subsample=self.params.row_share,
            rsm=self.params.column_share,
            random_seed=seed,
            thread_count=self.threads,
            allow_writing_files=False,
            logging_level="Silent",
        )
        return model.fit(x, y)

    def answer(self, model: Any, x: Compact) -> Matrix:
        kind = "Exponent" if self.params.target == "variance" else "RawFormulaVal"
        said = model.predict(x, prediction_type=kind, thread_count=self.threads)
        return np.asarray(said, np.float64).reshape(len(x), -1)

    def leaves(self, model: Any) -> int:
        return len(model.get_leaf_values())

    def write(self, model: Any, place: Path) -> None:
        model.save_model(str(place.with_suffix(".cbm")))

    def read(self, place: Path) -> Any:
        return library.CatBoostRegressor().load_model(str(place.with_suffix(".cbm")))


SPEC = adapt(
    ModelCard(
        name="catboost",
        family="tree",
        summary="Boosted symmetric trees common to all assets, with a Tweedie loss almost equal to the one of a gamma",
        sources=("https://arxiv.org/abs/1706.09516",),
    ),
    Params,
    CatBoost,
    smoke=Params(trees=5, depth=2),
)
