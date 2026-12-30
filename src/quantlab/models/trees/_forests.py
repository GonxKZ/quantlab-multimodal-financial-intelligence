"""What the two forests share: their settings, and files that run no code and point nowhere outside themselves."""

from pathlib import Path
from typing import Any, Final

import numpy as np
import skops.io
from pydantic import Field

from quantlab.contracts.models import Precision
from quantlab.contracts.panel import Compact, Matrix
from quantlab.models.trees._pooled import PooledParams

TRUSTED: Final = ("sklearn.tree._tree.Tree",)  # what skops does not know; what it knows cannot run code


class ForestParams(PooledParams):
    trees: int = Field(default=100, ge=1)
    rows_per_tree: int = Field(default=10_000, ge=1)  # half of the rows cost four times more
    least_rows: int = Field(default=20, ge=1)  # in a leaf
    column_share: float = Field(default=1 / 3, gt=0, le=1)  # drawn for each split


def grown(kind: type[Any], params: ForestParams, threads: int, x: Compact, y: Matrix, seed: int, **more: object) -> Any:
    """A forest of scikit-learn, or of who follows its interface."""
    model = kind(
        n_estimators=params.trees,
        criterion="poisson" if params.target == "variance" else "squared_error",
        min_samples_leaf=params.least_rows,
        max_features=params.column_share,
        max_samples=min(params.rows_per_tree, len(y)),
        n_jobs=threads,
        random_state=seed,
        **more,
    ).fit(x, y)
    # several threads add the answers of the trees in any order, and the last bit changes from one time to the next
    return model.set_params(n_jobs=1)


def write(model: Any, place: Path) -> None:
    skops.io.dump(model, place.with_suffix(".skops"))


def read(place: Path, trusted: tuple[str, ...] = TRUSTED) -> Any:
    """It refuses any type out of `trusted`. The list is written here, never taken from the file."""
    file = place.with_suffix(".skops")
    model = skops.io.load(file, trusted=list(trusted))
    if not all(_closed(member.tree_, model.n_features_in_) for member in model.estimators_):
        raise ValueError(f"{file}: a tree points out of itself, so this file was not written by the model")
    return model


def _closed(tree: Any, variables: int) -> bool:
    """Whether each split asks for a variable that exists and leads to a later node.

    A type vouches for the code and not for its numbers, and scikit-learn follows these ones without looking.
    """
    left, right, asked = (np.asarray(values) for values in (tree.children_left, tree.children_right, tree.feature))
    splits = np.flatnonzero(left != -1)
    leads = all(((to[splits] > splits) & (to[splits] < tree.node_count)).all() for to in (left, right))
    return bool(leads and ((asked[splits] >= 0) & (asked[splits] < variables)).all())


class Forest:
    """Averages of trees: what is common to the forest of means and to the one that keeps the outcomes."""

    precision: Precision = "float64"

    def __init__(self, params: ForestParams, threads: int) -> None:
        self.params, self.threads = params, threads

    def leaves(self, model: Any) -> int:
        return sum(int(member.get_n_leaves()) for member in model.estimators_)

    def write(self, model: Any, place: Path) -> None:
        write(model, place)
