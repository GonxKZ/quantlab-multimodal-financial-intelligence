"""A file that did not come out of the model is refused before it says anything."""

from collections import UserList
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import skops.io
from skops.io.exceptions import UntrustedTypesFoundException

from quantlab import models
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Panel

FORESTS = ("random_forest", "quantile_forest")


@pytest.fixture(params=FORESTS)
def stored(panel: Panel, tmp_path: Path, request: pytest.FixtureRequest) -> tuple[str, Path]:
    spec = models.get(f"trees.{request.param}")
    model = spec.create(spec.smoke, Runtime())
    model.fit(panel.until(499), FitWindow(0, 499), HORIZONS, 0)
    model.save(tmp_path)
    return f"trees.{request.param}", tmp_path


def altered(folder: Path, change: Any) -> None:
    """The same file, with one thing changed by somebody who knows the format."""
    file = folder / "ahead_1.skops"
    inside = skops.io.load(file, trusted=skops.io.get_untrusted_types(file=file))
    change(inside)
    skops.io.dump(inside, file)


def test_a_type_out_of_the_list_is_refused(stored: tuple[str, Path]) -> None:
    name, folder = stored

    def plant(model: Any) -> None:
        model.verbose = UserList([1])  # harmless, but nobody wrote it in the list

    altered(folder, plant)
    with pytest.raises(UntrustedTypesFoundException, match=r"collections\.UserList"):
        models.get(name).read(folder, Runtime())


@pytest.mark.parametrize(
    ("field", "value"), [("left_child", 10**6), ("right_child", 0), ("feature", 10**6), ("feature", -5)]
)
def test_a_tree_that_points_out_of_itself_is_refused(stored: tuple[str, Path], field: str, value: int) -> None:
    """skops only checks types, and scikit-learn would read whatever memory is there."""
    name, folder = stored

    def plant(model: Any) -> None:
        tree = model.estimators_[2].tree_
        state = tree.__getstate__()
        state["nodes"] = state["nodes"].copy()
        state["nodes"][field][0] = value
        tree.__setstate__(state)

    altered(folder, plant)
    with pytest.raises(ValueError, match="points out of itself"):
        models.get(name).read(folder, Runtime())


@pytest.mark.parametrize("part", ["y_train_indices", "leaf_offsets", "tree_offsets"])
def test_a_leaf_that_points_out_of_the_outcomes_is_refused(panel: Panel, tmp_path: Path, part: str) -> None:
    spec = models.get("trees.quantile_forest")
    model = spec.create(spec.smoke, Runtime())
    model.fit(panel.until(499), FitWindow(0, 499), HORIZONS, 0)
    model.save(tmp_path)

    def plant(forest: Any) -> None:
        kept = forest.forest_
        parts = {name: np.array(getattr(kept, name)) for name in ("tree_offsets", "leaf_offsets", "y_train_indices")}
        parts[part].flat[1] = 10**6 if part != "tree_offsets" else -7
        forest.forest_ = type(kept)(np.array(kept.y_train), **parts)

    altered(tmp_path, plant)
    with pytest.raises(ValueError, match="points out of the outcomes"):
        spec.read(tmp_path, Runtime())
