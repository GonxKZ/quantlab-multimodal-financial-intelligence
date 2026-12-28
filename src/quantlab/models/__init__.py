"""Models, one module each. The module name is the name of the model: `trees.xgboost`."""

from typing import Any, cast

from quantlab.contracts.models import Component, ModelSpec
from quantlab.discovery import load


def get(name: str) -> ModelSpec[Any]:
    return cast("ModelSpec[Any]", load("quantlab.models", name, ModelSpec))


def settle(model: Component) -> Component:
    """The same model with every default written out: what a run stores, compares and publishes."""
    return Component(
        name=model.name, params=get(model.name).params.model_validate(model.params).model_dump(mode="json")
    )
