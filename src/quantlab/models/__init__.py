"""Models, one module each. The module name is the name of the model: `trees.xgboost`."""

from typing import Any, cast

from pydantic import ValidationError

from quantlab.contracts.models import Component, ModelSpec
from quantlab.discovery import load
from quantlab.errors import ConfigError


def get(name: str) -> ModelSpec[Any]:
    return cast("ModelSpec[Any]", load("quantlab.models", name, ModelSpec))


def settle(model: Component) -> Component:
    """The same model with every default written out: what a run stores, compares and publishes."""
    try:
        params = get(model.name).params.model_validate(model.params)
    except ValidationError as error:
        raise ConfigError(f"{model.name}: {error}") from error
    return Component(name=model.name, params=params.model_dump(mode="json"))
