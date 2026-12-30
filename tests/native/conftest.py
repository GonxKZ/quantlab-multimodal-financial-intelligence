import importlib
import importlib.util
import os
from types import ModuleType

import pytest


@pytest.fixture(scope="session")
def native() -> ModuleType:
    """The kernel inside the package, or the one that CTest has just built with sanitizers."""
    file = os.environ.get("QUANTLAB_NATIVE")
    if file is None:
        return importlib.import_module("quantlab._native")
    spec = importlib.util.spec_from_file_location("_native", file)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
