"""CTest names the kernel that it has just built with sanitizers, and it takes the place of the one in the package."""

import importlib.util
import os
import sys

if (file := os.environ.get("QUANTLAB_NATIVE")) is not None:
    spec = importlib.util.spec_from_file_location("quantlab._native", file)
    assert spec is not None
    assert spec.loader is not None
    sys.modules[spec.name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
