"""Find components by module name, so that adding one never touches a shared file.

`trees.xgboost` under `quantlab.models` is the module `quantlab.models.trees.xgboost`, and its public name is `SPEC`.
Modules whose name starts with an underscore are helpers.
"""

from importlib import import_module
from pkgutil import iter_modules

from quantlab.errors import UnknownNameError


def names(package: str) -> tuple[str, ...]:
    """Names of the components under `package`, without importing any of them."""

    def walk(path: list[str], prefix: str) -> list[str]:
        found: list[str] = []
        for module in iter_modules(path):
            if module.name.startswith("_"):
                continue
            if module.ispkg:
                found += walk([f"{folder}/{module.name}" for folder in path], f"{prefix}{module.name}.")
            else:
                found.append(prefix + module.name)
        return found

    return tuple(sorted(walk(list(import_module(package).__path__), "")))


def load[T](package: str, name: str, kind: type[T]) -> T:
    """Import one component and check that it is what its folder promises."""
    if name not in names(package):
        raise UnknownNameError(f"'{name}' is not in {package}; there are: {', '.join(names(package)) or 'none'}")
    spec: object = getattr(import_module(f"{package}.{name}"), "SPEC", None)
    if not isinstance(spec, kind):
        raise TypeError(f"{package}.{name} must define SPEC as a {kind.__name__}")
    return spec
