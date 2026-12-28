"""Who may import whom, read from the source, and what the command line has to do without."""

import ast
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import quantlab

PACKAGE = Path(quantlab.__file__).parent
HEAVY = {
    "arch", "catboost", "chronos", "lightgbm", "sklearn", "statsmodels", "timesfm", "torch", "transformers", "uni2ts",
    "xgboost",
}  # fmt: skip
STRANGERS = {
    "models": {"evaluation", "confirmatory", "reporting"},  # a model does not know how it is scored
    "evaluation": {"models", "training", "portfolio"},  # and a score does not know who spoke, or what it earned
}


def running(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes that run when the module is loaded: not the ones inside a function."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        if isinstance(child, ast.If) and "TYPE_CHECKING" in ast.unparse(child.test):
            yield from (inner for other in child.orelse for inner in (other, *running(other)))
            continue
        yield child
        yield from running(child)


def imported(nodes: Iterator[ast.AST], package: str) -> set[str]:
    """Full names. `from a import b` gives a and a.b, because b may be a module."""
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            above = package.split(".")[: 1 - node.level or None] if node.level else []
            base = ".".join([*above, *([node.module] if node.module else [])])
            names |= {base} | {f"{base}.{alias.name}" for alias in node.names}
    return names


def broken_rules(package: Path) -> set[str]:
    """What the sources of the folder do against the rules, with the module that does it."""
    found: set[str] = set()
    at_load: dict[str, set[str]] = {}
    pending: list[str] = []  # what the command line loads before it knows what it is asked for, and what orders share
    for file in package.rglob("*.py"):
        parts = ["quantlab", *file.relative_to(package).with_suffix("").parts]
        inside = parts[:-1]
        module = ".".join(inside if parts[-1] == "__init__" else parts)
        tree = ast.parse(file.read_text(encoding="utf-8"))
        ours = {
            tuple(name.split(".")[1:2])
            for name in imported(ast.walk(tree), ".".join(inside))
            if name.startswith("quantlab.")
        }
        area = parts[1]
        if area == "contracts" and ours - {("contracts",)}:
            found.add(f"{module}: the contracts import nothing else of the package")
        found |= {f"{module}: {area} does not import {other}" for (other,) in ours if other in STRANGERS.get(area, ())}
        at_load[module] = imported(running(tree), ".".join(inside))
        if len(parts) == 2 or area in {"commands", "contracts"}:
            pending.append(module)
    seen: set[str] = set()
    while pending:
        module = pending.pop()
        if module in seen or module not in at_load:
            continue
        seen.add(module)
        pending += [*at_load[module], module.rpartition(".")[0]]
        found |= {
            f"{module}: {library} is only loaded by who needs it"
            for library in HEAVY & {name.partition(".")[0] for name in at_load[module]}
        }
    return found


def test_the_package_keeps_the_rules() -> None:
    assert broken_rules(PACKAGE) == set()


@pytest.mark.parametrize(
    ("file", "line", "rule"),
    [
        ("contracts/panel.py", "from quantlab import config", "contracts import nothing"),
        ("contracts/panel.py", "from ..sessions import instant", "contracts import nothing"),
        (
            "models/reference/ewma.py",
            "from quantlab.evaluation.losses import qlike",
            "models does not import evaluation",
        ),
        ("models/reference/ewma.py", "import quantlab.confirmatory", "models does not import confirmatory"),
        (
            "models/reference/ewma.py",
            "def late():\n    from quantlab import reporting",
            "models does not import reporting",
        ),
        ("evaluation/losses.py", "from quantlab.models import get", "evaluation does not import models"),
        ("evaluation/losses.py", "import quantlab.training", "evaluation does not import training"),
        ("evaluation/losses.py", "from quantlab import portfolio", "evaluation does not import portfolio"),
        ("commands/run.py", "import torch", "torch is only loaded"),
        ("commands/_results.py", "from quantlab.training import forecaster", "torch is only loaded"),
        (
            "workspace.py",
            "try:\n    from sklearn import linear_model\nexcept ImportError:\n    pass",
            "sklearn is only",
        ),
        ("contracts/panel.py", "import lightgbm as lgb", "lightgbm is only loaded"),
    ],
)
def test_a_forbidden_import_is_found(tmp_path: Path, file: str, line: str, rule: str) -> None:
    copy = shutil.copytree(PACKAGE, tmp_path / "quantlab", ignore=shutil.ignore_patterns("__pycache__"))
    with (copy / file).open("a", encoding="utf-8") as source:
        source.write(f"\n\n{line}\n")
    found = broken_rules(copy)
    assert any(rule in what for what in found), found


def test_who_adapts_a_library_may_load_it_and_a_function_may_wait(tmp_path: Path) -> None:
    copy = shutil.copytree(PACKAGE, tmp_path / "quantlab", ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "models/trees/invented.py").write_text("import xgboost\n")
    with (copy / "workspace.py").open("a", encoding="utf-8") as source:
        source.write("\n\ndef late():\n    import torch\n\nif TYPE_CHECKING:\n    import arch\n")
    assert broken_rules(copy) == set()


WITHOUT = f"""
import sys

class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {sorted(HEAVY)}:
            raise ModuleNotFoundError(f"there is no {{name}} here", name=name)

sys.meta_path.insert(0, Missing())
from quantlab.cli import main
sys.exit(main(sys.argv[1:]))
"""


@pytest.mark.parametrize("order", [["--help"], ["run", "--help"], ["demo"]], ids=" ".join)
def test_the_command_line_works_without_the_heavy_libraries(order: list[str]) -> None:
    done = subprocess.run([sys.executable, "-c", WITHOUT, *order], capture_output=True, text=True, check=False)
    assert (done.returncode, done.stderr) == (0, "")
    assert {"--help": "search", "run": "--span", "demo": "reference.log_har"}[order[0]] in done.stdout
