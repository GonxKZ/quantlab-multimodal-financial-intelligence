"""With what a run was made: the code that it goes through, its commit and the machine."""

import ast
import hashlib
import platform
import re
import resource
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, requires, version
from importlib.util import find_spec, resolve_name
from pathlib import Path

from quantlab import files
from quantlab.contracts.models import Runtime
from quantlab.contracts.runs import Hardware


def code(*roots: str) -> str:
    """Digest of some modules and of all that they import from their own package."""
    whole = hashlib.sha256()
    for name, file in sorted(modules(*roots).items()):
        whole.update(f"{name} {hashlib.sha256(_content(file)).hexdigest()}\n".encode())
    return whole.hexdigest()


def modules(*roots: str) -> dict[str, Path]:
    """File of each module that `roots` need, themselves included, whether they import it at once or later."""
    found: dict[str, Path] = {}
    pending = list(roots)
    while pending:
        name = pending.pop()
        file = None if name in found else _file(name)
        if file is None:
            continue
        found[name] = file
        folder = name.rpartition(".")[0]
        pending.append(folder or name)
        if file.suffix == ".py":
            near = name if file.name == "__init__.py" else folder
            pending += [other for other in _imports(file, near) if other.partition(".")[0] == name.partition(".")[0]]
    return found


def _file(name: str) -> Path | None:
    """None for a name that is not a module: `from a.b import c` does not say whether `c` is one.

    It looks at the folders and imports nothing, because one of those modules may take half a minute to load.
    """
    top, *rest = name.split(".")
    spec = find_spec(top)
    for folder in (spec.submodule_search_locations if spec else None) or ():
        place = Path(folder, *rest)
        for file in (place / "__init__.py", place.with_suffix(".py"), *place.parent.glob(f"{place.name}.*.so")):
            if file.is_file():
                return file
    return None


@cache
def _content(file: Path) -> bytes:
    """What it said when this process first looked: an edit during a long search does not reach the code in memory."""
    return file.read_bytes()


def _imports(file: Path, package: str) -> Iterator[str]:
    """Whole names of what it imports: `package` is where a relative one starts."""
    for node in ast.walk(ast.parse(_content(file))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            origin = resolve_name("." * node.level + (node.module or ""), package)
            yield origin
            yield from (f"{origin}.{alias.name}" for alias in node.names)


@dataclass(frozen=True, slots=True)
class Checkout:
    commit: str | None = None
    clean: bool = False
    lock_sha256: str | None = None


def checkout(file: Path = Path(__file__)) -> Checkout:
    """State of the repository that tracks `file`. An installed package has none, whatever folder it is in."""

    def git(*arguments: str) -> str | None:
        done = subprocess.run(  # noqa: S603 - the arguments are the ones below
            ["git", "-C", str(file.parent), *arguments],  # noqa: S607 - wherever the person has it
            capture_output=True,
            text=True,
            check=False,
        )
        return done.stdout.strip() if done.returncode == 0 else None

    try:
        if git("ls-files", "--error-unmatch", file.name) is None:
            return Checkout()
    except FileNotFoundError:  # there is no Git
        return Checkout()
    lock = Path(git("rev-parse", "--show-toplevel") or ".") / "uv.lock"
    return Checkout(
        commit=git("rev-parse", "HEAD"),
        clean=git("status", "--porcelain") == "",
        lock_sha256=files.sha256(lock) if lock.exists() else None,
    )


def hardware(runtime: Runtime) -> Hardware:
    """The machine, and the most memory that this process has used so far."""
    described = Path("/proc/cpuinfo")
    model = re.search(r"model name\s*: (.+)", described.read_text()) if described.exists() else None
    gpu, peak = None, None
    if runtime.device == "cuda":
        from quantlab.training import _tensors  # noqa: PLC0415 - half a minute to load, and only this case needs it

        gpu, peak = _tensors.card()
    driver = Path("/proc/driver/nvidia/version")
    number = re.search(r"\d+\.\d+(\.\d+)?", driver.read_text()) if gpu and driver.exists() else None
    return Hardware(
        cpu=model[1] if model else platform.processor() or platform.machine(),
        threads=runtime.threads,
        gpu=gpu,
        driver=number[0] if number else None,
        versions=_versions(),
        peak_ram_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        peak_gpu_mib=peak,
    )


@cache
def _versions() -> dict[str, str]:
    """Python and every library that the package asks for and is installed."""
    found = {"python": platform.python_version()}
    for requirement in requires("quantlab") or ():
        name = re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0]
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found
