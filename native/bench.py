"""How many times faster the kernel fits a GARCH than `arch` and than SciPy, on this machine.

    make bench                                                       on invented windows
    python native/bench.py --windows real.npy --output result.json   on real ones

Every method fits the same window before anybody goes to the next one, on one thread. So whatever else the machine is
doing falls on all of them alike, and what matters is how many times longer the others take, not the milliseconds.
"""

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import Any, Literal

import numpy as np
from arch import arch_model
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import digamma, expit, gammaln

from quantlab import _native

type Series = NDArray[np.float64]
type Model = Literal["garch", "gjr"]
type Fit = Callable[[Series, Model], float]  # -> negative log likelihood of the best fit

STARTS = ((-3.0, 3.5, -2.5, 0.0, -5.0), (-3.9, 4.5, -3.0, 0.0, -5.0))
LIMITS = [(-30.0, 30.0)] * 5


def invented(count: int, length: int = 1000) -> Series:
    """One window of returns in each row, with what makes a fit difficult in real ones.

    Levels that change, isolated jumps, falls that weigh more, and shocks from forgotten the next day to endless.
    """
    rng = np.random.default_rng(11)
    persistence = rng.choice([0.2, 0.9, 0.98, 0.995], count)
    shocks = persistence * rng.choice([0.03, 0.1, 0.3, 0.9], count)
    tilt = rng.choice([0.5, 0.8, 1.0], count)
    nu = rng.choice([3.0, 5.0, 12.0], count)
    draws = rng.standard_t(nu, (length, count)) * np.sqrt((nu - 2) / nu)
    draws[rng.random(draws.shape) < 0.001] *= 8
    level = np.where(np.arange(length)[:, None] < rng.integers(100, length, count), 1.0, rng.choice([0.4, 1, 3], count))
    variance, returns = np.ones(count), np.empty((length, count))
    for t, draw in enumerate(draws):
        returns[t] = np.sqrt(variance) * draw
        weight = 2 * shocks * np.where(returns[t] < 0, tilt, 1 - tilt)
        variance = 1 - persistence + weight * returns[t] ** 2 + (persistence - shocks) * variance
    return (0.01 * returns * level).T


def kernel(window: Series, model: Model) -> float:
    return float(_native.fit_windows(window[None], tilted=model == "gjr")[0, 5])


def arch(window: Series, model: Model) -> float:
    size, o = window.std(), int(model == "gjr")
    fit = arch_model(window / size, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist="t", rescale=False).fit
    return float(len(window) * np.log(size) - fit(disp="off", show_warning=False).loglikelihood)


def scipy(window: Series, model: Model) -> float:
    """The likelihood with array operations, and the gradient that SciPy takes from differences."""
    return _scipy(window, model, exact=False)


def scipy_with_gradient(window: Series, model: Model) -> float:
    """The best that Python can do: the exact gradient, with the recursion of each derivative in a compiled filter."""
    return _scipy(window, model, exact=True)


def _scipy(window: Series, model: Model, *, exact: bool) -> float:
    size = np.sqrt(np.mean(window**2))

    def value(p: Series) -> Any:
        total, slope = scipy_likelihood(p, window / size, model, exact=exact)
        return (total, slope) if exact else total

    found = [minimize(value, start, jac=exact, method="L-BFGS-B", bounds=LIMITS).fun for start in STARTS]
    return float(min(found) + len(window) * np.log(size))


def scipy_likelihood(p: Series, returns: Series, model: Model, *, exact: bool) -> tuple[float, Series]:
    """The one that the kernel minimises, with the same free parameters, and its slope if it has to be exact."""
    omega, a, b, tail = np.exp(p[0]), expit(p[1]), expit(p[2]), expit(p[4])
    tilt = expit(p[3]) if model == "gjr" else 0.5
    persistence, nu = 0.99999 * a, 2.05 + 497.95 * tail
    shocks, room, c = persistence * b, nu - 2, (nu + 1) / 2
    beta, gain, loss = persistence - shocks, 2 * shocks * (1 - tilt), 2 * shocks * tilt

    squares = returns**2
    rises, falls = np.where(returns < 0, 0, squares), np.where(returns < 0, squares, 0)
    weights = 0.94 ** np.arange(min(75, len(squares)))
    before = weights @ squares[: len(weights)] / weights.sum()
    moved = np.r_[persistence * before, gain * rises[:-1] + loss * falls[:-1]]
    h = lfilter([1.0], [1.0, -beta], omega + moved)
    wide = h * room + squares
    tails = np.log(wide / (h * room)).sum()
    constant = gammaln(c) - gammaln(nu / 2) - 0.5 * np.log(np.pi * room)
    total = float(0.5 * np.log(h).sum() + c * tails - len(squares) * constant)
    if not exact:
        return total, np.empty(0)

    own = np.stack(
        [np.ones_like(h), np.r_[before / 2, rises[:-1]], np.r_[before / 2, falls[:-1]], np.r_[before, h[:-1]]]
    )
    d = lfilter([1.0], [1.0, -beta], own) @ ((0.5 * wide - c * squares) / (h * wide))
    along = 2 * (1 - tilt) * d[1] + 2 * tilt * d[2]
    slope = 0.5 * tails - c * (squares / wide).sum() / room
    slope -= len(squares) * 0.5 * (digamma(c) - digamma(nu / 2) - 1 / room)
    gradient = [
        d[0] * omega,
        persistence * (1 - a) * (along * b + d[3] * (1 - b)),
        shocks * (1 - b) * (along - d[3]),
        2 * shocks * tilt * (1 - tilt) * (d[2] - d[1]) if model == "gjr" else 0.0,
        slope * 497.95 * tail * (1 - tail),
    ]
    return total, np.array(gradient)


METHODS: dict[str, Fit] = {
    "kernel": kernel,
    "arch": arch,
    "scipy": scipy,
    "scipy with gradient": scipy_with_gradient,
}


def machine() -> dict[str, float]:
    """What the machine is doing now. It says how many watts only where the driver of the graphics part tells them."""
    clocks = [
        int(file.read_text()) for file in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")
    ]
    watts = [
        int(file.read_text()) / 1e6
        for file in Path("/sys/class/hwmon").glob("hwmon*/power1_average")
        if file.with_name("name").read_text().strip() == "amdgpu"
    ]
    return {"load": os.getloadavg()[0], "mhz": median(clocks or [0]) / 1000, "watts": max(watts, default=0)}


def measure(windows: Series, model: Model) -> dict[str, Any]:
    """Milliseconds of each method, how many times those of the kernel, and who found the better likelihood."""
    names = list(METHODS)
    wall, cpu = dict.fromkeys(names, 0.0), dict.fromkeys(names, 0.0)
    said: dict[str, list[float]] = {name: [] for name in names}
    for turn, window in enumerate(windows):
        for name in names[turn % len(names) :] + names[: turn % len(names)]:  # nobody is always the first
            begin, busy = time.perf_counter(), time.process_time()
            said[name].append(METHODS[name](window, model))
            wall[name] += time.perf_counter() - begin
            cpu[name] += time.process_time() - busy
    best = np.min([said[name] for name in names], 0)
    return {
        name: {
            "wall_ms": round(1000 * wall[name] / len(windows), 3),
            "processor_ms": round(1000 * cpu[name] / len(windows), 3),
            "times_the_kernel": round(cpu[name] / cpu["kernel"], 1),
            "times_the_kernel_by_the_clock": round(wall[name] / wall["kernel"], 1),
            "windows_a_tenth_worse_than_the_best": int((np.array(said[name]) - best > 0.1).sum()),
        }
        for name in names
    }


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="time the native kernel against arch and SciPy, on one thread")
    parser.add_argument(
        "--windows", type=Path, help="a .npy file with one window of returns per row; invented without it"
    )
    parser.add_argument("--count", type=int, default=100, help="how many windows (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="where to write the result as JSON")
    chosen = parser.parse_args(arguments)
    windows = invented(chosen.count) if chosen.windows is None else np.load(chosen.windows)[: chosen.count]
    for fit in METHODS.values():
        fit(windows[0], "gjr")  # what the first call loads is nobody's time
    before = machine()
    result = {
        "windows": len(windows),
        "sessions": windows.shape[1],
        "real": chosen.windows is not None,
        "models": {"garch": measure(windows, "garch"), "gjr": measure(windows, "gjr")},
        "machine": {"before": before, "after": machine(), "processor": _processor()},
        "versions": {"python": platform.python_version()} | {p: version(p) for p in ("arch", "numpy", "scipy")},
    }
    text = json.dumps(result, indent=2)
    print(text)
    if chosen.output:
        chosen.output.parent.mkdir(parents=True, exist_ok=True)
        chosen.output.write_text(text + "\n", encoding="utf-8")
    return 0


def _processor() -> str:
    lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), platform.machine())


if __name__ == "__main__":
    raise SystemExit(main())
