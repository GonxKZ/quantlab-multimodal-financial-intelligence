"""The variables of the whole study fit in memory: 759 assets and 2,000 sessions, all of them held at once."""

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

from quantlab import discovery, sessions
from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import AssetKind, Compact, Panel
from quantlab.contracts.tables import MemoryTables

ASSETS, LENGTH, PLACES = 759, 2000, 345


def invented() -> Panel:
    """Numbers without any relation: here only their size matters."""
    rng = np.random.default_rng(0)
    days, closes = (moments[:LENGTH] for moments in sessions.between(date(2010, 1, 4), date(2018, 12, 31)))
    shape = (LENGTH, ASSETS)
    size = 0.01 * np.exp(rng.normal(0, 0.5, shape))
    returns = size * rng.standard_normal(shape)
    names = tuple(f"S{column:03d}" for column in range(ASSETS))
    return Panel(
        sessions=days,
        closes=closes,
        assets=names,
        symbols=names,
        kinds=(AssetKind.ETF, *[AssetKind.STOCK] * (ASSETS - 1)),
        market=0,
        rank=np.where(np.arange(ASSETS) <= PLACES, np.arange(ASSETS), 0).astype(np.int16) * np.ones(shape, np.int16),
        variance=size**2,
        returns=returns,
        overnight=returns / 2,
        dollar_volume=np.exp(rng.normal(16, 1, shape)),
        quality=np.zeros(shape, np.uint16),
        features={},
        documents={},
        version="invented",
    )


def most_memory() -> int:
    """Bytes that this process held at its worst moment, after computing and keeping every variable of the market."""
    panel, kept = invented(), dict[str, Compact]()
    for name in discovery.names("quantlab.features"):
        if name.startswith("market."):
            spec = discovery.load("quantlab.features", name, FeatureSpec)
            kept |= {f"{name}.{label}": values for label, values in spec.compute(panel, MemoryTables({}, "0")).items()}
    assert all(values.shape == (LENGTH, ASSETS) for values in kept.values())
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines())
    return 1024 * int(status["VmHWM"].split()[0])


def test_every_variable_of_the_study_fits_in_three_gigabytes() -> None:
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True, check=True)
    assert 0.2e9 < int(done.stdout) < 3e9  # 49 variables take 300 MB: with less, something was not computed


if __name__ == "__main__":
    print(most_memory())
