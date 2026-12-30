uv sync --frozen --extra cpu --extra serve --quiet
r=0
uv run --no-sync ruff format --check src/quantlab/registry src/quantlab/monitoring src/quantlab/serving tests/registry tests/serving tests/monitoring || r=1
uv run --no-sync ruff check src/quantlab/registry src/quantlab/monitoring src/quantlab/serving tests/registry tests/serving tests/monitoring || r=1
uv run --no-sync pyright src/quantlab/registry src/quantlab/monitoring src/quantlab/serving tests/registry tests/serving tests/monitoring || r=1
uv run --no-sync pytest -q --maxfail=20 tests/registry tests/monitoring tests/serving -n 4 --durations=8 || r=1

cat > /tmp/probe.py <<'PROBE'
"""How wide the quantiles of the rehearsal have to be."""
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
import shutil, tempfile
import numpy as np
from quantlab import postprocess
from quantlab.config import Protocol, Settings, read
from quantlab.experiments import run_all
from quantlab.monitoring.rules import Rules
from quantlab.monitoring.watch import look
from quantlab.registry.enrol import register
from quantlab.registry.loaded import Loaded, load
from quantlab.registry.store import Registry
from quantlab.runs import RunStore
from quantlab.synthetic import invent
from quantlab.workspace import Workspace
R = Path("tests/serving/rehearsal")
postprocess.__path__.append(str(R / "steps"))
f = Path(tempfile.mkdtemp())
shutil.copytree(R / "configs", f / "configs")
s = Settings(configs=f / "configs", runs=f / "runs", registry=f / "registry", results=f / "results")
sp = Workspace(s, read(f / "configs/protocol.toml", Protocol), invent(date(2010, 1, 4), date(2016, 12, 30)).tables, RunStore(s.runs))
run_all(sp, sp.experiment("reference.log_har"), "B")
rg = Registry(s.registry)
register(sp, rg, sp.method("steady"), "B", "v", "me"); register(sp, rg, sp.method("reference.log_har"), "B", "r", "me")
base, ref = load(rg, "v", 1, sp), load(rg, "r", 1, sp)
rules = read(Path("configs/monitoring/thresholds.toml"), Rules)
class W(Loaded):
    def __init__(self, w): self.card, self.w = base.card, w
    def forecast(self, last):
        p, q = base.forecast(last); return p, replace(q, quantiles=(q.quantiles * self.w / 1.1).astype(np.float32))
for w in (0.7, 1.0, 1.05, 1.1, 1.15, 1.2):
    x = look(W(w), ref, rules, date(2014, 11, 3), date(2016, 6, 30))
    print(w, "alarms", [(a.session.isoformat(), a.horizon, a.fault, round(a.standings[0].covered, 3)) for a in x.alarms], "top", x.detector.max(0).round(1).tolist(), "covered", [None if t.covered is None else round(t.covered, 3) for t in x.standings])
PROBE
uv run --no-sync python /tmp/probe.py || r=1
exit $r
