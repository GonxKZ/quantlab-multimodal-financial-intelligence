cat > /tmp/speed.py <<'PY'
import time, numpy as np
from quantlab import postprocess, sessions
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import AssetKind, Panel
T, N = 1400, 760
rng = np.random.default_rng(0)
days, closes = sessions.between(sessions.FIRST, sessions.LAST)
r = rng.standard_t(4, (T, N)) * .01
z = np.zeros((1, 1))
z = np.broadcast_to(np.zeros(1), (T, N))
panel = Panel(sessions=days[:T], closes=closes[:T], assets=tuple(map(str, range(N))), symbols=tuple(map(str, range(N))), kinds=(AssetKind.STOCK,)*N, market=0, rank=np.ones((T, N), np.int16), variance=r**2, returns=r, overnight=z, dollar_volume=z, quality=np.zeros((T, N), np.uint16), features={}, documents={}, version="")
f = Forecast(origins=np.arange(T), horizons=(1, 5, 21), cleanliness=np.full(T, "A"), variance=np.full((T, N, 3), 1e-4, np.float32))
for name in ("level", "filtered_history", "conformal"):
    clock = time.perf_counter()
    f = postprocess.get(name).build({})(f, panel)
    print(name, round(time.perf_counter() - clock, 1), "s for", T, "origins and", N, "assets")
PY
uv run --no-sync python /tmp/speed.py
