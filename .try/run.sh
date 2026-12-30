uv sync --frozen --extra cpu --extra serve --quiet
r=0
uv run --no-sync ruff format --check src/quantlab/registry src/quantlab/monitoring src/quantlab/serving tests/registry tests/serving tests/monitoring || r=1
uv run --no-sync ruff check src/quantlab/registry src/quantlab/monitoring src/quantlab/serving tests/registry tests/serving tests/monitoring || r=1
uv run --no-sync pyright src/quantlab/registry src/quantlab/monitoring src/quantlab/serving tests/registry tests/serving tests/monitoring || r=1
uv run --no-sync pytest -q --maxfail=20 tests/registry tests/monitoring tests/serving -n 4 --durations=8 || r=1
exit $r
