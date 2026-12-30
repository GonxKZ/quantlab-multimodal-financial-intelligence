uv sync --frozen --extra cpu --extra serve --quiet
r=0
uv run --no-sync ruff format --check src/quantlab/registry tests/registry || r=1
uv run --no-sync ruff check src/quantlab/registry tests/registry || r=1
uv run --no-sync pyright src/quantlab/registry tests/registry || r=1
uv run --no-sync pytest -q -x --maxfail=20 tests/registry -n 4 --durations=8 || r=1
exit $r
