uv sync --frozen --quiet --extra cpu --extra text --extra foundation --extra serve || exit 1
make lint; echo "make lint: exit $?"
make types; echo "make types: exit $?"
uv run --no-sync pytest -n 4 -q --tb=short --durations=15 tests/reference tests/regimes tests/native tests/ci/test_dependabot.py tests/ci/test_tool.py tests/test_config.py tests/test_contracts.py; echo "pytest: exit $?"
