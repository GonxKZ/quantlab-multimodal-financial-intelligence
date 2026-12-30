uv sync --frozen --quiet --extra cpu --extra text --extra foundation --extra serve || exit 1
make lint; echo "make lint: exit $?"
make types 2>&1 | sed "s#$PWD/##"; echo "make types: exit ${PIPESTATUS[0]}"
uv run --no-sync pytest -n 4 -q --tb=short --durations=25 tests/reference tests/regimes tests/native tests/ci/test_dependabot.py tests/ci/test_tool.py tests/test_config.py tests/test_contracts.py; echo "pytest: exit $?"
make bench; echo "make bench: exit $?"
