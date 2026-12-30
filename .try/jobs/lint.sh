uv run --no-sync ruff format --check src tests || uv run --no-sync ruff format --diff src tests
uv run --no-sync ruff check --output-format concise src tests
uv run --no-sync pyright
