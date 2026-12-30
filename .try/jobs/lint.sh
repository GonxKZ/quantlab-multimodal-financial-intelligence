uv run --no-sync ruff format --check . || uv run --no-sync ruff format --diff . | head -150
uv run --no-sync ruff check --output-format concise .
uv run --no-sync pyright
