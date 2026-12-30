uv sync --frozen --extra cpu --extra serve --quiet
nproc; free -g | head -2
uv run --no-sync python .try/explore1.py
