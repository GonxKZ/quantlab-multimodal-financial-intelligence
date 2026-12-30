#!/usr/bin/env bash
# Install the wheel in an empty environment, outside the repository, and use it as a person would.
set -euo pipefail

repository=$PWD
wheel=$(realpath dist/*.whl)
room=$(mktemp -d)
trap 'rm -rf "$room"' EXIT
uv export --quiet --frozen --no-emit-project --no-dev --no-hashes --output-file "$room/versions.txt"

cd "$room"
uv venv --quiet --python 3.12
uv pip install --quiet --constraint versions.txt "$wheel"
.venv/bin/python - "$repository" <<'PYTHON'
import sys
from pathlib import Path

import numpy as np

import quantlab
from quantlab import _native

assert not Path(quantlab.__file__).is_relative_to(sys.argv[1]), "this is the repository, not the wheel"
returns = np.random.default_rng(0).standard_normal((2, 500)) / 100
assert np.isfinite(_native.fit_windows(returns, tilted=False)).all()
print("native kernel:", _native.__file__)
PYTHON
.venv/bin/quantlab demo
