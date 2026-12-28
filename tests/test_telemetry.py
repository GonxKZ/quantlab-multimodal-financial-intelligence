"""The libraries of Hugging Face tell their makers how they are used, unless somebody says no before loading them."""

import os
import subprocess
import sys

import pytest

SWITCHES = {"HF_HUB_DISABLE_TELEMETRY", "DISABLE_TELEMETRY", "DO_NOT_TRACK"}


@pytest.mark.parametrize(("chosen", "silent"), [(None, "True"), ("0", "False"), ("1", "True")])
def test_nobody_is_told_unless_the_person_wants_it(chosen: str | None, silent: str) -> None:
    script = "import quantlab; from huggingface_hub import constants; print(constants.HF_HUB_DISABLE_TELEMETRY)"
    around = {name: value for name, value in os.environ.items() if name not in SWITCHES}
    if chosen is not None:
        around["HF_HUB_DISABLE_TELEMETRY"] = chosen
    done = subprocess.run([sys.executable, "-c", script], env=around, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == silent
