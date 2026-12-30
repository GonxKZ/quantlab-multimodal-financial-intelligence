"""How the scanners are started. Trivy and Semgrep tell their makers how they are used unless somebody says no."""

import os
import subprocess
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_a_scanner_tells_nobody_how_it_is_used(tmp_path: Path) -> None:
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')  # it only says what it was asked to do
    docker.chmod(0o755)
    path = f"{tmp_path}:{os.environ['PATH']}"
    asked = subprocess.run(
        ["scripts/ci/tool", "trivy", "fs", "uv.lock"],  # noqa: S607 - a script of this repository
        cwd=ROOT,
        env=os.environ | {"PATH": path},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    given = {word for before, word in pairwise(asked) if before == "--env"}
    assert given > {"TRIVY_DISABLE_TELEMETRY=true", "TRIVY_SKIP_VERSION_CHECK=true"}
    assert given > {"SEMGREP_SEND_METRICS=off", "SEMGREP_ENABLE_VERSION_CHECK=0"}
    assert asked[-2:] == ["fs", "uv.lock"]
