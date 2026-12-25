from __future__ import annotations

import json
from pathlib import Path

import pytest

from turnpro_companion.cli import main

CLI_DIR = Path(__file__).resolve().parents[1]
REPO_SCHEMA = CLI_DIR.parent / "schema" / "outboard_scene_1_0.schema.json"


@pytest.fixture(scope="session")
def repo_schema() -> dict:
    return json.loads(REPO_SCHEMA.read_text())


@pytest.fixture(scope="session")
def synthetic_scene(tmp_path_factory) -> Path:
    """Full synthetic bundle: slope-corrected track, simulated IMU, diorama."""
    out = tmp_path_factory.mktemp("scene") / "scene"
    rc = main(["reconstruct", "--backend", "synthetic", "--synthetic-terrain", "--synthetic-imu", "--diorama",
               "--texture-px", "64", "--grid-max", "24", "--no-pxr", "--out", str(out)])
    assert rc == 0
    return out
