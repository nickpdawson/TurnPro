from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from turnpro_server.app import create_app
from turnpro_server.config import Settings
from turnpro_server.worker import SyntheticRunner

TOKEN = "test-token-0123456789abcdef"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        work_dir=tmp_path / "work",
        runner_backend="synthetic",
        max_upload_mb=2,
        job_ttl_hours=0,
        allowed_hosts=("testserver",),
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, runner=SyntheticRunner())) as c:
        yield c


def video_part(name="clip.mov", data=b"\x00\x00\x00\x18ftypqt  fake video bytes"):
    return ("video", (name, data, "video/quicktime"))


def wait_for(client, job_id, statuses=("succeeded", "failed", "cancelled"), headers=None, timeout=15):
    deadline = time.monotonic() + timeout
    body = None
    while time.monotonic() < deadline:
        r = client.get(f"/v1/outboard/jobs/{job_id}", headers=headers or {})
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] in statuses:
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {statuses}: {body}")
