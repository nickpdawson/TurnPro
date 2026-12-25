from __future__ import annotations

import os
import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import make_settings, video_part, wait_for
from turnpro_server.app import create_app
from turnpro_server.models import provenance_ceiling, provenance_violations
from turnpro_server.store import JobStore, is_valid_job_id, new_job_id
from turnpro_server.worker import SyntheticRunner

SERVER_DIR = Path(__file__).resolve().parents[1]


def test_job_ids():
    ids = {new_job_id() for _ in range(500)}
    assert len(ids) == 500
    assert all(is_valid_job_id(i) for i in ids)
    a = new_job_id()
    time.sleep(0.002)
    assert new_job_id() > a  # time-ordered
    for bad in ("job_", "job_../../x", "JOB_01MAQJD4AJRKY6GC79FJ4N00Y8", "job_01maqjd4ajrky6gc79fj4n00y8\n"):
        assert not is_valid_job_id(bad)


def test_store_transitions(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    jid = new_job_id()
    store.create(jid, "c", {}, {"video": "video.mov"})
    store.set_progress(jid, "x", 0.5)
    assert store.get(jid).progress == 0.0  # only running jobs move
    assert store.claim(jid)
    assert not store.claim(jid)
    store.set_progress(jid, "a", 0.6)
    store.set_progress(jid, "b", 0.3)
    store.set_progress(jid, "c", 7)
    assert store.get(jid).progress == 1.0
    assert store.cancel(jid) == "running"
    assert store.cancel(jid) is None
    assert not store.succeed(jid, {}, [])  # cancel wins over a late success
    assert not store.fail(jid, "late")
    assert store.get(jid).status == "cancelled"
    assert store.delete(jid)
    assert store.get(jid) is None


def test_restart_recovers_jobs(tmp_path):
    settings = make_settings(tmp_path)
    store = JobStore(settings.db_path)
    running, queued = new_job_id(), new_job_id()
    for jid in (running, queued):
        (settings.jobs_dir / jid / "inputs").mkdir(parents=True)
        (settings.jobs_dir / jid / "inputs" / "video.mov").write_bytes(b"v")
        store.create(jid, None, {}, {"video": "video.mov"})
    store.claim(running)
    store.close()

    with TestClient(create_app(settings, runner=SyntheticRunner())) as c:
        body = c.get(f"/v1/outboard/jobs/{running}").json()
        assert body["status"] == "failed"
        assert "restarted" in body["error"]
        assert not (settings.jobs_dir / running / "inputs").exists()
        assert wait_for(c, queued)["status"] == "succeeded"


def test_ttl_sweep(tmp_path):
    settings = make_settings(tmp_path, job_ttl_hours=1)
    with TestClient(create_app(settings, runner=SyntheticRunner())) as c:
        jid = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        wait_for(c, jid)
        queue = c.app.state.queue
        assert queue.sweep_expired() == []
        c.app.state.store._conn.execute(
            "UPDATE jobs SET finished_at='2000-01-01T00:00:00Z' WHERE job_id=?", (jid,)
        )
        assert queue.sweep_expired() == [jid]
        assert not (settings.jobs_dir / jid).exists()
        assert c.get(f"/v1/outboard/jobs/{jid}").status_code == 404


def test_provenance_ceiling():
    bare = provenance_ceiling({})
    assert bare["per_ski_force"] == "unavailable"
    assert bare["imu"] == "unavailable"
    full = provenance_ceiling({"imu_bundle": True, "lidar_dem": True, "boxes": True})
    assert full["per_ski_force"] == "unavailable"
    assert full["imu"] == "measured"
    ok = dict(bare, pose_3d="estimated", coaching="interpreted")
    assert provenance_violations(ok, bare) == []
    assert provenance_violations(dict(ok, coaching="measured"), bare)
    assert provenance_violations(dict(ok, imu="simulated"), bare)
    assert provenance_violations(dict(ok, turns="bogus"), bare)
    assert provenance_violations({k: v for k, v in ok.items() if k != "lidar"}, bare)


# -- public-safety scan --------------------------------------------------------
#
# Generic patterns live here. Deployment-specific names (your own hostnames,
# domains, usernames) must not be published, so they come from a local file
# outside the repository: one word per line, named by TURNPRO_SAFETY_DENYLIST.
# Without that file only the generic checks run.

FORBIDDEN_PATTERNS = {
    "private IPv4 10/8": re.compile(r"(?<![\d.])10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])"),
    "private IPv4 192.168/16": re.compile(r"(?<![\d.])192\.168\.\d{1,3}\.\d{1,3}(?![\d.])"),
    "private IPv4 172.16/12": re.compile(r"(?<![\d.])172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}(?![\d.])"),
    "CGNAT/Tailscale 100.64/10": re.compile(
        r"(?<![\d.])100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.])"
    ),
    "ULA IPv6": re.compile(r"\bfd[0-9a-f]{2}:[0-9a-f]{1,4}:", re.I),
    "macOS home path": re.compile(r"/Users/[A-Za-z]"),
    "Linux home path": re.compile(r"/home/[a-z]"),
    "GitLab token": re.compile(r"glpat-[A-Za-z0-9_-]{20}"),
    "GitHub token": re.compile(r"(ghp_[A-Za-z0-9]{30}|github_pat_[A-Za-z0-9_]{30})"),
    "API secret key": re.compile(r"sk-(ant-)?[A-Za-z0-9_-]{30}"),
    "AWS key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.)[A-Za-z0-9-]+\.[A-Za-z]{2,}"),
    # ATTRIBUTIONS.md: the excluded non-commercial person detector is never referenced.
    "excluded detector": re.compile(r"human[\s_-]?art", re.I),
}

SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", "build", "dist"}


def _local_denylist() -> set[str]:
    path = os.environ.get("TURNPRO_SAFETY_DENYLIST", "")
    if not path:
        return set()
    words = Path(path).read_text(encoding="utf-8").split()
    return {w.strip().lower() for w in words if w.strip() and not w.startswith("#")}


def _server_files():
    for path in sorted(SERVER_DIR.rglob("*")):
        rel = path.relative_to(SERVER_DIR)
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.is_file():
            yield rel, path


def scan_text(text: str, denylist: set[str]) -> list[str]:
    found = [label for label, pattern in FORBIDDEN_PATTERNS.items() if pattern.search(text)]
    lowered = text.lower()
    found += [f"denylisted word #{i}" for i, w in enumerate(sorted(denylist)) if w in lowered]
    return found


def test_server_tree_is_public_safe():
    denylist = _local_denylist()
    problems = []
    scanned = 0
    for rel, path in _server_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            problems.append(f"{rel}: binary file in server/")
            continue
        if rel == Path("tests/test_store_and_safety.py"):
            # Skip only the lines that define the patterns themselves.
            text = "\n".join(line for line in text.splitlines() if "re.compile(" not in line)
        scanned += 1
        problems += [f"{rel}: {p}" for p in scan_text(text, denylist)]
    assert scanned >= 10
    assert problems == []


def test_scan_catches_planted_values():
    planted = "connect to buildbox.corp.example at " + ".".join(["10", "0", "0", "7"])
    found = scan_text(planted, {"buildbox"})
    assert "private IPv4 10/8" in found
    assert any(f.startswith("denylisted") for f in found)
    assert scan_text("bind 127.0.0.1:8780", set()) == []
