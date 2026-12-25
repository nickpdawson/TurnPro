from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path

from jsonschema import Draft202012Validator

from conftest import video_part, wait_for
from turnpro_server.models import JobStatusResponse

REPO_SCHEMA = Path(__file__).resolve().parents[2] / "schema" / "outboard_scene_1_0.schema.json"
VENDORED_SCHEMA = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "turnpro_server"
    / "schemas"
    / "outboard_scene_1_0.schema.json"
)

METADATA = {
    "clip_id": "20261222_1113",
    "requested_outputs": ["outboard_scene", "diorama_usdz", "comparison_mp4"],
    "camera_presets": ["overhead", "side90", "mirrored_ghost"],
    "include_audio": False,
    "skier_level": "advanced",
    "client_version": "mac-studio/0.1.0",
}

REQUIRED_SCENE_FILES = (
    "manifest.json",
    "frame_timeline.json",
    "soma_track_77j.json",
    "imu_g25.json",
    "turns.json",
)


def submit(client, metadata=METADATA, extra=(), headers=None):
    files = [video_part(), *extra]
    data = {"metadata": json.dumps(metadata)} if metadata is not None else {}
    return client.post("/v1/outboard/jobs", files=files, data=data, headers=headers or {})


def test_health(client):
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["api_version"] == "v1"
    assert body["engine"] == "turnpro-companion"
    assert body["queue_depth"] == 0
    assert body["runner"] == "synthetic"
    assert set(body) >= {"engine_version", "device", "gemx_available", "soma_available"}


def test_full_round_trip(client, settings):
    r = submit(client)
    assert r.status_code == 202, r.text
    created = r.json()
    job_id = created["job_id"]
    assert created["status"] == "queued"
    assert created["poll_url"] == f"/v1/outboard/jobs/{job_id}"
    assert created["created_at"].endswith("Z")

    body = wait_for(client, job_id)
    JobStatusResponse.model_validate(body)
    assert body["status"] == "succeeded", body
    assert body["stage"] == "complete"
    assert body["progress"] == 1.0
    assert body["clip_id"] == "20261222_1113"
    assert body["error"] is None
    assert body["started_at"] and body["finished_at"]
    assert body["provenance"]["per_ski_force"] == "unavailable"
    # No IMU uploaded, so nothing may claim IMU data.
    assert body["provenance"]["imu"] == "unavailable"

    names = {a["name"]: a for a in body["artifacts"]}
    # comparison_mp4 was requested but the synthetic runner does not make one.
    # It is left out rather than faked.
    assert set(names) == {"outboard_scene.zip", "diorama.usdz"}
    assert names["outboard_scene.zip"]["kind"] == "outboard_scene"
    assert names["outboard_scene.zip"]["content_type"] == "application/zip"
    assert names["diorama.usdz"]["kind"] == "diorama_usdz"
    assert names["diorama.usdz"]["content_type"] == "model/vnd.usdz+zip"

    for desc in names.values():
        r = client.get(desc["url"])
        assert r.status_code == 200
        assert r.headers["content-type"].startswith(desc["content_type"])
        assert r.headers["etag"] == f'"{desc["sha256"]}"'
        assert r.headers["cache-control"] == "private, max-age=3600"
        assert int(r.headers["content-length"]) == desc["size_bytes"] == len(r.content)
        assert hashlib.sha256(r.content).hexdigest() == desc["sha256"]
        again = client.get(desc["url"], headers={"If-None-Match": r.headers["etag"]})
        assert again.status_code == 304

    scene = zipfile.ZipFile(io.BytesIO(client.get(names["outboard_scene.zip"]["url"]).content))
    for required in REQUIRED_SCENE_FILES:
        assert required in scene.namelist()
    manifest = json.loads(scene.read("manifest.json"))
    schema_path = REPO_SCHEMA if REPO_SCHEMA.exists() else VENDORED_SCHEMA
    Draft202012Validator(json.loads(schema_path.read_text())).validate(manifest)
    assert manifest["provenance"] == body["provenance"]
    assert manifest["provenance"]["per_ski_force"] == "unavailable"
    track = json.loads(scene.read("soma_track_77j.json"))
    assert track["identity_model_type"] == "soma"
    assert not any(track["identity_coeffs"])

    usdz_bytes = client.get(names["diorama.usdz"]["url"]).content
    usdz = zipfile.ZipFile(io.BytesIO(usdz_bytes))
    first = usdz.infolist()[0]
    assert first.filename.endswith(".usda")
    assert all(i.compress_type == zipfile.ZIP_STORED for i in usdz.infolist())
    for info in usdz.infolist():
        off = info.header_offset
        name_len, extra_len = struct.unpack("<HH", usdz_bytes[off + 26 : off + 30])
        assert (off + 30 + name_len + extra_len) % 64 == 0
    assert usdz.read(first.filename).startswith(b"#usda 1.0")

    # Inputs and intermediates are discarded once the job ends; artifacts stay.
    job_dir = settings.jobs_dir / job_id
    assert not (job_dir / "inputs").exists()
    assert not (job_dir / "work").exists()
    assert (job_dir / "artifacts" / "outboard_scene.zip").is_file()


def test_vendored_schema_matches_repo():
    if REPO_SCHEMA.exists():
        assert VENDORED_SCHEMA.read_bytes() == REPO_SCHEMA.read_bytes()


def test_imu_upload_allows_imu_claim(client):
    r = submit(client, extra=[("imu_bundle", ("imu.json", b"{}", "application/json"))])
    body = wait_for(client, r.json()["job_id"])
    assert body["status"] == "succeeded"
    assert body["provenance"]["imu"] == "simulated"
    assert body["provenance"]["per_ski_force"] == "unavailable"


def test_all_optional_inputs_accepted(client):
    extra = [
        ("imu_bundle", ("imu.zip", b"PK\x05\x06" + b"\0" * 18, "application/zip")),
        ("boxes", ("boxes.json", b'{"schema_version":"boxes/1.0"}', "application/json")),
        ("lidar_dem", ("tile.tif", b"II*\x00", "image/tiff")),
    ]
    r = submit(client, extra=extra)
    assert r.status_code == 202, r.text
    assert wait_for(client, r.json()["job_id"])["status"] == "succeeded"


def test_metadata_optional_defaults(client):
    r = submit(client, metadata=None)
    assert r.status_code == 202
    body = wait_for(client, r.json()["job_id"])
    assert body["status"] == "succeeded"
    assert body["clip_id"] is None
    assert {a["name"] for a in body["artifacts"]} == {"outboard_scene.zip", "diorama.usdz"}


def test_outboard_scene_only(client):
    r = submit(client, metadata={"requested_outputs": ["outboard_scene"]})
    body = wait_for(client, r.json()["job_id"])
    assert [a["name"] for a in body["artifacts"]] == ["outboard_scene.zip"]


def test_synthetic_output_is_deterministic(client):
    shas = []
    for _ in range(2):
        body = wait_for(client, submit(client).json()["job_id"])
        shas.append({a["name"]: a["sha256"] for a in body["artifacts"]})
    assert shas[0] == shas[1]


def test_unknown_job_404(client):
    missing = "job_0000000000000000000000000z"
    assert client.get(f"/v1/outboard/jobs/{missing}").status_code == 404
    assert client.get("/v1/outboard/jobs/not-a-job").status_code == 404
    assert client.delete(f"/v1/outboard/jobs/{missing}").status_code == 404
