from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from conftest import TOKEN, make_settings, video_part, wait_for
from turnpro_server.app import create_app
from turnpro_server.config import ConfigError, Settings
from turnpro_server.worker import SyntheticRunner

AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def auth_client(tmp_path):
    settings = make_settings(tmp_path, api_token=TOKEN)
    with TestClient(create_app(settings, runner=SyntheticRunner())) as c:
        yield c


def jobs_on_disk(settings):
    return sorted(p.name for p in settings.jobs_dir.iterdir()) if settings.jobs_dir.exists() else []


# -- bearer auth -------------------------------------------------------------


def test_health_is_open_with_token(auth_client):
    assert auth_client.get("/v1/health").status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token-0123456789abcdef"},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": TOKEN},
        {"Authorization": "Bearer "},
        {"Authorization": f"Bearer {TOKEN}x"},
    ],
)
def test_missing_or_wrong_token_is_401(auth_client, headers):
    job = "job_0000000000000000000000000z"
    for method, url in (
        ("GET", f"/v1/outboard/jobs/{job}"),
        ("DELETE", f"/v1/outboard/jobs/{job}"),
        ("GET", f"/v1/outboard/jobs/{job}/artifacts/outboard_scene.zip"),
        ("POST", "/v1/outboard/jobs"),
    ):
        r = auth_client.request(method, url, headers=headers)
        assert r.status_code == 401, (method, url, r.status_code)
        assert r.headers["www-authenticate"] == "Bearer"


def test_post_without_token_never_touches_disk(auth_client, tmp_path):
    r = auth_client.post("/v1/outboard/jobs", files=[video_part()])
    assert r.status_code == 401
    assert list((tmp_path / "work" / "jobs").iterdir()) == []


def test_valid_token_full_flow(auth_client):
    r = auth_client.post("/v1/outboard/jobs", files=[video_part()], headers=AUTH)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    body = wait_for(auth_client, job_id, headers=AUTH)
    assert body["status"] == "succeeded"
    url = body["artifacts"][0]["url"]
    assert auth_client.get(url).status_code == 401
    assert auth_client.get(url, headers=AUTH).status_code == 200
    assert auth_client.get(f"/v1/outboard/jobs/{job_id}", headers={"authorization": f"bearer {TOKEN}"}).status_code == 200


def test_unauthenticated_public_bind_refused(tmp_path):
    with pytest.raises(ConfigError):
        create_app(make_settings(tmp_path, host="0.0.0.0"))
    # A token, or an explicit opt-out, allows it.
    create_app(make_settings(tmp_path, host="0.0.0.0", api_token=TOKEN))
    create_app(make_settings(tmp_path, host="0.0.0.0", allow_no_auth=True))


# -- artifact names and job ids ----------------------------------------------


@pytest.fixture
def done_job(client):
    r = client.post("/v1/outboard/jobs", files=[video_part()])
    job_id = r.json()["job_id"]
    assert wait_for(client, job_id)["status"] == "succeeded"
    return job_id


@pytest.mark.parametrize(
    "name,expected",
    [
        ("%2e%2e", 400),
        ("...", 400),
        ("a..b.zip", 400),
        (".hidden", 400),
        ("a%20b.zip", 400),
        ("..%2Fjobs.db", (400, 404)),
        ("%2E%2E%2F%2E%2E%2Fjobs.db", (400, 404)),
        ("..%5Cjobs.db", 400),
        ("x" * 80, 400),
        ("manifest.json", 404),
        ("comparison.mp4", 404),
        ("jobs.db", 404),
    ],
)
def test_artifact_name_rejection(client, done_job, name, expected):
    r = client.get(f"/v1/outboard/jobs/{done_job}/artifacts/{name}")
    allowed = expected if isinstance(expected, tuple) else (expected,)
    assert r.status_code in allowed, (name, r.status_code, r.text)
    assert b"PK" not in r.content[:2]


@pytest.mark.parametrize(
    "job_id", ["..", "job_..", "%2e%2e", "job_0000000000000000000000000Z", "job_00000000000000000000000000x"]
)
def test_bad_job_ids_404(client, job_id):
    assert client.get(f"/v1/outboard/jobs/{job_id}").status_code == 404


# -- uploads -----------------------------------------------------------------


def test_oversized_upload_is_413_and_cleaned(client, settings):
    big = b"\0" * (3 * 1024 * 1024)
    r = client.post("/v1/outboard/jobs", files=[video_part(data=big)])
    assert r.status_code == 413
    assert jobs_on_disk(settings) == []
    assert client.get("/v1/health").json()["queue_depth"] == 0


def test_oversized_without_content_length_is_413(client, settings):
    boundary = "b0undary"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"a.mov\"\r\n"
        "Content-Type: video/quicktime\r\n\r\n"
    ).encode()

    def body():
        yield head
        for _ in range(40):
            yield b"\0" * (128 * 1024)
        yield f"\r\n--{boundary}--\r\n".encode()

    r = client.post(
        "/v1/outboard/jobs",
        content=body(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 413
    assert jobs_on_disk(settings) == []


@pytest.mark.parametrize("raw", ["{not json", "[1,2", '"just a string"', "[]"])
def test_malformed_metadata_is_422(client, settings, raw):
    r = client.post("/v1/outboard/jobs", files=[video_part()], data={"metadata": raw})
    assert r.status_code == 422, r.text
    assert jobs_on_disk(settings) == []


@pytest.mark.parametrize(
    "meta",
    [
        {"clip_id": "../../etc"},
        {"clip_id": "--help"},
        {"clip_id": ""},
        {"requested_outputs": ["shell"]},
        {"camera_presets": ["--weights-dir=/"]},
        {"include_audio": "loud"},
    ],
)
def test_invalid_metadata_fields_are_422(client, settings, meta):
    r = client.post("/v1/outboard/jobs", files=[video_part()], data={"metadata": json.dumps(meta)})
    assert r.status_code == 422, r.text
    assert jobs_on_disk(settings) == []


def test_metadata_too_large_is_413(client):
    meta = json.dumps({"client_version": "x", "pad": "y" * (70 * 1024)})
    r = client.post("/v1/outboard/jobs", files=[video_part()], data={"metadata": meta})
    assert r.status_code == 413


@pytest.mark.parametrize(
    "files,status",
    [
        ([video_part(name="../evil.mov")], 400),
        ([video_part(name="dir/clip.mov")], 400),
        ([video_part(name="..\\clip.mov")], 400),
        ([video_part(name="clip.exe")], 400),
        ([video_part(name="clip")], 400),
        ([("boxes", ("b.json", b"{}", "application/json"))], 400),
        ([video_part(), video_part()], 400),
        ([video_part(), ("extra", ("x.json", b"{}", "application/json"))], 400),
        ([video_part(), ("imu_bundle", ("imu.csv", b"", "text/csv"))], 400),
    ],
)
def test_bad_upload_parts_rejected(client, settings, files, status):
    r = client.post("/v1/outboard/jobs", files=files)
    assert r.status_code == status, r.text
    assert jobs_on_disk(settings) == []


def test_non_multipart_is_415(client):
    r = client.post("/v1/outboard/jobs", json={"video": "x"})
    assert r.status_code == 415


def test_truncated_multipart_is_400(client, settings):
    boundary = "b0undary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"a.mov\"\r\n\r\n"
        "partial video"
    ).encode()
    r = client.post(
        "/v1/outboard/jobs",
        content=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 400
    assert jobs_on_disk(settings) == []


def test_uploaded_name_never_used_on_disk(tmp_path):
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings, runner=SyntheticRunner(step_delay_s=0.5))) as c:
        r = c.post("/v1/outboard/jobs", files=[video_part(name="My Run (1).MOV")])
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        names = [p.name for p in (settings.jobs_dir / job_id / "inputs").iterdir()]
        assert names == ["video.mov"]


# -- delete and cancel -------------------------------------------------------


def test_delete_finished_job_removes_files(client, settings, done_job):
    assert (settings.jobs_dir / done_job).exists()
    r = client.delete(f"/v1/outboard/jobs/{done_job}")
    assert r.status_code == 204
    assert not (settings.jobs_dir / done_job).exists()
    assert client.get(f"/v1/outboard/jobs/{done_job}").status_code == 404


def test_delete_running_job_cancels_and_cleans(tmp_path):
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings, runner=SyntheticRunner(step_delay_s=2.0))) as c:
        job_id = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        wait_for(c, job_id, statuses=("running",))
        started = time.monotonic()
        r = c.delete(f"/v1/outboard/jobs/{job_id}")
        assert time.monotonic() - started < 2.0
        assert r.status_code == 200
        assert r.json()["status"] == "cancelled"
        assert r.json()["artifacts"] == []
        assert not (settings.jobs_dir / job_id).exists()
        time.sleep(0.2)
        body = c.get(f"/v1/outboard/jobs/{job_id}").json()
        assert body["status"] == "cancelled"
        # A second DELETE drops the record.
        assert c.delete(f"/v1/outboard/jobs/{job_id}").status_code == 204
        assert c.get(f"/v1/outboard/jobs/{job_id}").status_code == 404


def test_delete_queued_job(tmp_path):
    settings = make_settings(tmp_path, max_concurrent_jobs=1)
    with TestClient(create_app(settings, runner=SyntheticRunner(step_delay_s=1.0))) as c:
        first = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        second = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        wait_for(c, first, statuses=("running",))
        assert c.get(f"/v1/outboard/jobs/{second}").json()["status"] == "queued"
        assert c.get("/v1/health").json()["queue_depth"] == 1
        r = c.delete(f"/v1/outboard/jobs/{second}")
        assert r.status_code == 200 and r.json()["status"] == "cancelled"
        assert not (settings.jobs_dir / second).exists()
        c.delete(f"/v1/outboard/jobs/{first}")
        # The cancelled queued job never runs.
        time.sleep(0.3)
        assert c.get(f"/v1/outboard/jobs/{second}").json()["status"] == "cancelled"


def test_queue_full_is_503(tmp_path):
    settings = make_settings(tmp_path, max_queued_jobs=1)
    with TestClient(create_app(settings, runner=SyntheticRunner(step_delay_s=1.0))) as c:
        first = c.post("/v1/outboard/jobs", files=[video_part()])
        assert first.status_code == 202
        r = c.post("/v1/outboard/jobs", files=[video_part()])
        assert r.status_code == 503
        assert r.headers["retry-after"] == "60"
        c.delete(f"/v1/outboard/jobs/{first.json()['job_id']}")


# -- config ------------------------------------------------------------------


def test_config_defaults_are_loopback():
    s = Settings.from_env({})
    assert (s.host, s.port) == ("127.0.0.1", 8780)
    assert s.api_token is None
    assert s.runner_backend == "cli"


def test_config_reads_env(tmp_path):
    s = Settings.from_env(
        {
            "TURNPRO_SERVER_HOST": "0.0.0.0",
            "TURNPRO_SERVER_PORT": "9000",
            "TURNPRO_WORK_DIR": str(tmp_path),
            "TURNPRO_WEIGHTS_DIR": str(tmp_path / "w"),
            "TURNPRO_API_TOKEN": TOKEN,
            "TURNPRO_MAX_UPLOAD_MB": "10",
            "TURNPRO_RUNNER_BACKEND": "synthetic",
            "TURNPRO_CLI_BIN": "python3 -m turnpro_companion",
            "TURNPRO_MAX_CONCURRENT_JOBS": "2",
            "TURNPRO_CORS_ORIGINS": "https://a.example, https://b.example",
        }
    )
    assert s.port == 9000 and s.work_dir == tmp_path and s.max_upload_bytes == 10 * 1024 * 1024
    assert s.cli_bin == ("python3", "-m", "turnpro_companion")
    assert s.cors_origins == ("https://a.example", "https://b.example")
    assert TOKEN not in repr(s)


@pytest.mark.parametrize(
    "env",
    [
        {"TURNPRO_SERVER_PORT": "0"},
        {"TURNPRO_SERVER_PORT": "http"},
        {"TURNPRO_MAX_UPLOAD_MB": "-1"},
        {"TURNPRO_RUNNER_BACKEND": "gpu"},
        {"TURNPRO_API_TOKEN": "short"},
        {"TURNPRO_MAX_CONCURRENT_JOBS": "0"},
        {"TURNPRO_CORS_ORIGINS": "*"},
        {"TURNPRO_ALLOW_NO_AUTH": "maybe"},
        {"TURNPRO_CLI_BIN": "'unterminated"},
    ],
)
def test_config_rejects_bad_values(env):
    with pytest.raises(ConfigError):
        Settings.from_env(env)


# -- browser-forgery guard ---------------------------------------------------


def test_rebinding_host_refused_without_token(tmp_path):
    settings = make_settings(tmp_path, allowed_hosts=())
    with TestClient(create_app(settings, runner=SyntheticRunner()), base_url="http://attacker.example") as c:
        assert c.get("/v1/health").status_code == 400
        assert c.post("/v1/outboard/jobs", files=[video_part()]).status_code == 400
    assert jobs_on_disk(settings) == []
    with TestClient(create_app(settings, runner=SyntheticRunner()), base_url="http://127.0.0.1:8780") as c:
        assert c.get("/v1/health").status_code == 200
    with TestClient(create_app(settings, runner=SyntheticRunner()), base_url="http://localhost:8780") as c:
        assert c.get("/v1/health").status_code == 200


def test_token_mode_skips_host_check(tmp_path):
    settings = make_settings(tmp_path, allowed_hosts=(), api_token=TOKEN)
    with TestClient(create_app(settings, runner=SyntheticRunner()), base_url="http://gpu.example:8780") as c:
        assert c.get("/v1/health").status_code == 200


def test_cross_origin_post_refused(client, settings):
    r = client.post("/v1/outboard/jobs", files=[video_part()], headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.post("/v1/outboard/jobs", files=[video_part()], headers={"Origin": "null"})
    assert r.status_code == 403
    assert jobs_on_disk(settings) == []
    job = "job_0000000000000000000000000z"
    assert client.delete(f"/v1/outboard/jobs/{job}", headers={"Origin": "https://evil.example"}).status_code == 403


def test_allowed_origin_post_accepted(tmp_path):
    settings = make_settings(tmp_path, cors_origins=("https://studio.example",))
    with TestClient(create_app(settings, runner=SyntheticRunner())) as c:
        r = c.post("/v1/outboard/jobs", files=[video_part()], headers={"Origin": "https://studio.example"})
        assert r.status_code == 202
        assert r.headers["access-control-allow-origin"] == "https://studio.example"


def test_docs_hidden_when_token_set(auth_client, client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert auth_client.get(path).status_code == 404
    assert client.get("/openapi.json").status_code == 200


def test_artifact_head(client, done_job):
    url = f"/v1/outboard/jobs/{done_job}/artifacts/outboard_scene.zip"
    r = client.head(url)
    assert r.status_code == 200
    assert r.headers["etag"].startswith('"')
    assert int(r.headers["content-length"]) > 0
    assert r.content == b""


def test_oversized_part_headers_rejected(client, settings):
    boundary = "b0undary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"a.mov\"\r\n"
        f"X-Pad: {'p' * 9000}\r\n\r\nv\r\n--{boundary}--\r\n"
    ).encode()
    r = client.post(
        "/v1/outboard/jobs",
        content=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 400
    assert jobs_on_disk(settings) == []


def test_empty_requested_outputs_is_422(client):
    r = client.post("/v1/outboard/jobs", files=[video_part()], data={"metadata": json.dumps({"requested_outputs": []})})
    assert r.status_code == 422


def test_orphan_job_dirs_removed_on_start(tmp_path):
    settings = make_settings(tmp_path)
    orphan = settings.jobs_dir / "job_01maqjd4ajrky6gc79fj4n00y8" / "inputs"
    orphan.mkdir(parents=True)
    (orphan / "video.mov").write_bytes(b"partial")
    with TestClient(create_app(settings, runner=SyntheticRunner())):
        assert jobs_on_disk(settings) == []


def test_in_flight_uploads_count_toward_cap(tmp_path):
    settings = make_settings(tmp_path, max_queued_jobs=1)
    with TestClient(create_app(settings, runner=SyntheticRunner())) as c:
        c.app.state.queue.uploads_in_flight = 1
        assert c.post("/v1/outboard/jobs", files=[video_part()]).status_code == 503
        c.app.state.queue.uploads_in_flight = 0
        assert c.post("/v1/outboard/jobs", files=[video_part()]).status_code == 202
