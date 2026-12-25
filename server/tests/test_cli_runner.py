from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import make_settings, video_part, wait_for
from turnpro_server.app import create_app
from turnpro_server.bundle import BundleError
from turnpro_server.models import JobMetadata
from turnpro_server.worker import (
    CliRunner,
    JobCancelled,
    JobContext,
    JobFailed,
    finalize_outputs,
)

# A stand-in for `turnpro-companion reconstruct`. MODE picks its behaviour.
FAKE_ENGINE = textwrap.dedent(
    """
    import json, os, sys, time
    from pathlib import Path

    MODE = {mode!r}
    args = dict(a[2:].split("=", 1) if "=" in a else (a[2:], True) for a in sys.argv[2:])
    assert sys.argv[1] == "reconstruct", sys.argv
    out = Path(args["out"])
    if MODE == "fail":
        print("loading weights", file=sys.stderr)
        print("CUDA out of memory", file=sys.stderr)
        sys.exit(3)
    if MODE == "hang":
        Path(out, "pid").write_text(str(os.getpid()))
        time.sleep(60)
    if MODE == "detached":
        # A descendant in its own session that inherits stdout and lingers.
        import subprocess
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    if MODE == "orphan":
        # A child that ignores SIGTERM and outlives a successful engine.
        import subprocess
        child = subprocess.Popen([sys.executable, "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
        out.mkdir(parents=True, exist_ok=True)
        Path(out, "child_pid").write_text(str(child.pid))
    print(json.dumps({{"stage": "pose_3d", "progress": 0.5}}), flush=True)
    scene = out / "outboard_scene"
    scene.mkdir(parents=True, exist_ok=True)
    sidecars = {{
        "frame_timeline.json": {{"schema_version": "frame_timeline/1.0", "pts_s": [0.0]}},
        "soma_track_77j.json": {{"identity_model_type": "soma", "identity_coeffs": [0.0, 0.0],
                                 "provenance": "estimated"}},
        "imu_g25.json": {{"provenance": "unavailable", "samples": []}},
        "turns.json": {{"provenance": "estimated", "turns": []}},
    }}
    if MODE == "sidecar_upgrade":
        sidecars["imu_g25.json"]["provenance"] = "measured"
    if MODE == "noidentity":
        del sidecars["soma_track_77j.json"]["identity_coeffs"]
    if MODE == "dictprov":
        sidecars["turns.json"]["provenance"] = {{"x": "measured"}}
    if MODE == "identity":
        sidecars["soma_track_77j.json"]["identity_coeffs"] = [0.0, 0.3]
    if MODE == "smpl":
        sidecars["soma_track_77j.json"]["identity_model_type"] = "smplx"
    if MODE == "timeline":
        sidecars["frame_timeline.json"]["schema_version"] = "frame_timeline/0.1"
    for name, body in sidecars.items():
        (scene / name).write_text(json.dumps(body))
    prov = {{"imu": "unavailable", "lidar": "unavailable", "pose_3d": "estimated",
             "turns": "estimated", "coaching": "interpreted", "per_ski_force": "unavailable"}}
    if MODE == "upgrade":
        prov["imu"] = "measured"
    if MODE == "force":
        prov["per_ski_force"] = "estimated"
    if MODE == "extra_key":
        prov["gps"] = "measured"
    if MODE == "extra_key_dict":
        prov["gps"] = {{"lat": "measured"}}
    if MODE == "extra_key_ok":
        prov["gps"] = "unavailable"
    manifest = {{"schema_version": "outboard_scene/1.0", "clip_id": args.get("clip-id", "c"),
                 "fps_nominal": 30, "duration_s": 1.0, "provenance": prov,
                 "assets": {{"timeline": "frame_timeline.json", "soma_track": "soma_track_77j.json",
                            "imu_g25": "imu_g25.json", "turns": "turns.json"}}}}
    if MODE == "badschema":
        manifest["schema_version"] = "outboard_scene/0.9"
    if MODE == "escape":
        manifest["assets"]["turns"] = "../../inputs/video.mov"
    (scene / "manifest.json").write_text(json.dumps(manifest))
    if MODE == "symlink":
        os.symlink("/etc/hosts", scene / "hosts")
    if MODE == "nofiles":
        (scene / "turns.json").unlink()
    Path(out, "argv.json").write_text(json.dumps(sys.argv[1:]))
    Path(out, "env.json").write_text(json.dumps(sorted(os.environ)))
    """
)


def engine(tmp_path: Path, mode: str = "ok") -> tuple[str, ...]:
    script = tmp_path / f"fake_engine_{mode}.py"
    script.write_text(FAKE_ENGINE.format(mode=mode))
    return (sys.executable, str(script))


def make_ctx(tmp_path: Path, inputs=("video",), metadata=None, timeout=30.0) -> JobContext:
    job_dir = tmp_path / "job"
    (job_dir / "inputs").mkdir(parents=True)
    paths = {}
    for name, fname in (
        ("video", "video.mov"),
        ("boxes", "boxes.json"),
        ("imu_bundle", "imu_bundle.json"),
        ("lidar_dem", "lidar_dem.tif"),
    ):
        if name in inputs:
            p = job_dir / "inputs" / fname
            p.write_bytes(b"x")
            paths[name] = p
    progress = []
    ctx = JobContext(
        job_id="job_01maqjd4ajrky6gc79fj4n00y8",
        job_dir=job_dir,
        inputs=paths,
        metadata=JobMetadata.model_validate(metadata or {}),
        deadline=time.monotonic() + timeout,
        report=lambda s, p: progress.append((s, p)),
    )
    ctx.progress = progress  # type: ignore[attr-defined]
    return ctx


def test_command_construction(tmp_path):
    runner = CliRunner(("turnpro-companion",), tmp_path / "weights")
    ctx = make_ctx(
        tmp_path,
        inputs=("video", "boxes", "imu_bundle", "lidar_dem"),
        metadata={
            "clip_id": "20261222_1113",
            "requested_outputs": ["outboard_scene", "diorama_usdz"],
            "camera_presets": ["overhead", "side90"],
            "include_audio": True,
        },
    )
    cmd = runner.build_command(ctx, tmp_path / "meta.json")
    inputs = ctx.job_dir / "inputs"
    assert cmd == [
        "turnpro-companion",
        "reconstruct",
        f"--video={inputs / 'video.mov'}",
        f"--out={ctx.work_dir}",
        f"--metadata={tmp_path / 'meta.json'}",
        "--outputs=outboard_scene,diorama_usdz",
        "--clip-id=20261222_1113",
        f"--boxes={inputs / 'boxes.json'}",
        f"--imu={inputs / 'imu_bundle.json'}",
        f"--lidar={inputs / 'lidar_dem.tif'}",
        f"--weights-dir={tmp_path / 'weights'}",
        "--camera-presets=overhead,side90",
        "--include-audio",
    ]


def test_command_minimal(tmp_path):
    cmd = CliRunner(("python3", "-m", "turnpro_companion"), None).build_command(
        make_ctx(tmp_path), tmp_path / "m.json"
    )
    assert cmd[:4] == ["python3", "-m", "turnpro_companion", "reconstruct"]
    assert not any(a.startswith(("--boxes", "--imu", "--lidar", "--weights-dir", "--clip-id")) for a in cmd)
    assert "--include-audio" not in cmd


def test_child_env_drops_token(monkeypatch):
    monkeypatch.setenv("TURNPRO_API_TOKEN", "secret-token-value-123456")
    monkeypatch.setenv("TURNPRO_WEIGHTS_DIR", "/w")
    env = CliRunner.child_env()
    assert "TURNPRO_API_TOKEN" not in env
    assert env["TURNPRO_WEIGHTS_DIR"] == "/w"


def test_successful_engine_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TURNPRO_API_TOKEN", "secret-token-value-123456")
    ctx = make_ctx(tmp_path, metadata={"clip_id": "abc", "requested_outputs": ["outboard_scene"]})
    CliRunner(engine(tmp_path), None).run(ctx)
    assert any(stage == "pose_3d" for stage, _ in ctx.progress)
    assert "TURNPRO_API_TOKEN" not in (ctx.work_dir / "env.json").read_text()
    provenance, artifacts = finalize_outputs(ctx)
    assert provenance["per_ski_force"] == "unavailable"
    assert [a["name"] for a in artifacts] == ["outboard_scene.zip"]


def test_engine_failure_surfaces_stderr(tmp_path):
    ctx = make_ctx(tmp_path)
    with pytest.raises(JobFailed) as err:
        CliRunner(engine(tmp_path, "fail"), None).run(ctx)
    assert "status 3" in str(err.value)
    assert "CUDA out of memory" in str(err.value)
    assert (ctx.logs_dir / "engine.stderr.log").is_file()


def test_missing_engine_binary(tmp_path):
    with pytest.raises(JobFailed, match="could not start engine"):
        CliRunner(("/nonexistent/turnpro-companion",), None).run(make_ctx(tmp_path))


def test_popen_error_is_reported(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(subprocess, "Popen", boom)
    with pytest.raises(JobFailed, match="Permission denied"):
        CliRunner(("turnpro-companion",), None).run(make_ctx(tmp_path))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_timeout_kills_engine(tmp_path):
    ctx = make_ctx(tmp_path, timeout=1.0)
    started = time.monotonic()
    with pytest.raises(JobFailed, match="timed out"):
        CliRunner(engine(tmp_path, "hang"), None).run(ctx)
    assert time.monotonic() - started < 10
    pid = int((ctx.work_dir / "pid").read_text())
    time.sleep(0.1)
    assert not _pid_alive(pid)


def test_cancel_kills_engine(tmp_path):
    ctx = make_ctx(tmp_path)
    runner = CliRunner(engine(tmp_path, "hang"), None)
    threading.Timer(0.8, ctx.cancel.set).start()
    with pytest.raises(JobCancelled):
        runner.run(ctx)
    pid = int((ctx.work_dir / "pid").read_text())
    time.sleep(0.1)
    assert not _pid_alive(pid)


@pytest.mark.parametrize(
    "mode,message",
    [
        ("upgrade", "provenance upgrade rejected: imu=measured"),
        ("force", "per_ski_force=estimated"),
        ("badschema", "fails outboard_scene/1.0"),
        ("escape", "unsafe path"),
        ("symlink", "symlink"),
        ("nofiles", "missing turns.json"),
        ("sidecar_upgrade", "imu_g25.json claims measured"),
        ("identity", "identity_coeffs must all be 0"),
        ("smpl", 'identity_model_type "soma"'),
        ("timeline", "frame_timeline/1.0"),
        ("extra_key", "gps=measured exceeds unavailable"),
        ("extra_key_dict", "is not a provenance state"),
        ("noidentity", "identity_coeffs must all be 0"),
        ("dictprov", "is not a provenance state"),
    ],
)
def test_bad_engine_output_rejected(tmp_path, mode, message):
    ctx = make_ctx(tmp_path)
    CliRunner(engine(tmp_path, mode), None).run(ctx)
    with pytest.raises(BundleError, match=message.replace("(", r"\(")):
        finalize_outputs(ctx)
    assert not (ctx.artifacts_dir / "outboard_scene.zip").exists()


def test_imu_input_allows_measured_imu(tmp_path):
    ctx = make_ctx(tmp_path, inputs=("video", "imu_bundle"))
    CliRunner(engine(tmp_path, "upgrade"), None).run(ctx)
    provenance, _ = finalize_outputs(ctx)
    assert provenance["imu"] == "measured"


def test_cli_backend_through_api(tmp_path):
    settings = make_settings(tmp_path, runner_backend="cli", cli_bin=engine(tmp_path, "fail"))
    with TestClient(create_app(settings)) as c:
        health = c.get("/v1/health").json()
        assert health["runner"] == "cli"
        job_id = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        body = wait_for(c, job_id)
        assert body["status"] == "failed"
        assert "CUDA out of memory" in body["error"]
        assert body["artifacts"] == []
        assert body["provenance"] is None

    settings = make_settings(tmp_path / "ok", runner_backend="cli", cli_bin=engine(tmp_path, "ok"))
    with TestClient(create_app(settings)) as c:
        job_id = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        body = wait_for(c, job_id)
        assert body["status"] == "succeeded", body
        assert body["provenance"]["pose_3d"] == "estimated"


def test_health_degraded_without_engine(tmp_path):
    settings = make_settings(tmp_path, runner_backend="cli", cli_bin=("/nonexistent/engine",))
    with TestClient(create_app(settings)) as c:
        body = c.get("/v1/health").json()
        assert body["status"] == "degraded"
        assert body["gemx_available"] is False


def test_weights_detection(tmp_path):
    weights = tmp_path / "weights"
    (weights / "gem").mkdir(parents=True)
    for name in ("body_s240000.ckpt", "motion_native77_e774_s292175.ckpt", "vitpose.pth"):
        (weights / "gem" / name).write_bytes(b"")
    caps = CliRunner(("turnpro-companion",), weights).capabilities()
    assert caps["gemx_available"] is True
    assert caps["soma_available"] is False


def test_unknown_provenance_key_not_exposed(tmp_path):
    settings = make_settings(tmp_path, runner_backend="cli", cli_bin=engine(tmp_path, "extra_key_ok"))
    with TestClient(create_app(settings)) as c:
        job_id = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        body = wait_for(c, job_id)
        assert body["status"] == "succeeded", body
        assert "gps" not in body["provenance"]

    settings = make_settings(tmp_path / "b", runner_backend="cli", cli_bin=engine(tmp_path, "extra_key"))
    with TestClient(create_app(settings)) as c:
        job_id = c.post("/v1/outboard/jobs", files=[video_part()]).json()["job_id"]
        body = wait_for(c, job_id)
        assert body["status"] == "failed"
        assert "gps=measured" in body["error"]
        # The record stays readable.
        assert c.get(f"/v1/outboard/jobs/{job_id}").status_code == 200


def test_surviving_children_are_killed(tmp_path):
    ctx = make_ctx(tmp_path)
    started = time.monotonic()
    CliRunner(engine(tmp_path, "orphan"), None).run(ctx)
    assert time.monotonic() - started < 4
    pid = int((ctx.work_dir / "child_pid").read_text())
    deadline = time.monotonic() + 3
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(pid)


def test_detached_descendant_holding_stdout_does_not_hang(tmp_path):
    ctx = make_ctx(tmp_path)
    started = time.monotonic()
    CliRunner(engine(tmp_path, "detached"), None).run(ctx)
    assert time.monotonic() - started < 5
    finalize_outputs(ctx)


def test_progress_parsing_handles_partial_lines(tmp_path):
    ctx = make_ctx(tmp_path)
    log = tmp_path / "out.log"
    log.write_bytes(b'noise\n{"stage": "a", "progress": 0.5}\n{"stage": "b", "pro')
    with open(log, "rb") as fh:
        rest = CliRunner._consume_progress(fh, b"", ctx)
        assert rest == b'{"stage": "b", "pro'
        with open(log, "ab") as w:
            w.write(b'gress": 1.0}\n')
        assert CliRunner._consume_progress(fh, rest, ctx) == b""
    assert [s for s, _ in ctx.progress] == ["a", "b"]
