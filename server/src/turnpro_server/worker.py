"""Background job queue and the pluggable runners.

A runner writes an `outboard_scene/` directory (plus optional diorama.usdz and
comparison.mp4) into the job's work dir. The worker then validates the scene,
checks provenance against what the inputs allow, packs outboard_scene.zip, and
records SHA-256 descriptors. Runners execute in threads so the event loop keeps
serving status polls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import shutil
import signal
import subprocess
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .bundle import BundleError, pack_scene_zip, sha256_file, validate_scene_dir, write_usdz
from .config import Settings
from .models import PROVENANCE_FIELDS, JobMetadata, provenance_ceiling
from .store import JobStore

log = logging.getLogger("turnpro_server.worker")

ARTIFACT_TYPES = {
    "outboard_scene.zip": ("outboard_scene", "application/zip"),
    "diorama.usdz": ("diorama_usdz", "model/vnd.usdz+zip"),
    "comparison.mp4": ("comparison_mp4", "video/mp4"),
}

GEMX_WEIGHTS = ("body_s240000.ckpt", "motion_native77_e774_s292175.ckpt", "vitpose.pth")
SOMA_ASSETS = ("SOMA_neutral.npz", "SOMA_template_rig.usda")


class JobCancelled(Exception):
    pass


class JobFailed(Exception):
    pass


@dataclass
class JobContext:
    job_id: str
    job_dir: Path
    inputs: dict[str, Path]
    metadata: JobMetadata
    deadline: float
    report: Callable[[str, float], None]
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def work_dir(self) -> Path:
        return self.job_dir / "work"

    @property
    def artifacts_dir(self) -> Path:
        return self.job_dir / "artifacts"

    @property
    def logs_dir(self) -> Path:
        return self.job_dir / "logs"

    def check(self) -> None:
        if self.cancel.is_set():
            raise JobCancelled()
        if time.monotonic() > self.deadline:
            raise JobFailed("job exceeded TURNPRO_JOB_TIMEOUT_S")


def detect_device() -> str:
    if shutil.which("nvidia-smi"):
        return "cuda"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mps"
    return "cpu"


def _find_files(root: Path | None, names: tuple[str, ...], max_depth: int = 4) -> bool:
    if root is None or not root.is_dir():
        return False
    wanted = set(names)
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        if len(Path(dirpath).parts) - base_depth >= max_depth:
            dirnames[:] = []
        wanted -= set(filenames)
        if not wanted:
            return True
    return False


# -- runners -----------------------------------------------------------------


class Runner:
    name = "base"

    def capabilities(self) -> dict[str, Any]:
        raise NotImplementedError

    def run(self, ctx: JobContext) -> None:
        raise NotImplementedError


class SyntheticRunner(Runner):
    """Deterministic offline runner. Produces a schema-valid scene whose data
    is labelled `simulated` (or `unavailable` where no input exists), so
    clients can test the full round trip without model weights."""

    name = "synthetic"
    FPS = 30.0
    FRAMES = 60

    def __init__(self, step_delay_s: float = 0.0):
        self.step_delay_s = step_delay_s

    def capabilities(self) -> dict[str, Any]:
        return {"device": "cpu", "gemx_available": False, "soma_available": False, "ready": True}

    def _step(self, ctx: JobContext, stage: str, progress: float) -> None:
        ctx.check()
        ctx.report(stage, progress)
        if self.step_delay_s:
            # Sleep in slices so cancellation is prompt.
            end = time.monotonic() + self.step_delay_s
            while time.monotonic() < end:
                ctx.check()
                time.sleep(min(0.02, self.step_delay_s))

    def run(self, ctx: JobContext) -> None:
        has_imu = "imu_bundle" in ctx.inputs
        has_terrain = has_imu or "lidar_dem" in ctx.inputs
        clip_id = ctx.metadata.clip_id or "synthetic"
        scene = ctx.work_dir / "outboard_scene"
        scene.mkdir(parents=True, exist_ok=True)

        self._step(ctx, "ingest", 0.1)
        video_sha = sha256_file(ctx.inputs["video"])
        pts = [round(i / self.FPS, 6) for i in range(self.FRAMES)]
        duration = self.FRAMES / self.FPS

        self._step(ctx, "pose_3d", 0.35)
        _write_json(
            scene / "frame_timeline.json",
            {
                "schema_version": "frame_timeline/1.0",
                "fps_nominal": self.FPS,
                "frame_count": self.FRAMES,
                "pts_s": pts,
            },
        )
        identity = [1.0, 0.0, 0.0, 0.0]
        _write_json(
            scene / "soma_track_77j.json",
            {
                "schema_version": "soma_track_77j/1.0",
                "timeline": "frame_timeline.json",
                "identity_model_type": "soma",
                "identity_coeffs": [0.0] * 128,
                "joint_count": 77,
                "rotation_format": "quat_wxyz",
                "provenance": "simulated",
                "frames": [
                    {"frame": i, "root_translation_m": [0.0, 0.0, round(-0.5 * t, 6)],
                     "rotations": [identity] * 77}
                    for i, t in enumerate(pts)
                ],
            },
        )

        self._step(ctx, "imu_turns", 0.6)
        _write_json(
            scene / "imu_g25.json",
            {
                "schema_version": "imu_g25/1.0",
                "timeline": "frame_timeline.json",
                "provenance": "simulated" if has_imu else "unavailable",
                "samples": [
                    {"frame": i, "g25": round(1.0 + 0.4 * ((i % 30) / 30.0), 4)}
                    for i in range(self.FRAMES)
                ]
                if has_imu
                else [],
            },
        )
        _write_json(
            scene / "turns.json",
            {
                "schema_version": "turns/1.0",
                "timeline": "frame_timeline.json",
                "provenance": "simulated",
                "turns": [
                    {"id": "T1", "side": "left", "start_frame": 0, "apex_frame": 15, "end_frame": 29},
                    {"id": "T2", "side": "right", "start_frame": 30, "apex_frame": 45, "end_frame": 59},
                ],
            },
        )

        self._step(ctx, "diorama", 0.8)
        if "diorama_usdz" in ctx.metadata.requested_outputs:
            write_usdz(scene / "diorama.usdz", [("diorama.usda", _PLACEHOLDER_USDA.encode())])

        _write_json(
            scene / "manifest.json",
            {
                "schema_version": "outboard_scene/1.0",
                "clip_id": clip_id,
                "video_filename": ctx.inputs["video"].name,
                "fps_nominal": self.FPS,
                "duration_s": duration,
                "pipeline_version": f"synthetic/{__version__}",
                "synthetic": True,
                "source_video_sha256": video_sha,
                "include_audio": False,
                "provenance": {
                    "imu": "simulated" if has_imu else "unavailable",
                    "lidar": "simulated" if has_terrain else "unavailable",
                    "pose_3d": "simulated",
                    "turns": "simulated",
                    "coaching": "simulated",
                    "per_ski_force": "unavailable",
                },
                "assets": {
                    "timeline": "frame_timeline.json",
                    "soma_rig_usdz": None,
                    "soma_track": "soma_track_77j.json",
                    "imu_g25": "imu_g25.json",
                    "terrain_plinth_usdz": None,
                    "turns": "turns.json",
                },
            },
        )
        self._step(ctx, "package", 0.9)


_PLACEHOLDER_USDA = """#usda 1.0
(
    defaultPrim = "Diorama"
    doc = "TurnPro synthetic placeholder diorama (not reconstructed data)"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Diorama" (
    kind = "component"
)
{
    def Mesh "Plinth"
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 1, 3, 2, 2, 3, 7, 6, 6, 7, 5, 4, 4, 5, 1, 0, 2, 6, 4, 0, 7, 3, 1, 5]
        point3f[] points = [(-0.5, 0, 0.5), (0.5, 0, 0.5), (-0.5, 0.1, 0.5), (0.5, 0.1, 0.5), (-0.5, 0, -0.5), (0.5, 0, -0.5), (-0.5, 0.1, -0.5), (0.5, 0.1, -0.5)]
        float3[] extent = [(-0.5, 0, -0.5), (0.5, 0.1, 0.5)]
        uniform token subdivisionScheme = "none"
    }
}
"""


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=None, separators=(",", ":"), sort_keys=True))


class CliRunner(Runner):
    """Runs `turnpro-companion reconstruct` from cli/ in the job's work dir.

    Command contract (see server/README.md):
      <TURNPRO_CLI_BIN> reconstruct --video=PATH --out=DIR --metadata=PATH
          --outputs=a,b [--clip-id=ID] [--boxes=PATH] [--imu=PATH]
          [--lidar=PATH] [--weights-dir=DIR] [--camera-presets=a,b]
          [--include-audio]
    The engine writes DIR/outboard_scene/ and optional DIR/diorama.usdz and
    DIR/comparison.mp4. JSON lines on stdout such as
    {"stage": "pose_3d", "progress": 0.4} update job progress.
    """

    name = "cli"
    KILL_GRACE_S = 5.0

    CAPS_TTL_S = 60.0

    def __init__(self, cli_bin: tuple[str, ...], weights_dir: Path | None):
        self.cli_bin = cli_bin
        self.weights_dir = weights_dir
        self._caps: tuple[float, dict[str, Any]] | None = None

    def capabilities(self) -> dict[str, Any]:
        # /v1/health is unauthenticated; do not walk the weights dir per call.
        now = time.monotonic()
        if self._caps is None or now - self._caps[0] > self.CAPS_TTL_S:
            self._caps = (now, self._probe())
        return self._caps[1]

    def _probe(self) -> dict[str, Any]:
        return {
            "device": detect_device(),
            "gemx_available": _find_files(self.weights_dir, GEMX_WEIGHTS),
            "soma_available": _find_files(self.weights_dir, SOMA_ASSETS),
            "ready": shutil.which(self.cli_bin[0]) is not None,
        }

    def build_command(self, ctx: JobContext, metadata_path: Path) -> list[str]:
        md = ctx.metadata
        cmd = [
            *self.cli_bin,
            "reconstruct",
            f"--video={ctx.inputs['video']}",
            f"--out={ctx.work_dir}",
            f"--metadata={metadata_path}",
            f"--outputs={','.join(md.requested_outputs)}",
        ]
        if md.clip_id:
            cmd.append(f"--clip-id={md.clip_id}")
        for field_name, flag in (("boxes", "--boxes"), ("imu_bundle", "--imu"), ("lidar_dem", "--lidar")):
            if field_name in ctx.inputs:
                cmd.append(f"{flag}={ctx.inputs[field_name]}")
        if self.weights_dir is not None:
            cmd.append(f"--weights-dir={self.weights_dir}")
        if md.camera_presets:
            cmd.append(f"--camera-presets={','.join(md.camera_presets)}")
        if md.include_audio:
            cmd.append("--include-audio")
        return cmd

    @staticmethod
    def child_env() -> dict[str, str]:
        # The engine has no use for the API token; keep it out of its environment.
        return {k: v for k, v in os.environ.items() if k != "TURNPRO_API_TOKEN"}

    def run(self, ctx: JobContext) -> None:
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        ctx.logs_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = ctx.work_dir / "metadata.json"
        metadata_path.write_text(ctx.metadata.model_dump_json())
        cmd = self.build_command(ctx, metadata_path)
        ctx.report("engine_start", 0.02)

        stderr_path = ctx.logs_dir / "engine.stderr.log"
        stdout_path = ctx.logs_dir / "engine.stdout.log"
        # stdout goes straight to a file and is tailed for progress lines. A
        # pipe would let any descendant that keeps it open stall the runner.
        with open(stderr_path, "wb") as stderr_fh, open(stdout_path, "wb") as stdout_fh, open(
            stdout_path, "rb"
        ) as progress_fh:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=ctx.work_dir,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_fh,
                    stderr=stderr_fh,
                    env=self.child_env(),
                    start_new_session=(os.name == "posix"),
                )
            except OSError as exc:
                raise JobFailed(f"could not start engine {self.cli_bin[0]!r}: {exc.strerror}") from exc

            pending = b""
            try:
                while True:
                    try:
                        rc = proc.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    finally:
                        pending = self._consume_progress(progress_fh, pending, ctx)
                    if ctx.cancel.is_set():
                        self._kill(proc)
                        raise JobCancelled()
                    if time.monotonic() > ctx.deadline:
                        self._kill(proc)
                        raise JobFailed("engine timed out (TURNPRO_JOB_TIMEOUT_S)")
            finally:
                if proc.poll() is None:
                    self._kill(proc)
                # The engine's own children (ffmpeg, data loaders) can outlive
                # it and hold the GPU. Clear what is left of its group.
                self._kill_group(proc)
            self._consume_progress(progress_fh, pending + b"\n", ctx)

        if rc != 0:
            tail = _tail(stderr_path, 800)
            raise JobFailed(f"engine exited with status {rc}" + (f": {tail}" if tail else ""))

    @staticmethod
    def _consume_progress(fh, pending: bytes, ctx: JobContext) -> bytes:
        """Read new stdout bytes, apply complete JSON progress lines, and
        return the unfinished tail. Lines over 64 KB are dropped."""
        data = pending + fh.read(1024 * 1024)
        *lines, rest = data.split(b"\n")
        for line in lines:
            CliRunner._apply_progress(line, ctx)
        return rest if len(rest) <= 64 * 1024 else b""

    @staticmethod
    def _apply_progress(line: bytes, ctx: JobContext) -> None:
        if not line.strip():
            return
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            return
        if isinstance(event, dict) and isinstance(event.get("progress"), (int, float)):
            stage = str(event.get("stage") or "running")
            # Reserve the last 10 % for validation and packaging.
            ctx.report(stage, 0.05 + 0.85 * min(max(float(event["progress"]), 0.0), 1.0))

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        if os.name != "posix":
            return
        # The group id is the reaped leader's pid. Probe first so an empty
        # group is left alone; the group cannot be recycled while a member
        # is still alive.
        try:
            os.killpg(proc.pid, 0)
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def _kill(self, proc: subprocess.Popen) -> None:
        if os.name == "posix":
            for sig, wait_s in ((signal.SIGTERM, self.KILL_GRACE_S), (signal.SIGKILL, 5.0)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    return
                try:
                    proc.wait(timeout=wait_s)
                    return
                except subprocess.TimeoutExpired:
                    continue
        else:
            proc.kill()
            proc.wait(timeout=5)


def _tail(path: Path, limit: int) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - limit))
            return fh.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def make_runner(settings: Settings) -> Runner:
    if settings.runner_backend == "synthetic":
        return SyntheticRunner()
    return CliRunner(settings.cli_bin, settings.weights_dir)


# -- post-processing ---------------------------------------------------------


def _regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def finalize_outputs(ctx: JobContext) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Validate runner output and publish artifacts. Runs in the worker thread."""
    ceiling = provenance_ceiling({name: True for name in ctx.inputs})
    scene_dir = ctx.work_dir / "outboard_scene"
    manifest = validate_scene_dir(scene_dir, ceiling)
    ctx.check()
    ctx.report("package", 0.92)

    ctx.artifacts_dir.mkdir(parents=True, exist_ok=True)
    published: list[Path] = []
    zip_path = ctx.artifacts_dir / "outboard_scene.zip"
    pack_scene_zip(scene_dir, zip_path)
    published.append(zip_path)

    requested = set(ctx.metadata.requested_outputs)
    if "diorama_usdz" in requested:
        for candidate in (ctx.work_dir / "diorama.usdz", scene_dir / "diorama.usdz"):
            if _regular_file(candidate):
                if not zipfile.is_zipfile(candidate):
                    raise BundleError("diorama.usdz is not a USDZ (zip) package")
                dest = ctx.artifacts_dir / "diorama.usdz"
                shutil.copyfile(candidate, dest)
                published.append(dest)
                break
    if "comparison_mp4" in requested:
        candidate = ctx.work_dir / "comparison.mp4"
        if _regular_file(candidate):
            dest = ctx.artifacts_dir / "comparison.mp4"
            shutil.copyfile(candidate, dest)
            published.append(dest)

    artifacts = []
    for path in published:
        ctx.check()
        kind, content_type = ARTIFACT_TYPES[path.name]
        artifacts.append(
            {
                "name": path.name,
                "kind": kind,
                "content_type": content_type,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "url": f"/v1/outboard/jobs/{ctx.job_id}/artifacts/{path.name}",
            }
        )
    return {k: manifest["provenance"][k] for k in PROVENANCE_FIELDS}, artifacts


# -- queue -------------------------------------------------------------------


class JobQueue:
    def __init__(self, settings: Settings, store: JobStore, runner: Runner):
        self.settings = settings
        self.store = store
        self.runner = runner
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._active: dict[str, JobContext] = {}
        self._tasks: list[asyncio.Task] = []
        self._shutting_down = False
        self.uploads_in_flight = 0

    def job_dir(self, job_id: str) -> Path:
        return self.settings.jobs_dir / job_id

    async def start(self) -> None:
        await asyncio.to_thread(self._remove_orphan_dirs)
        for job_id in self.store.fail_interrupted():
            log.warning("job %s was running at shutdown; marked failed", job_id)
            self._drop_scratch(job_id)
        for job_id in self.store.ids_with_status("queued"):
            self._queue.put_nowait(job_id)
        for i in range(self.settings.max_concurrent_jobs):
            self._tasks.append(asyncio.create_task(self._worker(), name=f"turnpro-worker-{i}"))
        if self.settings.job_ttl_hours:
            self._tasks.append(asyncio.create_task(self._sweeper(), name="turnpro-sweeper"))

    def _remove_orphan_dirs(self) -> None:
        """Delete job dirs with no record, e.g. an upload cut off by a crash."""
        if not self.settings.jobs_dir.is_dir():
            return
        for path in self.settings.jobs_dir.iterdir():
            if path.is_dir() and self.store.get(path.name) is None:
                log.warning("removing orphaned job directory %s", path.name)
                shutil.rmtree(path, ignore_errors=True)

    def at_capacity(self) -> bool:
        active = self.store.count_status("queued", "running") + self.uploads_in_flight
        return active >= self.settings.max_queued_jobs

    async def stop(self) -> None:
        self._shutting_down = True
        # Runner threads cannot be cancelled by asyncio. Signal them and let
        # each worker record the outcome before the tasks are torn down.
        active = list(self._active.values())
        for ctx in active:
            ctx.cancel.set()
        for ctx in active:
            await asyncio.to_thread(ctx.done.wait, 30)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def submit(self, job_id: str) -> None:
        self._queue.put_nowait(job_id)

    def is_active(self, job_id: str) -> bool:
        return job_id in self._active

    async def cancel(self, job_id: str, wait_s: float = 30.0) -> str | None:
        """Cancel an active job. Returns its previous status, or None if it
        was not active. Job files are removed once nothing is writing them."""
        previous = self.store.cancel(job_id)
        if previous is None:
            return None
        ctx = self._active.get(job_id)
        if ctx is not None:
            ctx.cancel.set()
            await asyncio.to_thread(ctx.done.wait, wait_s)
        else:
            # Queued, or claimed but not yet registered: no runner owns the
            # files, and a later claim() will fail because the status changed.
            await asyncio.to_thread(self.remove_files, job_id)
        return previous

    def remove_files(self, job_id: str) -> None:
        if job_id in self._active:
            return  # the worker removes them when the runner stops
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def _drop_scratch(self, job_id: str) -> None:
        # Inputs (the multi-GB video) and intermediates are not kept after a
        # job ends; artifacts and logs stay until DELETE or the TTL sweep.
        for sub in ("inputs", "work"):
            shutil.rmtree(self.job_dir(job_id) / sub, ignore_errors=True)

    async def _worker(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run_one(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:  # pragma: no cover - defensive
                log.exception("worker crashed on job %s", job_id)
            finally:
                self._queue.task_done()

    async def _run_one(self, job_id: str) -> None:
        if self._shutting_down:
            return
        record = self.store.get(job_id)
        if record is None or record.status != "queued":
            return
        job_dir = self.job_dir(job_id)
        ctx = JobContext(
            job_id=job_id,
            job_dir=job_dir,
            inputs={k: job_dir / "inputs" / v for k, v in record.inputs.items()},
            metadata=JobMetadata.model_validate(record.metadata),
            deadline=time.monotonic() + self.settings.job_timeout_s,
            report=lambda stage, p: self.store.set_progress(job_id, stage, p),
        )
        # Register before claiming so a cancel that lands after the claim
        # always finds the context.
        self._active[job_id] = ctx
        try:
            if not self.store.claim(job_id):
                return
            try:
                provenance, artifacts = await asyncio.to_thread(self._execute, ctx)
            except JobCancelled:
                if self._shutting_down:
                    self.store.fail(job_id, "server shut down while the job was running")
            except (JobFailed, BundleError) as exc:
                self.store.fail(job_id, str(exc))
            except Exception as exc:
                log.exception("job %s failed unexpectedly", job_id)
                self.store.fail(job_id, f"internal error: {type(exc).__name__}")
            else:
                if not self.store.succeed(job_id, provenance, artifacts):
                    log.info("job %s finished after it was cancelled", job_id)
        finally:
            self._active.pop(job_id, None)
            final = self.store.get(job_id)
            if final is None or final.status == "cancelled":
                await asyncio.to_thread(shutil.rmtree, job_dir, True)
            else:
                await asyncio.to_thread(self._drop_scratch, job_id)
            ctx.done.set()

    def _execute(self, ctx: JobContext) -> tuple[dict[str, str], list[dict[str, Any]]]:
        ctx.check()
        self.runner.run(ctx)
        ctx.check()
        return finalize_outputs(ctx)

    async def _sweeper(self) -> None:
        while True:
            try:
                await asyncio.to_thread(self.sweep_expired)
            except Exception:  # pragma: no cover - defensive
                log.exception("job sweep failed")
            await asyncio.sleep(3600)

    def sweep_expired(self) -> list[str]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.settings.job_ttl_hours)
        removed = []
        for job_id in self.store.terminal_finished_before(cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")):
            if job_id in self._active:
                continue
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
            self.store.delete(job_id)
            removed.append(job_id)
        return removed
