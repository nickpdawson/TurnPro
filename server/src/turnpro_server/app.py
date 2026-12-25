"""FastAPI application for docs/outboard_api_v1.md."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from . import __version__
from .config import Settings
from .models import (
    ArtifactDescriptor,
    HealthResponse,
    JobCreateResponse,
    JobMetadata,
    JobStatusResponse,
)
from .security import RequestGuard, check_bearer, is_safe_artifact_name, receive_multipart
from .store import JobRecord, JobStore, is_valid_job_id, new_job_id
from .worker import JobQueue, Runner, make_runner

log = logging.getLogger("turnpro_server")

_UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["video"],
                    "properties": {
                        "video": {"type": "string", "format": "binary"},
                        "metadata": {"type": "string", "description": "JSON JobMetadata"},
                        "imu_bundle": {"type": "string", "format": "binary"},
                        "boxes": {"type": "string", "format": "binary"},
                        "lidar_dem": {"type": "string", "format": "binary"},
                    },
                }
            }
        },
    }
}


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="job not found")


def _status_response(record: JobRecord) -> JobStatusResponse:
    return JobStatusResponse(
        job_id=record.job_id,
        clip_id=record.clip_id,
        status=record.status,  # type: ignore[arg-type]
        stage=record.stage,
        progress=record.progress,
        created_at=record.created_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
        error=record.error,
        provenance=record.provenance,  # type: ignore[arg-type]
        artifacts=[ArtifactDescriptor(**a) for a in record.artifacts]
        if record.status == "succeeded"
        else [],
    )


def create_app(settings: Settings | None = None, runner: Runner | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.check_exposure()
    runner = runner or make_runner(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(settings.work_dir, 0o700)
        except OSError:
            log.warning("could not restrict permissions on %s", settings.work_dir)
        store = JobStore(settings.db_path)
        queue = JobQueue(settings, store, runner)
        app.state.store = store
        app.state.queue = queue
        await queue.start()
        try:
            yield
        finally:
            await queue.stop()
            store.close()

    # With a token set, the interactive docs would only advertise the API to
    # unauthenticated callers.
    docs = {} if not settings.api_token else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(
        title="TurnPro companion server",
        version=__version__,
        lifespan=lifespan,
        **docs,
    )
    app.add_middleware(
        RequestGuard,
        allowed_hosts=settings.host_allowlist(),
        allowed_origins=set(settings.cors_origins),
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    def require_token(request: Request) -> None:
        check_bearer(request, settings.api_token)

    def store_of(request: Request) -> JobStore:
        return request.app.state.store

    def queue_of(request: Request) -> JobQueue:
        return request.app.state.queue

    def load_job(job_id: str, request: Request) -> JobRecord:
        if not is_valid_job_id(job_id):
            raise _not_found()
        record = store_of(request).get(job_id)
        if record is None:
            raise _not_found()
        return record

    @app.get("/v1/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        caps = runner.capabilities()
        return HealthResponse(
            status="ok" if caps.get("ready", True) else "degraded",
            engine_version=__version__,
            device=caps["device"],
            gemx_available=caps["gemx_available"],
            soma_available=caps["soma_available"],
            queue_depth=store_of(request).count_status("queued"),
            runner=runner.name,
        )

    api = APIRouter(prefix="/v1/outboard", dependencies=[Depends(require_token)])

    @api.post(
        "/jobs",
        status_code=202,
        response_model=JobCreateResponse,
        openapi_extra=_UPLOAD_OPENAPI,
    )
    async def create_job(request: Request) -> JobCreateResponse:
        store = store_of(request)
        queue = queue_of(request)
        # Refuse before reading a large body, not after.
        if queue.at_capacity():
            raise HTTPException(
                status_code=503, detail="job queue is full", headers={"Retry-After": "60"}
            )

        job_id = new_job_id()
        job_dir = settings.jobs_dir / job_id
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(parents=True, mode=0o700)
        queue.uploads_in_flight += 1
        try:
            upload = await receive_multipart(request, inputs_dir, settings.max_upload_bytes)
            raw_meta = upload.texts.get("metadata")
            try:
                payload = json.loads(raw_meta) if raw_meta and raw_meta.strip() else {}
                metadata = JobMetadata.model_validate(payload)
            except (ValueError, ValidationError) as exc:
                detail = exc.errors(include_url=False, include_input=False) if isinstance(
                    exc, ValidationError
                ) else f"metadata is not valid JSON: {exc}"
                raise HTTPException(status_code=422, detail=detail) from exc
            record = store.create(
                job_id,
                metadata.clip_id,
                metadata.model_dump(mode="json"),
                {name: path.name for name, path in upload.files.items()},
            )
        except BaseException:
            # Covers client disconnects (CancelledError) as well as rejections.
            await asyncio.to_thread(shutil.rmtree, job_dir, True)
            raise
        finally:
            queue.uploads_in_flight -= 1
        queue.submit(job_id)
        return JobCreateResponse(
            job_id=job_id,
            status="queued",
            created_at=record.created_at,
            poll_url=f"/v1/outboard/jobs/{job_id}",
        )

    @api.get("/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str, request: Request) -> JobStatusResponse:
        return _status_response(load_job(job_id, request))

    @api.head("/jobs/{job_id}/artifacts/{name}", include_in_schema=False)
    def head_artifact(job_id: str, name: str, request: Request):
        return get_artifact(job_id, name, request)

    @api.get("/jobs/{job_id}/artifacts/{name}")
    def get_artifact(job_id: str, name: str, request: Request):
        if not is_safe_artifact_name(name):
            raise HTTPException(status_code=400, detail="invalid artifact name")
        record = load_job(job_id, request)
        if record.status != "succeeded":
            raise HTTPException(status_code=404, detail="artifact not found")
        entry = next((a for a in record.artifacts if a["name"] == name), None)
        if entry is None:
            raise HTTPException(status_code=404, detail="artifact not found")

        artifacts_dir = (settings.jobs_dir / job_id / "artifacts").resolve()
        path = (artifacts_dir / name).resolve()
        if path.parent != artifacts_dir or not path.is_file():
            raise HTTPException(status_code=404, detail="artifact not found")

        etag = f'"{entry["sha256"]}"'
        headers = {"ETag": etag, "Cache-Control": "private, max-age=3600"}
        inm = request.headers.get("if-none-match", "")
        if etag in [t.strip() for t in inm.split(",")]:
            return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type=entry["content_type"], headers=headers, filename=name)

    @api.delete("/jobs/{job_id}", responses={200: {"model": JobStatusResponse}, 204: {}})
    async def delete_job(job_id: str, request: Request):
        record = load_job(job_id, request)
        store = store_of(request)
        queue = queue_of(request)
        previous = await queue.cancel(job_id)
        if previous is not None:
            # Active job: keep the record so pollers see "cancelled".
            cancelled = store.get(job_id)
            if cancelled is None:
                raise _not_found()
            return JSONResponse(
                status_code=200, content=_status_response(cancelled).model_dump(mode="json")
            )
        if queue.is_active(job_id):
            # Cancelled earlier but its runner has not stopped yet.
            raise HTTPException(status_code=409, detail="job is still stopping; retry shortly")
        await asyncio.to_thread(queue.remove_files, record.job_id)
        store.delete(job_id)
        return Response(status_code=204)

    app.include_router(api)
    return app
