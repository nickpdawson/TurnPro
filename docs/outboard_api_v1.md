# TurnPro Outboard Round-Trip API Contract (`v1`)

This document defines the HTTP contract between a self-hosted or cloud GPU
outboard worker (`server/`) and any client (`cli/`, `mac-studio/`, or a
developer-gated TurnPro iOS TestFlight client).

## Authentication and host configuration

- The server binds via environment variables (`TURNPRO_SERVER_HOST`,
  `TURNPRO_SERVER_PORT`, `TURNPRO_WORK_DIR`, `TURNPRO_WEIGHTS_DIR`,
  `TURNPRO_API_TOKEN`, `TURNPRO_MAX_UPLOAD_MB`).
- When `TURNPRO_API_TOKEN` is set, every `/v1/*` endpoint except `/v1/health`
  requires `Authorization: Bearer <token>`.
- No hostnames, VPN addresses, or tokens are hardcoded in this repository.

## Endpoints

### 1. `GET /v1/health`

Returns server readiness and engine capabilities.

```json
{
  "status": "ok",
  "api_version": "v1",
  "engine": "turnpro-companion",
  "engine_version": "0.1.0",
  "device": "cuda",
  "gemx_available": true,
  "soma_available": true,
  "queue_depth": 0
}
```

### 2. `POST /v1/outboard/jobs`

Creates a reconstruction job. Accepts `multipart/form-data`:

- `video` (required file): `.mov` or `.mp4` ski clip.
- `metadata` (optional JSON string):
  ```json
  {
    "clip_id": "20261222_1113",
    "requested_outputs": ["outboard_scene", "diorama_usdz", "comparison_mp4"],
    "camera_presets": ["overhead", "side90", "mirrored_ghost"],
    "include_audio": false,
    "skier_level": "advanced",
    "client_version": "mac-studio/0.1.0"
  }
  ```
- `imu_bundle` (optional file): JSON or zip containing 100 Hz IMU + GPS data.
- `boxes` (optional file): `boxes/1.0` JSON supplying per-frame person bounding
  boxes `[x1, y1, x2, y2]` (from Apple Vision or TurnPro iOS `CaptureBundle`).
  When supplied, the server skips local 2D person detection.
- `lidar_dem` (optional file): GeoTIFF elevation tile; if omitted and GPS is
  present, the worker fetches USGS 3DEP 1m LiDAR when network is enabled, or
  marks `provenance.lidar = "unavailable"`.

Returns `202 Accepted`:

```json
{
  "job_id": "job_01j...",
  "status": "queued",
  "created_at": "2026-12-25T21:30:00Z",
  "poll_url": "/v1/outboard/jobs/job_01j..."
}
```

### 3. `GET /v1/outboard/jobs/{job_id}`

Returns honest job state (`queued`, `running`, `succeeded`, `failed`,
`cancelled`), stage progress, timing, provenance summary, and downloadable
artifact descriptors once `succeeded`.

```json
{
  "job_id": "job_01j...",
  "clip_id": "20261222_1113",
  "status": "succeeded",
  "stage": "complete",
  "progress": 1.0,
  "created_at": "2026-12-25T21:30:00Z",
  "started_at": "2026-12-25T21:30:01Z",
  "finished_at": "2026-12-25T21:34:12Z",
  "error": null,
  "provenance": {
    "imu": "measured",
    "lidar": "measured",
    "pose_3d": "estimated",
    "turns": "estimated",
    "coaching": "interpreted",
    "per_ski_force": "unavailable"
  },
  "artifacts": [
    {
      "name": "diorama.usdz",
      "kind": "diorama_usdz",
      "content_type": "model/vnd.usdz+zip",
      "size_bytes": 4312000,
      "sha256": "...",
      "url": "/v1/outboard/jobs/job_01j.../artifacts/diorama.usdz"
    },
    {
      "name": "outboard_scene.zip",
      "kind": "outboard_scene",
      "content_type": "application/zip",
      "size_bytes": 3890000,
      "sha256": "...",
      "url": "/v1/outboard/jobs/job_01j.../artifacts/outboard_scene.zip"
    }
  ]
}
```

### 4. `GET /v1/outboard/jobs/{job_id}/artifacts/{name}`

Streams the requested artifact with `Content-Type`, `Content-Length`, and
`ETag` (`sha256`). Rejects path traversal and unknown artifact names with
`400` / `404`.

### 5. `DELETE /v1/outboard/jobs/{job_id}`

Cancels a queued/running job or deletes stored job inputs and artifacts from
server disk (`200 OK` or `204 No Content`).

## Invariants for all clients (macOS, CLI, and iOS TestFlight)

1. `outboard_scene.zip` unpacks directly to a valid `outboard_scene/1.0`
   directory containing `manifest.json`, `frame_timeline.json`,
   `soma_track_77j.json` (+ optional `.bin`), `imu_g25.json`, `turns.json`, and
   optional `diorama.usdz` / `soma_rig.usdz`.
2. `include_audio` defaults to `false` (silent exports).
3. `provenance.per_ski_force` stays `"unavailable"` unless dual-foot force
   sensors are present.
4. No client may silently upgrade any provenance state returned by the server.
