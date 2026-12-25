# TurnPro companion server

A small FastAPI job server that runs TurnPro outboard 3D reconstruction on a
GPU host you control and hands the results back to clients (`cli/`,
`mac-studio/`, or a TurnPro iOS build). It implements
[`docs/outboard_api_v1.md`](../docs/outboard_api_v1.md) and returns
`outboard_scene/1.0` bundles that match
[`schema/outboard_scene_1_0.schema.json`](../schema/outboard_scene_1_0.schema.json).

Typical hosts: a Linux box with an NVIDIA GPU on your LAN, reached over
WireGuard or Tailscale, or a rented cloud GPU instance (Hetzner, for example).
Everything about a deployment comes from `TURNPRO_*` environment variables.
Nothing is hardcoded.

## Install

Python 3.10 or newer.

```sh
python3 -m venv .venv
.venv/bin/pip install ./server          # or: pip install -e './server[dev]' for tests
```

The reconstruction engine is the `turnpro-companion` command from `cli/`.
Install it into the same environment, or point `TURNPRO_CLI_BIN` at it.
Model weights (GEM-X, SOMA) are not part of this repository; download them
from their upstream registries under their own terms (see `ATTRIBUTIONS.md`)
and set `TURNPRO_WEIGHTS_DIR`.

## Run

```sh
# Loopback only, no token needed:
turnpro-companion-server

# Try the whole round trip without a GPU or weights:
TURNPRO_RUNNER_BACKEND=synthetic turnpro-companion-server

# Serve a private network interface:
TURNPRO_SERVER_HOST=<private-interface-address> \
TURNPRO_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
TURNPRO_WEIGHTS_DIR=/opt/turnpro/weights \
turnpro-companion-server
```

`python -m turnpro_server` works the same way. `--host` and `--port` override
the environment, and `--check-config` validates settings and exits.

The server refuses to bind a non-loopback address without `TURNPRO_API_TOKEN`.
Set `TURNPRO_ALLOW_NO_AUTH=1` only if a VPN or reverse proxy in front of it
already authenticates every client; without a token, clients that reach the
server by a DNS name also need that name in `TURNPRO_ALLOWED_HOSTS`. The server speaks plain HTTP: keep it on a
private network or VPN, or put a TLS reverse proxy in front of it.

Browser protections:

- A `POST` or `DELETE` carrying an `Origin` header that is not listed in
  `TURNPRO_CORS_ORIGINS` gets `403`. This stops web pages from submitting or
  deleting jobs through the user's browser. Native clients send no `Origin`.
- Without a token, requests whose `Host` is not `localhost`, `127.0.0.1`,
  `::1`, the bind address, or a name in `TURNPRO_ALLOWED_HOSTS` get `400`.
  This blocks DNS-rebinding attacks on a loopback server. With a token the
  check only runs if `TURNPRO_ALLOWED_HOSTS` is set.
- With a token set, `/docs`, `/redoc` and `/openapi.json` are turned off.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `TURNPRO_SERVER_HOST` | `127.0.0.1` | Bind address. |
| `TURNPRO_SERVER_PORT` | `8780` | Bind port. |
| `TURNPRO_WORK_DIR` | `~/.local/share/turnpro-companion-server` | `jobs.db`, uploads, logs, artifacts. |
| `TURNPRO_WEIGHTS_DIR` | unset | Passed to the engine as `--weights-dir`; also checked for GEM-X/SOMA files by `/v1/health`. |
| `TURNPRO_API_TOKEN` | unset | Bearer token for every `/v1/*` route except `/v1/health`. At least 16 characters. |
| `TURNPRO_MAX_UPLOAD_MB` | `4096` | Largest request body. Larger uploads get `413` while streaming. |
| `TURNPRO_RUNNER_BACKEND` | `cli` | `cli` runs the engine; `synthetic` returns placeholder scenes. |
| `TURNPRO_CLI_BIN` | `turnpro-companion` | Engine command; may include arguments. |
| `TURNPRO_MAX_CONCURRENT_JOBS` | `1` | Jobs run at once. |
| `TURNPRO_MAX_QUEUED_JOBS` | `32` | Queued plus running jobs before `POST` returns `503`. |
| `TURNPRO_JOB_TIMEOUT_S` | `3600` | Per-job wall-clock limit. |
| `TURNPRO_JOB_TTL_HOURS` | `168` | Finished jobs are deleted after this long. `0` keeps them. |
| `TURNPRO_CORS_ORIGINS` | empty | Comma-separated browser origins. `*` is rejected. |
| `TURNPRO_ALLOWED_HOSTS` | empty | Extra `Host` header names to accept (see below). |
| `TURNPRO_ALLOW_NO_AUTH` | `0` | Allow a non-loopback bind without a token. |

`deploy/server.env.example` documents the same variables in file form.

## API summary

| Method and path | Result |
| --- | --- |
| `GET /v1/health` | Readiness, device, weight availability, queue depth. Never needs a token. |
| `POST /v1/outboard/jobs` | `202` with `job_id` and `poll_url`. Multipart fields: `video` (`.mov`/`.mp4`, required), `metadata` (JSON string), `imu_bundle` (`.json`/`.zip`), `boxes` (`.json`), `lidar_dem` (`.tif`). |
| `GET /v1/outboard/jobs/{job_id}` | Status, stage, progress, timing, provenance, artifact descriptors. |
| `GET /v1/outboard/jobs/{job_id}/artifacts/{name}` | The file, with `ETag: "<sha256>"`, `Content-Length` and `Cache-Control: private, max-age=3600`. Honours `If-None-Match`. |
| `DELETE /v1/outboard/jobs/{job_id}` | Queued or running job: cancels it, removes its files, returns `200` with the `cancelled` status. Finished job: removes its files and record, returns `204`. |

Example with `curl`:

```sh
SERVER=http://127.0.0.1:8780
AUTH="Authorization: Bearer $TURNPRO_API_TOKEN"
curl -sH "$AUTH" -F video=@run.mov \
     -F 'metadata={"clip_id":"run_01","requested_outputs":["outboard_scene","diorama_usdz"]}' \
     "$SERVER/v1/outboard/jobs"
curl -sH "$AUTH" "$SERVER/v1/outboard/jobs/<job_id>"
curl -sH "$AUTH" -o outboard_scene.zip "$SERVER/v1/outboard/jobs/<job_id>/artifacts/outboard_scene.zip"
```

Error codes: `400` bad multipart, unsafe filename, unknown field, or bad
artifact name; `401` missing or wrong token; `404` unknown job or artifact;
`413` upload too large; `415` not multipart; `422` invalid metadata; `503`
queue full.

## What the server guarantees

- Every published `outboard_scene.zip` has `manifest.json`,
  `frame_timeline.json`, `soma_track_77j.json`, `imu_g25.json` and
  `turns.json` at its root, and the manifest validates against
  `outboard_scene/1.0`. Output that fails is reported as a failed job.
- Provenance is never upgraded. The server works out the strongest state each
  field may claim from the uploaded inputs (no `imu_bundle` means `imu` must be
  `unavailable`; `per_ski_force` is always `unavailable` because API v1 has no
  foot-force input) and fails any job whose engine claims more. The check
  covers the manifest and the `provenance` field inside `imu_g25.json`,
  `turns.json` and `soma_track_77j.json`. Provenance keys the server does not
  know may only be `unavailable`.
- `frame_timeline.json` must declare `frame_timeline/1.0`, and
  `soma_track_77j.json` must use `identity_model_type: "soma"` with all
  `identity_coeffs` equal to 0.
- Requested outputs the engine did not produce are left out of `artifacts`.
  They are never faked.
- Client filenames are never used as paths. Uploads are written to fixed names
  inside the job directory, and scenes containing symlinks or asset paths
  outside the bundle are rejected.
- Job directories without a database record (an upload cut off by a crash)
  are removed at startup.
- Inputs and intermediate files are deleted when a job ends. Artifacts and
  engine logs stay until `DELETE` or the TTL sweep.
- The API token is not passed to the engine process.

## Engine contract (`cli` backend)

The server runs, in a fresh per-job working directory:

```text
<TURNPRO_CLI_BIN> reconstruct --video=PATH --out=DIR --metadata=PATH
    --outputs=outboard_scene[,diorama_usdz][,comparison_mp4]
    [--clip-id=ID] [--boxes=PATH] [--imu=PATH] [--lidar=PATH]
    [--weights-dir=DIR] [--camera-presets=a,b] [--include-audio]
```

The engine must write `DIR/outboard_scene/` (the unpacked bundle) and may
write `DIR/diorama.usdz` (or `DIR/outboard_scene/diorama.usdz`) and
`DIR/comparison.mp4`. Exit status `0` means success. JSON lines on stdout such
as `{"stage": "pose_3d", "progress": 0.4}` update the job's stage and
progress. The last 800 bytes of stderr become the job's `error` on failure.
Cancellation and timeouts send `SIGTERM` to the engine's process group, then
`SIGKILL` after 5 seconds. When the engine exits for any reason, anything
left in its process group is killed.

Person boxes come from the client (`boxes`, from Apple Vision or a TurnPro
`CaptureBundle`). The server never downloads a person detector itself.

## Synthetic backend

`TURNPRO_RUNNER_BACKEND=synthetic` produces a deterministic, schema-valid
scene and a small placeholder `diorama.usdz` (a plain box) in well under a
second. Its manifest carries `"synthetic": true` and labels its data
`simulated`, or `unavailable` where no matching input was uploaded. Use it to
test clients end to end; never show its output as analysis.

## Docker

```sh
docker build -t turnpro-companion-server server/
docker run --rm -p 127.0.0.1:8780:8780 \
  -e TURNPRO_API_TOKEN=replace-with-a-long-random-token \
  -v turnpro-data:/data -v /path/to/weights:/weights:ro \
  turnpro-companion-server
```

Inside the container the server binds `0.0.0.0`, so a token is required.
For NVIDIA GPUs build with a CUDA base image (`--build-arg BASE_IMAGE=...`, see
the Dockerfile) and run with `--gpus all`. Install the engine with
`--build-arg ENGINE_PIP_SPEC=...` or a derived image.

## systemd

`deploy/turnpro-companion-server.service.example` runs the server from a
virtualenv in `/opt/turnpro/venv` as user `turnpro`, reading
`/etc/turnpro/server.env`.

## Tests

```sh
cd server
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

The suite covers the full round trip with the synthetic runner, bearer auth,
upload limits, path traversal, malformed metadata, cancellation and cleanup,
the CLI runner (with a stand-in engine), restart recovery, and a scan that
fails if private IP addresses, home paths, email addresses or credentials
appear anywhere under `server/`. To also check for your own hostnames or
domains without publishing them, list them one per line in a file outside the
repository and set `TURNPRO_SAFETY_DENYLIST=/path/to/that/file`.
