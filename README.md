# TurnPro Companions

Open-source outboard 3D ski analysis companions for TurnPro: a cross-platform
Python CLI (`cli/`), a self-hosted GPU round-trip worker API (`server/`), and a
native macOS SwiftUI + RealityKit studio app (`mac-studio/`).

## What this is for

Real 4K video stays primary. The 3D model earns its keep where a single slope
camera cannot go:

1. **Missing camera angles synced to real video:** top-down overhead view
   (upper/lower body separation and hip counter-rotation) and true 90-degree
   side-on view (fore/aft balance over the downhill slope).
2. **Mirrored strong-vs-weak turn comparison:** mirror the skier's own stronger
   turn across the ski plane and lock it in time against the weaker turn, with
   an optional third simulated target or recorded reference skier.
3. **Terrain-anchored Mountain Atlas dioramas:** USGS 3DEP 1m LiDAR slope relief
   plinth (`.usdz`) paired with 100 Hz IMU load timing (`g25`).

## Feature parity

- **`cli/` (Linux CUDA & macOS Apple Silicon):** headless, scriptable pipeline
  converting ski video + optional 100 Hz IMU + USGS 1m LiDAR into
  `outboard_scene/1.0` bundles, solid relief plinth `.usdz` dioramas, and
  silent side-by-side comparison exports.
- **`server/` (Self-hosted GPU worker):** thin FastAPI job server
  (`POST /v1/outboard/jobs`, `GET /v1/outboard/jobs/{id}`, artifact download)
  for running the CLI engine on a dedicated Linux GPU host or cloud GPU
  instance, configured entirely through environment variables.
- **`mac-studio/` (macOS SwiftUI + RealityKit):** interactive 60/120 fps
  GPU-skinned studio scrubber pairing real video on the left with synced
  Overhead, 90-degree Side-On, and Mirrored Ghost views on the right, plus
  direct job submission to any compatible `server/` instance.

## Engineering invariants

- **One-clock timeline:** video, 3D rig, IMU load curve, and turn pills index
  through `frame_timeline/1.0` presentation timestamps (never nominal FPS math).
- **Four-state honesty:** every metric carries its provenance (`measured`,
  `estimated`, `interpreted`, `simulated`, or `unavailable`). No layer upgrades
  a provenance state. Per-ski load `%` stays `unavailable` without dual-foot
  force sensors.
- **Slope-pitched neutral rig:** skiing uses raw global SOMA parameters (never
  walking Contact/IK), pitched into real downhill LiDAR slope angle, with
  neutral athletic outerwear (`identity_coeffs = 0`) and silent exports by
  default.

## Repository layout

- `schema/` — versioned JSON schemas (`outboard_scene/1.0`, `frame_timeline/1.0`)
- `docs/` — protocol contracts (`outboard_api_v1.md`) and architecture notes
- `cli/` — Python CLI and shared reconstruction/export engine
- `server/` — self-hosted FastAPI round-trip job server and GPU worker
- `mac-studio/` — macOS SwiftUI + RealityKit studio companion

## License

Apache License 2.0. See `LICENSE`, `NOTICE`, and `ATTRIBUTIONS.md`.
