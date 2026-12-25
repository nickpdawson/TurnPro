# turnpro-companion CLI

Headless Python tool that turns a ski clip, plus optional 100 Hz IMU, GPS and
USGS 3DEP 1 m LiDAR, into an `outboard_scene/1.0` bundle: a slope-pitched
77-joint SOMA track, turn table, IMU load curve and a solid terrain relief
plinth (`.usdz`). It runs on Linux with CUDA and on Apple Silicon.

## Install

Python 3.10 or newer. Use a virtual environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'          # core + tests; enough for the synthetic backend
pip install -e '.[cuda]'         # Linux GPU: torch, py-soma-x 0.3.3, warp-lang
pip install -e '.[apple]'        # Apple Silicon: same packages, MPS build of torch
pip install -e '.[render]'       # optional usd-core for USDZ packaging
```

GEM-X is installed from source: clone `github.com/NVlabs/GEM-X` and
`pip install -e` it into the same environment. Keep its `LICENSE`,
`ATTRIBUTIONS.md` and `LICENSES/` files with your copy.

FFmpeg (`ffprobe`, `ffmpeg`) must be on `PATH` for real video.

## Weights

Download from Hugging Face only:

- `nvidia/GEM-X`: `body_s240000.ckpt`, `motion_native77_e774_s292175.ckpt`,
  `vitpose.pth`, and the Motion normaliser `motion_stats_raw.npz` that the
  body-video config names (NVIDIA Open Model License). Skip the detector
  checkpoint: the CLI never loads it.
- `nvidia/SOMA-X` v0.3.3: `SOMA_neutral.npz`, `SOMA_template_rig.usda`,
  `correctives_model.pt` (Apache-2.0).

Point the CLI at them with environment variables or flags. Nothing is
hard-coded:

| Variable | Flag | Meaning |
| --- | --- | --- |
| `TURNPRO_WEIGHTS_DIR` | `doctor --weights-dir` | folder holding the weight files |
| `TURNPRO_GEMX_CONFIG` | `--gemx-config` | GEM-X `body_video_native77.yaml` |
| `TURNPRO_SOMA_ASSETS` | `--soma-assets` | SOMA v0.3.3 asset folder |
| `TURNPRO_VISION_BRIDGE` | `--vision-bridge` | command that prints Apple Vision boxes |
| `TURNPRO_CACHE_DIR` | `--cache-dir` | where fetched USGS tiles go |
| `TURNPRO_USGS_3DEP_URL` | | override the public 3DEP image service (https only) |

## Person boxes are required

GEM-X's stock `motion-video` config loads a person detector trained on the
Human-Art dataset, which is licensed for non-commercial research only. This
CLI never loads it. `reconstruct --backend gemx` replaces GEM-X's detection
stage with your boxes, and refuses any detector, weight file or boxes file
whose name points at Human-Art. There is no override.

Supply boxes with `--boxes` as one of:

- `boxes/1.0` JSON (pixel `xyxy`, top-left origin, one entry per frame).
- Apple Vision `VNDetectHumanRectanglesRequest` results:
  `{"image_width", "image_height", "origin": "bottom_left", "observations": [{"frame_index" | "pts_s", "boundingBox": [x, y, w, h], "confidence"}]}`.
- A TurnPro CaptureBundle-style sidecar with a `person_boxes` block
  (`image_width`, `image_height`, `origin`, `samples` of `frame_index` or
  `pts_s`, `box` `[x, y, w, h]` normalized, `confidence`). The iOS app does
  not write this block yet; this is the shape an exporter should use.

Or pass `--vision-bridge CMD`: the CLI runs `CMD <video>` and reads Apple
Vision JSON from its stdout. On Linux, write a `PersonDetector` around an
Apache-2.0 COCO detector (`turnpro_companion.boxes.OnnxCocoDetector` documents
the expected ONNX I/O) and save its output as `boxes/1.0`.

## Commands

```sh
turnpro-companion doctor                       # devices, modules, weights, license problems (exit 2)
turnpro-companion reconstruct clip.mov --boxes boxes.json \
    --imu imu.json --gps gps.json --dem tile.tif --diorama --out scene --zip scene.zip
turnpro-companion reconstruct --backend synthetic --synthetic-terrain --synthetic-imu --diorama --out demo
turnpro-companion validate-scene scene.zip     # exit 1 on any problem
turnpro-companion inspect scene.zip [--json]
turnpro-companion mirror-compare scene.zip --strong T2 --weak T3 --out compare.json
turnpro-companion diorama --dem tile.tif --gps gps.json --imu-g25 scene/imu_g25.json --out plinth.usdz
```

`--backend synthetic` produces deterministic skiing kinematics on the same
77-joint layout, so every command runs without weights. Its pose, turns and
any synthetic terrain or IMU are marked `simulated`.

Inputs on the clip clock (seconds from the first video frame):

- IMU: `{"t_s": [...], "g25": [...]}` or `{"t_s", "ax", "ay", "az"}` in g.
  `--imu-offset-s` is added to `t_s` when the IMU has its own clock.
- GPS: `{"t_s": [...], "lat": [...], "lon": [...]}`.
- DEM: single-band GeoTIFF, geographic or UTM (WGS84/NAD83), uncompressed,
  LZW or Deflate. `--fetch-usgs` downloads a 3DEP tile around the GPS track
  only when asked; a failed fetch marks LiDAR `unavailable`.

## What the engine does

- GEM-X raw world predictions only. When a result was post-processed, the
  CLI reads `raw_predictions.pred_soma_params_global`; walking contact/IK is
  never applied, because it pins feet to the snow.
- SOMA is evaluated with `identity_model_type="soma"` and `identity_coeffs`
  set to 128 zeros: a neutral body under ski clothing.
- On Apple Silicon the image backbones run on MPS and the temporal Motion
  network and SOMA evaluation run on CPU (Metal has no float64; SOMA's sparse
  ops are not implemented on MPS).
- GEM-X works on a 30 Hz copy of the clip. Its output is mapped back onto the
  clip's real frame timestamps. Clip frames outside the span GEM-X analysed
  (`--start-s`, `--clip-duration-s`) are dropped from the bundle, not filled
  with a repeated edge pose; the timeline keeps the clip's own clock.
- Per-joint occlusion is not available from GEM-X. The track stores weights
  of 1.0 with `occlusion_provenance: unavailable`.
- Slope pitch: a body reconstructed against a level floor comes out upright
  on a 30 degree slope and reads as 30 degrees in the back seat. The
  correction rotates each frame forward about the ski's lateral axis, through
  the boots, by the downhill pitch sampled from the DEM along the GPS track.
  The synthetic backend builds its body on a level floor, so it always gets
  the correction. Whether GEM-X's gravity-view output needs it has not been
  checked on a measured slope, so for GEM-X it is off unless you pass
  `--slope-correction`; the slope profile is still written. The manifest's
  `slope_correction.skipped_reason` and `notes` say what happened.
- Mirror compare reflects the strong turn through the ski's forward plane,
  swaps left and right joints, and locks both turns by turn phase.
- Overhead metrics: upper/lower body separation and hip counter-rotation
  from the shoulder and hip lines seen from above.

## Bundle layout and contracts

The bundle follows `../schema/outboard_scene_1_0.schema.json` and
`../docs/outboard_api_v1.md`. Files: `manifest.json`, `frame_timeline.json`,
`soma_track_77j.json` (inline JSON, or a header plus `soma_track_77j.bin` with
`--track-encoding bin`), `imu_g25.json`, `turns.json`, optional
`diorama.usdz` and `slope_profile.json`. The zip unpacks flat to the same files.

Body frame in the track: metres, +Y up, +Z forward, +X to the skier's left.

One clock: every per-frame array has one row per entry in
`frame_timeline/1.0` (`pts_s`, strictly increasing seconds). Time-to-frame
lookups are binary searches over that table. Nothing uses nominal frame-rate
arithmetic.

Provenance (`measured`, `estimated`, `interpreted`, `simulated`,
`unavailable`):

- A derived value takes the weakest provenance of its inputs. Nothing is
  ever upgraded; `validate-scene` checks each file against the manifest.
- DEM bare earth (USGS 3DEP or a supplied tile) stands in for the snow surface, so slope and the
  slope-corrected pose are `estimated` at best.
- Per-ski force percentage stays `unavailable`. It needs a force sensor under
  each foot, and this CLI reads none.
- This CLI writes no coaching, so `coaching` is `unavailable`.
- Exports are silent: `exports.include_audio` is always `false`.

## Tests

```sh
pip install -e '.[dev]'
pytest
```

The suite uses synthetic fixtures only. Tests that need `usd-core` or Pillow
skip when those packages are missing.
