# TurnPro Companion Studio (macOS)

A native SwiftUI + RealityKit coaching studio for `outboard_scene/1.0` bundles.
Real video stays on the left. The right pane shows the camera angles a slope
camera could not shoot, synced to the same clock.

## Requirements

- macOS 15 or later, Apple Silicon or Intel
- Swift 6 toolchain (Xcode 16 or later)

## Build and run

```sh
cd mac-studio
swift build
swift run TurnProCompanionMac
```

The app opens on a synthetic demo clip, so it works with no files at all.
Every stream in the demo is labelled `Simulated`. No real skier, place or
recording is involved.

Run the tests:

```sh
swift test
```

The tests make no network calls. The API client is tested against a mocked
`URLProtocol`.

## Using the studio

Drop any of these on the window, or use File > Open bundle:

- an `outboard_scene/1.0` bundle directory
- its `manifest.json`
- an `outboard_scene.zip` from the round-trip server
- a `.mov` or `.mp4`, to pair video with the open bundle

Keys:

| Key | Action |
| --- | --- |
| Space | Play or pause |
| Left / Right | Previous or next frame |
| 1 | Overhead separation |
| 2 | Side-on 90° |
| 3 | Mirrored strong-vs-weak ghost |
| 4 | Mountain atlas plinth |

Camera presets:

1. Overhead separation. Top-down. Red bar is the hip axis, blue bar the
   shoulder axis. The readout gives separation and hip counter-rotation
   against the ski line.
2. Side-on 90°. The camera sits on the lateral axis, perpendicular to the
   travel direction. The yellow plumb line drops from the centre of mass. The
   fore/aft readout uses the LiDAR slope pitch; with no pitch it shows
   Unavailable instead of guessing flat ground. Separation is read in the
   horizontal plane, not the slope plane.
3. Mirrored ghost. The skier's strongest turn (by peak g) is mirrored across
   the fall-line plane and phase-locked onto the weakest turn of the other
   direction: start meets start, apex meets apex, end meets end. An optional
   third lane shows `SIMULATED TARGET` (`simulated`) or `REFERENCE CLIP` (at
   most `estimated`). Load a reference with File > Load reference clip.
4. Mountain atlas. The bundle's `terrain_plinth_usdz` (or the server's
   `diorama.usdz`) with the track ribbon, banded by g25 load. Drag to orbit.

The bottom strip holds the g25 load curve, the slope-pitch profile, turn pills
(`T1`..`Tn`, jump to Transition, Apex or Finish), and the transport. Scrubbing,
stepping and pill jumps all land on a frame timestamp from
`frame_timeline/1.0`. Video seeks use zero tolerance and aim a little inside
the frame (up to 1 ms past the stored timestamp), because exporters round
timestamps and a seek to a rounded-down value would show the previous frame.
Playback is silent by default.

## Round-trip server

Server > Round-trip server speaks `docs/outboard_api_v1.md`:

1. `GET /v1/health` to check the server.
2. `POST /v1/outboard/jobs` with the video, optional IMU bundle, optional
   `boxes/1.0` person boxes and optional DEM. The body streams from a
   temporary file.
3. Polls `GET /v1/outboard/jobs/{id}` until the job ends.
4. Downloads `outboard_scene.zip` and `diorama.usdz`, checks size and SHA-256,
   unpacks and opens the scene.

The server URL defaults to `http://127.0.0.1:8780`. Point it at your own
server; nothing else is built in. A Bearer token, if your server needs one, is
stored in the macOS Keychain, keyed by server origin, and sent only to that
origin. Editing the URL to another origin swaps in that origin's stored token
(or none), so a token never follows a URL change. Polling, download and cancel
go to the server the job was submitted to. `GET /v1/health` is sent without a
token. Redirects are never followed. The panel warns when a token would cross
the network over plain `http`. If polling stops (Cancel, an error, a network
drop), Resume picks it up for the same job.

Artifact downloads only follow URLs on the configured server for the current
job. Before unpacking, the studio reads the zip's directory and refuses
absolute or `..` names, symlinks, zip64 archives, more than 10,000 entries or
more than 4 GiB unpacked. Unpacked copies are deleted when another bundle
opens and on quit. Bundle paths that leave the bundle directory are refused.
The one exception is the video: the reference exporter may link it from
elsewhere, so a video symlink to a regular file is followed.

## Provenance

Every layer carries one of `measured`, `estimated`, `interpreted`,
`simulated`, `unavailable`. The studio never raises a state:

- When a sub-file and the manifest disagree, the weaker state is shown and a
  note is added.
- The job record's provenance is folded in the same way after a download.
- Per-ski force is always shown as `Unavailable`. The studio has no input for
  dual-foot force sensors.
- Coaching reads are at most `interpreted`. 3D pose and turns are at most
  `estimated`.
- Frames the track marks `unavailable` in `frame_states` show no figure, rig,
  guide lines or readout. Interpolated frames take the weaker of their two
  neighbours.
- Separation and fore/aft are at most `interpreted` while bone lengths are
  guessed (see below).
- The slope profile is no stronger than the path it was sampled along: the
  pose track for per-frame pitch, the turns for per-turn means. Fore/aft also
  folds in the slope state.
- The mirrored ghost is no stronger than the pose track or the turns, and at
  most `interpreted`, because picking the strong turn is a judgement. A
  reference lane is no stronger than the reference clip's pose or turns.

## Layout

```
Package.swift
Sources/TurnProCompanionCore/     library, no UI
  SceneModels.swift               Codable models for the bundle files
  FrameTimeline.swift             PTS table, O(log N) lookup
  Provenance.swift                state order and the non-upgrade rule
  SomaTrack.swift                 track decode, bounds checks, forward kinematics
  CoachingMath.swift              mirroring, separation, fore/aft, curve sampling
  CameraPresets.swift             preset camera poses
  SceneBundle.swift               loader, writer, path safety, zip extraction
  OutboardAPIClient.swift         HTTP client, multipart, downloads
  TokenStore.swift                Keychain and in-memory token stores
  SyntheticDemoBundleFactory.swift
Sources/TurnProCompanionMac/      SwiftUI + RealityKit app
Tests/TurnProCompanionCoreTests/  Swift Testing suite
```

## Bundle files read

`manifest.json` follows `schema/outboard_scene_1_0.schema.json`. The other
files follow the reference exporter: `frame_timeline.json`
(`frame_timeline/1.0`), `soma_track_77j.json` plus optional `.bin`
(`soma_track_77j/1.0`, float32 little-endian), `imu_g25.json` and
`turns.json`. Unknown keys are ignored. From the track file the studio also
reads `frame_states` and `placement.slope_pitch_deg` (per-frame slope pitch,
preferred over the per-turn `lidar_mean_pitch_deg`).

Joint translations come from, in order: `rest_offsets_m` in the track file (an
optional, additive key), the rig USDZ's rest transforms once the rig loads, or
bone lengths guessed from joint names. Guessed lengths are good enough to draw
but not to measure, so the separation and fore/aft readouts stay
`interpreted` and a note says so until real lengths are known. Hips are found
by walking up from each foot, because rigs disagree on names (`LeftLeg` is the
hip in SOMA and the knee in Mixamo).

## Not in this version

Video export, 3D telestration, voiceover and lodge theater output are not
built yet.

## License

Apache-2.0. See the repository `LICENSE`.
