# TurnPro Companions — AGENTS.md

This repository holds the open-source outboard companion tools for TurnPro
(`cli/`, `server/`, `mac-studio/`, `schema/`, `docs/`). It is designed for
public GitHub release under Apache-2.0.

## Binding rules

1. **Public-safe from commit 1:** never write internal hostnames, private LAN or
   VPN IPs, personal paths, API tokens, or personal ski clips/GPS tracks into
   this repository. All server hosts, ports, auth tokens, and weight directories
   must come from environment variables or CLI flags.
2. **License hygiene (`ATTRIBUTIONS.md`):** never reference or download
   `yolox_humanart.onnx` or optional SMPL/SMPL-X/MANO backends. Use pluggable
   `--boxes` (Apple Vision, TurnPro iOS `CaptureBundle` boxes, or an Apache-2.0
   COCO detector) and lock SOMA to `identity_model_type="soma"` with
   `identity_coeffs = 0`.
3. **Schema & protocol stability:** conform strictly to
   `schema/outboard_scene_1_0.schema.json` and `docs/outboard_api_v1.md`.
   Additive changes only.
4. **Four-state honesty & one-clock invariant:** never upgrade a provenance
   state (`measured` / `estimated` / `interpreted` / `simulated` /
   `unavailable`). Keep per-ski force `%` `unavailable` without dual-foot
   force sensors. Index every timeline through `frame_timeline/1.0`.
5. **Single merge authority:** feature agents work in isolated git worktrees
   under `~/tp-work/`, push feature branches (`<type>/<iid>-<slug>`, commit
   trailers `Refs: turnpro#<iid>`), run tests + independent adversarial review
   until `0 Blocker / 0 High / 0 Medium (PASS)`, and never merge to `main`.
6. **Writing style:** plain, short declarative sentences, sentence-case
   headings, minimal bold, no AI-cliché vocabulary.
