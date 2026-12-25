# Contributing to TurnPro Companions

Thank you for contributing. This repository is published as open-source software
under the Apache License 2.0.

## Pull request rules

1. Keep the repository public-safe: never commit private hostnames, IP
   addresses, credentials, tokens, personal videos, or personal GPS tracks.
2. Follow the license policy in `ATTRIBUTIONS.md`: do not introduce
   non-commercial weights (including `yolox_humanart.onnx` or SMPL/MANO assets)
   or GPL/AGPL runtime dependencies.
3. Preserve the one-clock `frame_timeline/1.0` invariant and four-state
   provenance rules (`measured` / `estimated` / `interpreted` / `simulated` /
   `unavailable`).
4. Include unit tests using synthetic fixtures (`pytest` for Python packages,
   `swift test` for `mac-studio/`).
