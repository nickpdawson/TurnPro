# Third-party attributions and license policy

TurnPro Companions source code is licensed under Apache-2.0 (`LICENSE`).
Pretrained model weights are never committed to this repository; users obtain
them from upstream registries under their respective terms.

## Allowed runtime components

| Component | Source | License | Notes |
| --- | --- | --- | --- |
| `py-soma-x` + native SOMA assets (`SOMA_neutral.npz`, `SOMA_template_rig.usda`, `correctives_model.pt`) | `nvidia/SOMA-X` (`v0.3.3`) | Apache-2.0 | Use native `identity_model_type="soma"` only. |
| `NVlabs/GEM-X` source code | `github.com/NVlabs/GEM-X` | Apache-2.0 + per-file `OpenMDW-1.1`, MIT, BSD-3-Clause, Meta SAM License | Retain upstream `LICENSE`, `ATTRIBUTIONS.md`, and `LICENSES/LicenseRef-OpenMDW-1.1.txt`. |
| `nvidia/GEM-X` weights (`body_s240000.ckpt`, `motion_native77_e774_s292175.ckpt`, `vitpose.pth`) | `huggingface.co/nvidia/GEM-X` | NVIDIA Open Model License Agreement | Commercially usable; include `NOTICE` if redistributing weights. |
| `warp-lang`, `usd-core` (TOST-1.0), `torch`, `scipy`, `cholespy`, `trimesh`, `rtree`, `onnxruntime`, `transformers` | PyPI | Apache-2.0 / MIT / BSD / TOST-1.0 | Zero GPL/AGPL Python runtime dependencies. |
| USGS 3DEP 1m LiDAR elevation tiles | USGS The National Map | Public domain (US Government work) | Downloaded on demand from public USGS endpoints. |

## Excluded components (do not ship or download)

1. **`yolox_humanart.onnx` (`yolox_x_8xb8-300e_humanart`)**: trained on the
   non-commercial Human-Art dataset. Never reference, download, or bundle it in
   this repository. Supply person boxes via `--boxes` using Apple Vision
   (`VNDetectHumanRectanglesRequest` on macOS), TurnPro iOS `CaptureBundle`
   boxes, or an Apache-2.0 COCO person detector on Linux.
2. **Optional SMPL, SMPL-X, and MANO identity backends**: governed by separate
   non-commercial research licenses. Never load them; lock SOMA to native
   `identity_model_type="soma"` with `identity_coeffs = 0`.
