"""3D body reconstruction: GEM-X + SOMA v0.3.3 adapter and a synthetic backend.

GEM-X path (`backend="gemx"`):

* Person boxes always come from `--boxes`. GEM-X's stock `motion-video`
  pipeline loads a Human-Art YOLOX detector from its config; this adapter
  swaps that stage for a detector that replays the supplied boxes, so the
  stock detector is never constructed.
* Only raw predictions are read: `raw_predictions.pred_soma_params_global`
  when the result was post-processed, the top-level field otherwise. The
  walking contact/IK post-process pins feet to the floor and is never run.
* SOMA is evaluated with `identity_model_type="soma"` and the 128-D
  `identity_coeffs` zeroed for every frame, so the body shape cannot drift
  toward bare anatomy regressed through a ski jacket.
* On Apple Silicon the image backbones run on MPS. The temporal Motion
  network and SOMA evaluation stay on CPU: Metal has no float64 and SOMA's
  sparse CSR ops raise `NotImplementedError` on MPS.

Synthetic path (`backend="synthetic"`): deterministic skiing kinematics on
the same 77-joint layout, so every command and test runs without the ~7 GB
of weights. Its output is `simulated`, never `estimated`.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .boxes import BoxTrack, assert_detector_allowed
from .provenance import Provenance
from .timeline import FrameTimeline

SOMA_VERSION = "0.3.3"
GEMX_PREDICTION_KEY = "raw_predictions.pred_soma_params_global"
IDENTITY_DIM = 128
GEMX_RATE_HZ = 30.0

# SOMA's public 77-joint layout (Root excluded): Hips, Spine1, Spine2, Chest,
# 7 head/neck joints, 28 per arm+hand, 5 per leg. Real runs read the names
# from the SOMA runtime; this list follows the documented layout and is used
# by the synthetic backend and as a fallback.
_FINGERS = [("Thumb", 3), ("Index", 4), ("Middle", 4), ("Ring", 4), ("Pinky", 4)]


def _side_names(side: str) -> tuple[list[str], list[str]]:
    arm = [f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm", f"{side}Hand"]
    for finger, n in _FINGERS:
        arm += [f"{side}Hand{finger}{k}" for k in range(1, n + 1)] + [f"{side}Hand{finger}End"]
    leg = [f"{side}Leg", f"{side}Shin", f"{side}Foot", f"{side}ToeBase", f"{side}ToeEnd"]
    return arm, leg


_L_ARM, _L_LEG = _side_names("Left")
_R_ARM, _R_LEG = _side_names("Right")
SOMA77_JOINT_NAMES: tuple[str, ...] = tuple(
    ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd", "Jaw", "LeftEye", "RightEye"]
    + _L_ARM + _R_ARM + _L_LEG + _R_LEG
)
assert len(SOMA77_JOINT_NAMES) == 77
ROOT_JOINT = "Hips"


class EngineError(RuntimeError):
    pass


class EngineUnavailable(EngineError):
    """A backend's dependencies or weights are missing."""


# -- configuration ----------------------------------------------------------------

@dataclass(frozen=True)
class SomaConfig:
    """Body-model settings. Validation makes the license and skiing rules hard to bypass."""

    identity_model_type: str = "soma"
    identity_coeffs: tuple[float, ...] = (0.0,) * IDENTITY_DIM
    soma_version: str = SOMA_VERSION
    contact_ik_disabled: bool = True
    prediction_key: str = GEMX_PREDICTION_KEY
    # Requests to whatever skins the mesh (mac-studio, iOS). This CLI exports
    # joints only and applies neither; `mesh_exported` in to_json says so.
    render_outerwear_loft: bool = True     # neutral athletic outerwear loft over the neutral body
    render_tucked_boot_feet: bool = True   # bare-foot vertices collapsed inside the boot shell

    def __post_init__(self) -> None:
        if self.identity_model_type != "soma":
            raise EngineError(
                f"identity_model_type must be 'soma' (got {self.identity_model_type!r}); "
                "SMPL, SMPL-X, MANO and MHR identity backends are not allowed"
            )
        if len(self.identity_coeffs) != IDENTITY_DIM or any(c != 0.0 for c in self.identity_coeffs):
            raise EngineError("identity_coeffs must be 128 zeros (neutral SOMA identity)")
        if self.soma_version != SOMA_VERSION:
            raise EngineError(f"only SOMA v{SOMA_VERSION} is supported (got {self.soma_version})")
        if not self.contact_ik_disabled:
            raise EngineError("walking contact/IK must stay disabled for skiing")
        if self.prediction_key != GEMX_PREDICTION_KEY:
            raise EngineError(f"prediction_key must be {GEMX_PREDICTION_KEY!r}")

    def to_json(self) -> dict:
        d = asdict(self)
        d["identity_coeffs"] = "zeros(128)"
        d["identity_coeffs_zeroed"] = True
        d["mesh_exported"] = False
        return d


def lock_identity(params: dict) -> dict:
    """Return a copy of SOMA params with `identity_coeffs` zeroed (same shape and dtype)."""
    out = dict(params)
    if "identity_coeffs" not in out:
        raise EngineError("SOMA params have no identity_coeffs to lock")
    ic = out["identity_coeffs"]
    out["identity_coeffs"] = ic * 0 if hasattr(ic, "__mul__") else np.zeros_like(ic)
    return out


def select_raw_global(result: dict) -> dict:
    """Pick GEM-X's raw world-space SOMA params, never the contact/IK output."""
    if not isinstance(result, dict):
        raise EngineError("GEM-X result must be a dict")
    if result.get("postprocessing"):
        raw = result.get("raw_predictions")
        if not isinstance(raw, dict) or "pred_soma_params_global" not in raw:
            raise EngineError("post-processed GEM-X result lacks raw_predictions.pred_soma_params_global")
        return raw["pred_soma_params_global"]
    if "raw_predictions" in result and isinstance(result["raw_predictions"], dict) \
            and "pred_soma_params_global" in result["raw_predictions"]:
        return result["raw_predictions"]["pred_soma_params_global"]
    if "pred_soma_params_global" not in result:
        raise EngineError("GEM-X result has no pred_soma_params_global")
    coords = result.get("coordinates", {}).get("global", "")
    if "contact_ik" in str(coords):
        raise EngineError("GEM-X result is contact/IK corrected but carries no raw predictions")
    return result["pred_soma_params_global"]


# -- devices ----------------------------------------------------------------------

@dataclass
class DevicePlan:
    features: str   # image backbones (ViTPose-77, body Pose)
    motion: str     # temporal Motion network
    soma: str       # SOMA forward kinematics

    def to_json(self) -> dict:
        return asdict(self)


def _torch():
    try:
        import torch  # type: ignore
        return torch
    except ImportError:
        return None


def plan_devices(prefer: str = "auto") -> DevicePlan:
    torch = _torch()
    cuda = bool(torch is not None and torch.cuda.is_available())
    mps = bool(torch is not None and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
    if prefer not in ("auto", "cuda", "mps", "cpu"):
        raise EngineError(f"unknown device {prefer!r}")
    if prefer == "cuda" and not cuda:
        raise EngineUnavailable("CUDA requested but torch.cuda is not available")
    if prefer == "mps" and not mps:
        raise EngineUnavailable("MPS requested but torch.backends.mps is not available")
    if prefer == "cuda" or (prefer == "auto" and cuda):
        return DevicePlan("cuda", "cuda", "cuda")
    if prefer == "mps" or (prefer == "auto" and mps):
        return DevicePlan("mps", "cpu", "cpu")
    return DevicePlan("cpu", "cpu", "cpu")


def float64_to_float32(tree: Any) -> Any:
    """Cast float64 arrays/tensors in a nested structure to float32 for Metal.

    Raises if a finite value would overflow float32 rather than turning it
    into infinity.
    """
    f32_max = float(np.finfo(np.float32).max)
    torch = _torch()
    if torch is not None and isinstance(tree, torch.Tensor):
        if tree.dtype == torch.float64:
            finite = tree[torch.isfinite(tree)]
            if finite.numel() and float(finite.abs().max()) > f32_max:
                raise EngineError("float64 value exceeds float32 range")
            return tree.to(torch.float32)
        return tree
    if isinstance(tree, np.ndarray):
        if tree.dtype == np.float64:
            finite = tree[np.isfinite(tree)]
            if finite.size and float(np.abs(finite).max()) > f32_max:
                raise EngineError("float64 value exceeds float32 range")
            return tree.astype(np.float32)
        return tree
    if isinstance(tree, dict):
        return {k: float64_to_float32(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(float64_to_float32(v) for v in tree)
    return tree


# -- result container -------------------------------------------------------------

@dataclass
class Reconstruction:
    joint_names: tuple[str, ...]
    joints_global_m: np.ndarray      # (F, 77, 3), Y up
    root_translation_m: np.ndarray   # (F, 3)
    root_quat_wxyz: np.ndarray       # (F, 4)
    occlusion: np.ndarray            # (F, 77), 1 = visible, 0 = hidden
    backend: str
    pose_provenance: Provenance
    soma_config: SomaConfig = field(default_factory=SomaConfig)
    devices: DevicePlan | None = None
    notes: list[str] = field(default_factory=list)
    timeline: FrameTimeline | None = None      # set when the engine trimmed the clip's frames
    occlusion_provenance: Provenance = Provenance.UNAVAILABLE
    camera_mode: str | None = None              # GEM-X camera mode; None for synthetic

    def __post_init__(self) -> None:
        f = self.joints_global_m.shape[0]
        if self.timeline is not None and len(self.timeline) != f:
            raise EngineError(f"reconstruction has {f} frames but its timeline has {len(self.timeline)}")
        if self.joints_global_m.shape != (f, len(self.joint_names), 3):
            raise EngineError(f"joints shape {self.joints_global_m.shape} does not match {len(self.joint_names)} names")
        for name, arr, shape in (("root_translation_m", self.root_translation_m, (f, 3)),
                                 ("root_quat_wxyz", self.root_quat_wxyz, (f, 4)),
                                 ("occlusion", self.occlusion, (f, len(self.joint_names)))):
            if arr.shape != shape:
                raise EngineError(f"{name} shape {arr.shape} != {shape}")
        if self.backend == "synthetic" and self.pose_provenance != Provenance.SIMULATED:
            raise EngineError("synthetic kinematics must be marked simulated")

    @property
    def root_index(self) -> int:
        return self.joint_names.index(ROOT_JOINT) if ROOT_JOINT in self.joint_names else 0


# -- rotation helpers -------------------------------------------------------------

def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def matrix_to_quat_wxyz(m: np.ndarray) -> np.ndarray:
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def axis_angle_to_matrix(v: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * kx @ kx


# -- synthetic backend ------------------------------------------------------------

def _rest_pose() -> np.ndarray:
    """Athletic ski stance in the body frame (X left, Y up, Z forward), pelvis at origin."""
    p: dict[str, tuple[float, float, float]] = {
        "Hips": (0, 0, 0), "Spine1": (0, 0.10, 0.01), "Spine2": (0, 0.20, 0.03), "Chest": (0, 0.32, 0.05),
        "Neck1": (0, 0.47, 0.07), "Neck2": (0, 0.52, 0.08), "Head": (0, 0.60, 0.09), "HeadEnd": (0, 0.78, 0.09),
        "Jaw": (0, 0.57, 0.15),
    }
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        p[f"{side}Eye"] = (0.03 * sx, 0.66, 0.16)
        p[f"{side}Shoulder"] = (0.04 * sx, 0.45, 0.06)
        p[f"{side}Arm"] = (0.18 * sx, 0.44, 0.05)
        p[f"{side}ForeArm"] = (0.25 * sx, 0.18, 0.14)
        hand = (0.28 * sx, 0.00, 0.32)
        p[f"{side}Hand"] = hand
        for f_i, (finger, n) in enumerate(_FINGERS):
            for k in range(1, n + 2):
                name = f"{side}Hand{finger}{k}" if k <= n else f"{side}Hand{finger}End"
                p[name] = (hand[0] + 0.012 * (f_i - 2) * sx, hand[1] - 0.01, hand[2] + 0.03 + 0.022 * k)
        p[f"{side}Leg"] = (0.10 * sx, -0.06, 0.0)
        p[f"{side}Shin"] = (0.11 * sx, -0.45, 0.16)
        p[f"{side}Foot"] = (0.11 * sx, -0.84, 0.0)
        p[f"{side}ToeBase"] = (0.11 * sx, -0.89, 0.13)
        p[f"{side}ToeEnd"] = (0.11 * sx, -0.89, 0.21)
    return np.array([p[n] for n in SOMA77_JOINT_NAMES], dtype=float)


_LOWER = {"Hips", "Spine1"} | {n for n in SOMA77_JOINT_NAMES if n.endswith(("Leg", "Shin", "Foot", "ToeBase", "ToeEnd"))}


@dataclass(frozen=True)
class SyntheticParams:
    speed_mps: float = 8.0
    turn_duration_s: float = 1.6
    lateral_amplitude_m: float = 4.0
    hip_follow: float = 0.7        # hips turn this fraction of the heading change
    shoulder_follow: float = 0.3   # shoulders stay more square to the fall line
    pelvis_height_m: float = 0.92
    noise_m: float = 0.002
    seed: int = 7


def synthetic_reconstruction(timeline: FrameTimeline, params: SyntheticParams = SyntheticParams()) -> Reconstruction:
    """Deterministic carving turns on a flat floor, like a monocular model's output.

    The floor is level on purpose: slope-pitch correction is applied later from
    LiDAR, exactly as for GEM-X output.
    """
    t = np.asarray(timeline.pts_s, dtype=float)
    omega = math.pi / params.turn_duration_s
    a = params.lateral_amplitude_m
    x = a * np.sin(omega * t)
    dx = a * omega * np.cos(omega * t)
    ddx = -a * omega ** 2 * np.sin(omega * t)
    z = params.speed_mps * t
    heading = np.arctan2(dx, params.speed_mps)   # yaw from +Z toward +X (left)
    roll = np.arctan2(ddx, 9.81)                 # lean toward the turn centre

    rest = _rest_pose()
    lower = np.array([n in _LOWER for n in SOMA77_JOINT_NAMES])
    rng = np.random.default_rng(params.seed)
    joints = np.empty((len(t), 77, 3))
    quats = np.empty((len(t), 4))
    for i in range(len(t)):
        base = _rot_y(heading[i]) @ _rot_z(-roll[i])
        r_low = base @ _rot_y((params.hip_follow - 1.0) * heading[i])
        r_up = base @ _rot_y((params.shoulder_follow - 1.0) * heading[i])
        pts = np.where(lower[:, None], rest @ r_low.T, rest @ r_up.T)
        joints[i] = pts + np.array([x[i], params.pelvis_height_m, z[i]])
        quats[i] = matrix_to_quat_wxyz(r_low)
    joints += rng.normal(0.0, params.noise_m, joints.shape)
    occl = np.ones((len(t), 77))
    shin_feet = np.array([n.endswith(("Shin", "Foot", "ToeBase", "ToeEnd")) for n in SOMA77_JOINT_NAMES])
    spray = 0.5 + 0.5 * np.cos(2 * omega * t)  # deterministic powder plume at each apex
    occl[:, shin_feet] = np.clip(1.0 - 0.6 * spray, 0.0, 1.0)[:, None]
    return Reconstruction(
        joint_names=SOMA77_JOINT_NAMES,
        joints_global_m=joints,
        root_translation_m=joints[:, SOMA77_JOINT_NAMES.index(ROOT_JOINT)].copy(),
        root_quat_wxyz=continuous_quats(quats),
        occlusion=occl,
        backend="synthetic",
        pose_provenance=Provenance.SIMULATED,
        occlusion_provenance=Provenance.SIMULATED,
        devices=DevicePlan("cpu", "cpu", "cpu"),
        notes=["synthetic kinematics; not a reconstruction of any real skier"],
    )


# -- GEM-X backend ----------------------------------------------------------------

def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class SuppliedBoxesDetector:
    """Stands in for GEM-X's YOLOX detector and replays caller-supplied boxes.

    GEM-X calls `detect(frame)` once per normalized 30 Hz frame, in order. Box
    `k` was resampled to normalized frame `k` before construction. Scores are
    replayed as 1.0: the boxes already name the skier, and GEM-X's ByteTracker
    only starts a track from boxes scoring 0.5 or more, which would drop
    low-confidence Apple Vision boxes.
    """

    def __init__(self, boxes_xyxy: np.ndarray):
        self.boxes = np.asarray(boxes_xyxy, dtype=np.float32)
        self.calls = 0

    def detect(self, _frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = self.calls
        self.calls += 1
        if k >= len(self.boxes) or not np.all(np.isfinite(self.boxes[k])):
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        return self.boxes[k:k + 1].copy(), np.ones(1, np.float32)


def boxes_on_gemx_clock(track: BoxTrack, timeline: FrameTimeline, start_s: float, frame_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample per-source-frame boxes to GEM-X's normalized 30 Hz frame times.

    GEM-X frame k sits at `start_s + k / 30` seconds on the timeline's clock
    (callers convert container seek times with `timeline.origin_s`). Boxes are
    interpolated between the bracketing source frames by PTS; times with no box
    on either side get NaN, which GEM-X's tracker treats as a gap.
    """
    best = track.best_per_frame(len(timeline))
    out_b = np.full((frame_count, 4), np.nan)
    out_s = np.zeros(frame_count)
    for k in range(frame_count):
        t = start_s + k / GEMX_RATE_HZ
        br = timeline.bracket(t)
        if br is None:
            continue
        i0, i1, w = br
        a, b = best[i0], best[i1]
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            v = a * (1 - w) + b * w
        elif np.all(np.isfinite(a)) and w < 0.5:
            v = a
        elif np.all(np.isfinite(b)) and w >= 0.5:
            v = b
        else:
            continue
        out_b[k], out_s[k] = v[:4], v[4]
    return out_b, out_s


def prepare_gemx_config(config: dict) -> dict:
    """Replace the detector section of a loaded GEM-X body-video config.

    The stock config names a Human-Art detector checkpoint. It is overwritten
    before anything can construct it.
    """
    cfg = dict(config)
    cfg["detector"] = {"checkpoint": "supplied-boxes"}
    assert_detector_allowed(cfg["detector"]["checkpoint"])
    return cfg


def build_conditions_with_boxes(body_video: Any, frames: Any, cfg: dict, replay: SuppliedBoxesDetector, device: str):
    """Call GEM-X's `build_body_conditions` with its YOLOX class swapped for `replay`.

    `build_body_conditions` constructs `YOLOXONNX` from module scope, so the
    swap guarantees the stock detector is never instantiated. The original
    class is restored even when GEM-X raises.
    """
    original = body_video.YOLOXONNX

    def factory(checkpoint: Any = None, *_a: Any, **_k: Any) -> SuppliedBoxesDetector:
        assert_detector_allowed(checkpoint)
        return replay

    body_video.YOLOXONNX = factory
    try:
        return body_video.build_body_conditions(frames, cfg, device=device)
    finally:
        body_video.YOLOXONNX = original


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def continuous_quats(q: np.ndarray) -> np.ndarray:
    """Flip signs so consecutive quaternions share a hemisphere (q and -q are one rotation).

    Interpolating across a sign flip passes near zero and yields a meaningless
    rotation after renormalising.
    """
    out = np.array(q, dtype=float, copy=True)
    for i in range(1, len(out)):
        if np.dot(out[i], out[i - 1]) < 0:
            out[i] = -out[i]
    return out


def gemx_to_reconstruction(joints_gem: np.ndarray, global_orient: np.ndarray, names: Sequence[str],
                           timeline: FrameTimeline, start_s: float, *, config: SomaConfig = SomaConfig(),
                           devices: DevicePlan | None = None, camera_mode: str | None = None) -> Reconstruction:
    """Map GEM-X's 30 Hz output onto the clip's own frames.

    Only frames whose PTS fall inside the analysed GEM-X span are kept, and the
    returned reconstruction carries that trimmed timeline. Frames GEM-X never
    saw get no pose at all rather than a repeated edge pose.
    """
    joints_gem = np.asarray(joints_gem, dtype=float)
    n = joints_gem.shape[0]
    if n < 2:
        raise EngineError("GEM-X returned fewer than two frames")
    gem_t = start_s + np.arange(n) / GEMX_RATE_HZ
    pts = np.asarray(timeline.pts_s)
    keep = (pts >= gem_t[0] - 1e-9) & (pts <= gem_t[-1] + 1e-9)
    if keep.sum() < 2:
        raise EngineError("no clip frames fall inside the analysed GEM-X span")
    sub_pts = pts[keep]
    sub_tl = FrameTimeline.from_pts(sub_pts.tolist(), clip_id=timeline.clip_id, source=timeline.source,
                                    origin_s=timeline.origin_s)

    def resample(values: np.ndarray) -> np.ndarray:
        flat = values.reshape(n, -1)
        out = np.empty((len(sub_pts), flat.shape[1]))
        for c in range(flat.shape[1]):
            out[:, c] = np.interp(sub_pts, gem_t, flat[:, c])
        return out.reshape((len(sub_pts),) + values.shape[1:])

    joints = resample(joints_gem)
    quats_g = continuous_quats(np.stack([matrix_to_quat_wxyz(axis_angle_to_matrix(v)) for v in np.asarray(global_orient, float)]))
    quats = resample(quats_g)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    names = list(names)
    root_i = names.index(ROOT_JOINT) if ROOT_JOINT in names else 0
    notes = ["GEM-X raw global SOMA params; contact/IK not applied; identity_coeffs zeroed",
             "occlusion weights are placeholders (1.0); per-joint visibility is unavailable"]
    if keep.sum() < len(pts):
        first = int(np.argmax(keep))
        notes.append(f"timeline trimmed to the {int(keep.sum())} of {len(pts)} frames GEM-X analysed; "
                     f"bundle frame 0 is source frame {first}")
    return Reconstruction(
        joint_names=tuple(names), joints_global_m=joints, root_translation_m=joints[:, root_i].copy(),
        root_quat_wxyz=quats, occlusion=np.ones(joints.shape[:2]), backend="gemx",
        pose_provenance=Provenance.ESTIMATED, soma_config=config, devices=devices, notes=notes,
        timeline=sub_tl, occlusion_provenance=Provenance.UNAVAILABLE, camera_mode=camera_mode,
    )


def run_gemx(video: Path, timeline: FrameTimeline, boxes: BoxTrack, *, gemx_config: Path, soma_assets: Path,
             device: str = "auto", config: SomaConfig = SomaConfig(), start_s: float = 0.0,
             duration_s: float | None = None) -> Reconstruction:
    """Run GEM-X body Motion with supplied boxes and evaluate SOMA joints.

    `start_s` is on the timeline's clock (seconds from the first video frame).
    """
    for mod in ("torch", "gem", "soma"):
        if not module_available(mod):
            raise EngineUnavailable(f"python module {mod!r} not installed; see `turnpro-companion doctor`")
    assert_detector_allowed(gemx_config)
    import tempfile

    import torch  # type: ignore
    import gem.inference.body_video as body_video  # type: ignore
    from gem.inference.motion import load_predictor, run_motion  # type: ignore
    from gem.inference.video import VideoFrames, normalize_video  # type: ignore
    from gem.motion.geometry import MotionGeometry  # type: ignore

    plan = plan_devices(device)
    cfg = prepare_gemx_config(body_video.load_body_video_config(gemx_config))
    camera_mode = (cfg.get("camera") or {}).get("mode", "background")
    if cfg["motion"].get("stats") and not Path(cfg["motion"]["stats"]).is_file():
        raise EngineUnavailable(f"GEM-X motion stats file {Path(cfg['motion']['stats']).name} not found")
    with tempfile.TemporaryDirectory(prefix="turnpro-gemx-") as tmp:
        normalized = Path(tmp) / "input.mp4"
        # ffmpeg seeks on the container clock; the timeline starts at the first frame.
        normalize_video(video, normalized, start=start_s + timeline.origin_s, duration=duration_s)
        with VideoFrames(normalized) as frames:
            n = len(frames)
            b, _ = boxes_on_gemx_clock(boxes, timeline, start_s, n)
            covered = int(np.isfinite(b[:, 0]).sum())
            if covered < 0.5 * n:
                raise EngineError(f"supplied boxes cover {covered}/{n} GEM-X frames; need at least half")
            sequence, _tracks, _camera = build_conditions_with_boxes(body_video, frames, cfg, SuppliedBoxesDetector(b), plan.features)
    if plan.motion == "mps":
        sequence = float64_to_float32(sequence)
    predictor = load_predictor(cfg["motion"]["checkpoint"], cfg["motion"], stats_path=cfg["motion"].get("stats"), device=plan.motion)
    result = run_motion(predictor, sequence, device=plan.motion)
    params = lock_identity(select_raw_global(result))
    geometry = MotionGeometry(os.fspath(soma_assets), device=plan.soma)
    with torch.inference_mode():
        joints = _to_numpy(geometry(params)["joints"][0])   # (T, 77, 3), Y up, metres
    names = _runtime_joint_names(geometry, joints.shape[1])
    return gemx_to_reconstruction(joints, _to_numpy(params["global_orient"][0]), names, timeline, start_s,
                                  config=config, devices=plan, camera_mode=camera_mode)


def _runtime_joint_names(geometry: Any, count: int) -> list[str]:
    try:
        names = [str(n) for n in geometry.body_model.runtime.public_joint_names]
    except AttributeError:
        names = []
    if len(names) == count + 1 and names[0] == "Root":
        names = names[1:]
    if len(names) != count:
        if count != 77:
            raise EngineError(f"SOMA returned {count} joints and no names")
        names = list(SOMA77_JOINT_NAMES)
    return names


def reconstruct(backend: str, timeline: FrameTimeline, **kwargs: Any) -> Reconstruction:
    if backend == "synthetic":
        return synthetic_reconstruction(timeline, kwargs.get("synthetic_params", SyntheticParams()))
    if backend == "gemx":
        return run_gemx(timeline=timeline, **kwargs)
    raise EngineError(f"unknown backend {backend!r}; use 'gemx' or 'synthetic'")


def weights_report(weights_dir: Path | None) -> dict:
    """Which expected upstream weight files are present, and any forbidden ones."""
    expected = {
        "nvidia/GEM-X": ["body_s240000.ckpt", "motion_native77_e774_s292175.ckpt", "motion_stats_raw.npz", "vitpose.pth"],
        "nvidia/SOMA-X": ["SOMA_neutral.npz", "SOMA_template_rig.usda", "correctives_model.pt"],
    }
    report: dict[str, Any] = {"weights_dir_set": weights_dir is not None, "found": {}, "missing": {}, "forbidden": []}
    if weights_dir is None or not Path(weights_dir).is_dir():
        report["missing"] = expected
        return report
    present = {p.name: p for p in Path(weights_dir).rglob("*") if p.is_file()}
    for repo, files in expected.items():
        report["found"][repo] = [f for f in files if f in present]
        report["missing"][repo] = [f for f in files if f not in present]
    for name in present:
        low = name.lower()
        try:
            assert_detector_allowed(name)
        except Exception:
            report["forbidden"].append(name)
            continue
        if low.startswith(("smpl", "mano")) or "smplx" in low or "smpl_" in low:
            report["forbidden"].append(name)
    return report


def available_backends() -> dict[str, bool]:
    return {"synthetic": True, "gemx": all(module_available(m) for m in ("torch", "gem", "soma"))}


__all__: Sequence[str] = [
    "SOMA77_JOINT_NAMES", "SomaConfig", "Reconstruction", "reconstruct", "synthetic_reconstruction",
    "run_gemx", "select_raw_global", "lock_identity", "plan_devices", "float64_to_float32",
    "boxes_on_gemx_clock", "SuppliedBoxesDetector", "weights_report", "available_backends",
    "gemx_to_reconstruction", "build_conditions_with_boxes", "prepare_gemx_config", "continuous_quats",
]


def synthetic_imu(timeline: FrameTimeline, params: SyntheticParams = SyntheticParams(), rate_hz: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Simulated 100 Hz resultant load (g) matching the synthetic skier's turns."""
    t = np.arange(timeline.start_s, timeline.end_s + 1e-9, 1.0 / rate_hz)
    omega = math.pi / params.turn_duration_s
    a_lat = params.lateral_amplitude_m * omega ** 2 * np.sin(omega * t)
    g = np.sqrt(1.0 + (a_lat / 9.81) ** 2) + 0.03 * np.sin(2 * math.pi * 7.0 * t)
    return t, g
