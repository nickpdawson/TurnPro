"""Pluggable person boxes (`boxes/1.0`).

GEM-X needs one person box per frame. This package never runs or downloads a
person detector of its own. Boxes come from one of:

1. Apple Vision JSON (`VNDetectHumanRectanglesRequest` results) or a TurnPro
   iOS CaptureBundle-style sidecar with a `person_boxes` block.
2. A macOS Vision bridge: any executable that takes a video path and prints
   Apple Vision JSON on stdout (`--vision-bridge` or `TURNPRO_VISION_BRIDGE`).
3. A user-supplied Apache-2.0 COCO person detector behind `PersonDetector`.

Detectors trained on the Human-Art dataset carry a non-commercial license and
are refused unconditionally. There is no override.

`boxes/1.0` JSON::

    {
      "schema_version": "boxes/1.0",
      "source": "apple_vision" | "capture_bundle" | "vision_bridge" | "coco_detector" | "manual",
      "detector": "free-text name, optional",
      "image_width": W, "image_height": H,
      "coords": "pixels_xyxy_top_left",
      "frames": [{"frame_index": i, "pts_s": t, "boxes": [{"xyxy": [x1, y1, x2, y2], "score": s}]}]
    }
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

from .timeline import FrameTimeline

SCHEMA_VERSION = "boxes/1.0"
COORDS = "pixels_xyxy_top_left"
SOURCES = ("apple_vision", "capture_bundle", "vision_bridge", "coco_detector", "manual")

# Matches humanart, human_art, human-art, human.art in any case.
_NONCOMMERCIAL_DETECTOR = re.compile(r"human[\W_]?art", re.IGNORECASE)


class BoxesError(ValueError):
    pass


class LicenseError(BoxesError):
    """A detector or weight file with a non-commercial license was requested."""


def assert_detector_allowed(name_or_path: "str | os.PathLike[str] | None") -> None:
    """Refuse any detector whose name or path points at a Human-Art model."""
    if name_or_path is None:
        return
    text = os.fspath(name_or_path)
    if _NONCOMMERCIAL_DETECTOR.search(text):
        raise LicenseError(
            f"refusing detector {Path(text).name!r}: Human-Art models are licensed for "
            "non-commercial research only. Supply person boxes with --boxes (Apple Vision, "
            "a TurnPro CaptureBundle, or an Apache-2.0 COCO detector) instead."
        )


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    def __post_init__(self) -> None:
        vals = (self.x1, self.y1, self.x2, self.y2, self.score)
        if not all(math.isfinite(v) for v in vals):
            raise BoxesError(f"box has non-finite values: {vals}")
        if not (self.x2 > self.x1 and self.y2 > self.y1):
            raise BoxesError(f"box must have x2 > x1 and y2 > y1: {vals[:4]}")
        if not 0.0 <= self.score <= 1.0:
            raise BoxesError(f"box score must be in [0, 1]: {self.score}")

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def to_json(self) -> dict:
        return {"xyxy": [self.x1, self.y1, self.x2, self.y2], "score": self.score}


@dataclass
class FrameBoxes:
    frame_index: int
    pts_s: float | None
    boxes: list[Box] = field(default_factory=list)

    def best(self) -> Box | None:
        """Highest-scoring box, ties broken by area (the nearest skier)."""
        if not self.boxes:
            return None
        return max(self.boxes, key=lambda b: (b.score, b.area))


@dataclass
class BoxTrack:
    source: str
    image_width: int
    image_height: int
    frames: list[FrameBoxes]
    detector: str | None = None

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise BoxesError(f"unknown boxes source {self.source!r}; allowed: {SOURCES}")
        assert_detector_allowed(self.detector)
        if self.image_width <= 0 or self.image_height <= 0:
            raise BoxesError("image_width and image_height must be positive")
        seen = set()
        for fb in self.frames:
            if fb.frame_index < 0:
                raise BoxesError(f"negative frame_index {fb.frame_index}")
            if fb.frame_index in seen:
                raise BoxesError(f"duplicate frame_index {fb.frame_index}")
            seen.add(fb.frame_index)
            for b in fb.boxes:
                if b.x1 < -1 or b.y1 < -1 or b.x2 > self.image_width + 1 or b.y2 > self.image_height + 1:
                    raise BoxesError(f"frame {fb.frame_index}: box {b.to_json()['xyxy']} outside the image")
        self.frames.sort(key=lambda f: f.frame_index)

    def coverage(self, frame_count: int) -> float:
        hit = sum(1 for f in self.frames if f.boxes and f.frame_index < frame_count)
        return hit / frame_count if frame_count else 0.0

    def best_per_frame(self, frame_count: int) -> np.ndarray:
        """(frame_count, 5) array of x1, y1, x2, y2, score; NaN rows where no box."""
        out = np.full((frame_count, 5), np.nan)
        for f in self.frames:
            b = f.best()
            if b is not None and f.frame_index < frame_count:
                out[f.frame_index] = (b.x1, b.y1, b.x2, b.y2, b.score)
        return out

    def to_json(self) -> dict:
        obj: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coords": COORDS,
            "frames": [
                {"frame_index": f.frame_index, "pts_s": f.pts_s, "boxes": [b.to_json() for b in f.boxes]}
                for f in self.frames
            ],
        }
        if self.detector:
            obj["detector"] = self.detector
        return obj

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))


def parse_boxes_json(obj: dict) -> BoxTrack:
    if obj.get("schema_version") != SCHEMA_VERSION:
        raise BoxesError(f"expected schema_version {SCHEMA_VERSION!r}, got {obj.get('schema_version')!r}")
    if obj.get("coords", COORDS) != COORDS:
        raise BoxesError(f"unsupported coords {obj.get('coords')!r}; expected {COORDS!r}")
    assert_detector_allowed(obj.get("detector"))
    frames = []
    for f in obj.get("frames", []):
        boxes = []
        for b in f.get("boxes", []):
            xyxy = b.get("xyxy")
            if not isinstance(xyxy, list) or len(xyxy) != 4:
                raise BoxesError(f"frame {f.get('frame_index')}: xyxy must be 4 numbers")
            boxes.append(Box(*map(float, xyxy), score=float(b.get("score", 1.0))))
        frames.append(FrameBoxes(int(f["frame_index"]), f.get("pts_s"), boxes))
    return BoxTrack(
        source=obj.get("source", "manual"),
        image_width=int(obj["image_width"]),
        image_height=int(obj["image_height"]),
        frames=frames,
        detector=obj.get("detector"),
    )


def _vision_rect_to_box(rect: Sequence[float], w: int, h: int, origin: str, score: float) -> Box:
    """Normalized [x, y, width, height] -> pixel xyxy with a top-left origin.

    Apple Vision's `boundingBox` is normalized with the origin at the bottom left.
    """
    x, y, bw, bh = (float(v) for v in rect)
    if origin == "bottom_left":
        top = 1.0 - y - bh
    elif origin == "top_left":
        top = y
    else:
        raise BoxesError(f"unknown box origin {origin!r}")
    return Box(x * w, top * h, (x + bw) * w, (top + bh) * h, score=score)


def _frame_index_for(sample: dict, timeline: FrameTimeline | None) -> tuple[int, float | None]:
    if "frame_index" in sample:
        idx = int(sample["frame_index"])
        if idx < 0:
            raise BoxesError(f"negative frame_index {idx}")
        pts = timeline.pts(idx) if timeline is not None and idx < len(timeline) else sample.get("pts_s")
        return idx, pts
    if "pts_s" in sample:
        if timeline is None:
            raise BoxesError("sample has pts_s but no frame_index; pass the clip timeline to map it")
        idx = timeline.frame_at(float(sample["pts_s"]))
        if idx is None:
            raise BoxesError(f"pts_s {sample['pts_s']} is before the first frame")
        return idx, float(sample["pts_s"])
    raise BoxesError("each sample needs frame_index or pts_s")


def import_apple_vision(obj: dict, timeline: FrameTimeline | None = None) -> BoxTrack:
    """Import Apple Vision human-rectangle results.

    Expected shape::

        {"image_width": W, "image_height": H, "origin": "bottom_left",
         "observations": [{"frame_index": i | "pts_s": t,
                           "boundingBox": [x, y, w, h], "confidence": c}, ...]}
    """
    w, h = int(obj["image_width"]), int(obj["image_height"])
    origin = obj.get("origin", "bottom_left")
    by_frame: dict[int, FrameBoxes] = {}
    for obs in obj.get("observations", []):
        idx, pts = _frame_index_for(obs, timeline)
        box = _vision_rect_to_box(obs["boundingBox"], w, h, origin, float(obs.get("confidence", 1.0)))
        by_frame.setdefault(idx, FrameBoxes(idx, pts)).boxes.append(box)
    return BoxTrack("apple_vision", w, h, list(by_frame.values()), detector=obj.get("detector", "VNDetectHumanRectanglesRequest"))


def import_capture_bundle(obj: dict, timeline: FrameTimeline | None = None) -> BoxTrack:
    """Import a `person_boxes` block from a CaptureBundle-style sidecar.

    The iOS sidecar does not write this block yet; this reader defines the
    shape an exporter should use::

        {"person_boxes": {"image_width": W, "image_height": H, "origin": "top_left",
                          "samples": [{"frame_index": i | "pts_s": t,
                                       "box": [x, y, w, h], "confidence": c}]}}
    """
    pb = obj.get("person_boxes")
    if not isinstance(pb, dict):
        raise BoxesError("CaptureBundle sidecar has no person_boxes block")
    w, h = int(pb["image_width"]), int(pb["image_height"])
    origin = pb.get("origin", "top_left")
    by_frame: dict[int, FrameBoxes] = {}
    for s in pb.get("samples", []):
        idx, pts = _frame_index_for(s, timeline)
        box = _vision_rect_to_box(s["box"], w, h, origin, float(s.get("confidence", 1.0)))
        by_frame.setdefault(idx, FrameBoxes(idx, pts)).boxes.append(box)
    return BoxTrack("capture_bundle", w, h, list(by_frame.values()), detector=pb.get("detector"))


def precheck_boxes_file(path: Path) -> None:
    """License check on a boxes file before any video work starts.

    Looks at the file name and every `detector` field the supported formats carry.
    """
    assert_detector_allowed(path)
    try:
        obj = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise BoxesError(f"{Path(path).name} is not valid JSON: {exc}") from None
    if not isinstance(obj, dict):
        raise BoxesError(f"{Path(path).name}: expected a JSON object")
    assert_detector_allowed(obj.get("detector"))
    pb = obj.get("person_boxes")
    if isinstance(pb, dict):
        assert_detector_allowed(pb.get("detector"))


def load_boxes(path: Path, timeline: FrameTimeline | None = None) -> BoxTrack:
    """Load boxes/1.0, Apple Vision JSON, or a CaptureBundle sidecar by sniffing keys."""
    assert_detector_allowed(path)
    obj = json.loads(Path(path).read_text())
    if not isinstance(obj, dict):
        raise BoxesError(f"{Path(path).name}: expected a JSON object")
    if obj.get("schema_version") == SCHEMA_VERSION:
        return parse_boxes_json(obj)
    if "observations" in obj:
        return import_apple_vision(obj, timeline)
    if "person_boxes" in obj:
        return import_capture_bundle(obj, timeline)
    raise BoxesError(f"{Path(path).name}: not boxes/1.0, Apple Vision JSON, or a CaptureBundle with person_boxes")


def run_vision_bridge(video: Path, command: str | None = None, timeline: FrameTimeline | None = None, timeout_s: float = 600.0) -> BoxTrack:
    """Run an external Apple Vision bridge and import its stdout.

    `command` (or `TURNPRO_VISION_BRIDGE`) is split shell-style; the video path
    is appended as the last argument. The bridge must print Apple Vision JSON.
    """
    cmd = command or os.environ.get("TURNPRO_VISION_BRIDGE")
    if not cmd:
        raise BoxesError("no Vision bridge configured; pass --vision-bridge or set TURNPRO_VISION_BRIDGE")
    argv = shlex.split(cmd) + [str(video)]
    assert_detector_allowed(" ".join(argv))
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise BoxesError(f"Vision bridge exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    try:
        obj = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise BoxesError(f"Vision bridge did not print JSON: {exc}") from None
    track = import_apple_vision(obj, timeline)
    track.source = "vision_bridge"
    return track


class PersonDetector(Protocol):
    """Interface for a user-supplied COCO person detector.

    `detect` takes an RGB uint8 frame (H, W, 3) and returns person boxes in
    pixel xyxy with a top-left origin.
    """

    name: str

    def detect(self, frame_rgb: np.ndarray) -> list[Box]: ...


class OnnxCocoDetector:
    """Wraps an ONNX COCO detector with a simple, documented I/O contract.

    Input: one float32 NCHW tensor, RGB scaled to [0, 1], resized to the
    model's declared input size. Output: (K, 6) rows of x1, y1, x2, y2, score,
    class_id in model-input pixels. Class 0 is `person` (COCO order).
    Models with other heads need their own `PersonDetector`.
    """

    def __init__(self, model_path: "str | os.PathLike[str]", score_threshold: float = 0.3):
        assert_detector_allowed(model_path)
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise BoxesError("onnxruntime is not installed; pip install onnxruntime") from exc
        self.name = Path(model_path).name
        self.session = ort.InferenceSession(os.fspath(model_path), providers=ort.get_available_providers())
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if len(shape) != 4 or not all(isinstance(s, int) for s in shape[2:]):
            raise BoxesError(f"{self.name}: expected a fixed NCHW input, got {shape}")
        self.in_h, self.in_w = int(shape[2]), int(shape[3])
        self.score_threshold = score_threshold

    def detect(self, frame_rgb: np.ndarray) -> list[Box]:
        h, w = frame_rgb.shape[:2]
        ys = (np.arange(self.in_h) * h / self.in_h).astype(int)
        xs = (np.arange(self.in_w) * w / self.in_w).astype(int)
        resized = frame_rgb[ys][:, xs].astype(np.float32) / 255.0
        tensor = resized.transpose(2, 0, 1)[None]
        (out,) = self.session.run(None, {self.input_name: tensor})[:1]
        boxes = []
        sx, sy = w / self.in_w, h / self.in_h
        for x1, y1, x2, y2, score, cls in np.asarray(out).reshape(-1, 6):
            if int(cls) != 0 or score < self.score_threshold:
                continue
            try:
                boxes.append(Box(x1 * sx, y1 * sy, x2 * sx, y2 * sy, float(min(score, 1.0))))
            except BoxesError:
                continue
        return boxes


def boxes_from_detector(detector: PersonDetector, frames: Iterable[np.ndarray], timeline: FrameTimeline, image_size: tuple[int, int]) -> BoxTrack:
    assert_detector_allowed(getattr(detector, "name", None))
    out = []
    for i, frame in enumerate(frames):
        out.append(FrameBoxes(i, timeline.pts(i) if i < len(timeline) else None, detector.detect(frame)))
    return BoxTrack("coco_detector", image_size[0], image_size[1], out, detector=getattr(detector, "name", None))
