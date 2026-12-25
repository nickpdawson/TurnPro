"""`frame_timeline/1.0`: the one clock every track in a bundle indexes through.

A timeline is the clip's presentation-timestamp table, one entry per decoded
frame, in seconds. Frame lookup is a binary search over that table. Nothing in
this package converts time to a frame number with nominal frame-rate math,
because variable-rate and 29.97-style clips make that arithmetic wrong.

JSON form::

    {
      "schema_version": "frame_timeline/1.0",
      "clip_id": "...",
      "timebase": "seconds",
      "source": "container_pts" | "synthetic",
      "frame_count": N,
      "pts_s": [t0, t1, ...]
    }
"""

from __future__ import annotations

import bisect
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

SCHEMA_VERSION = "frame_timeline/1.0"
SOURCES = ("container_pts", "synthetic")


class TimelineError(ValueError):
    pass


@dataclass(frozen=True)
class FrameTimeline:
    pts_s: tuple[float, ...]
    clip_id: str = ""
    source: str = "container_pts"
    # Container time of pts 0, relative to the file's start_time. ffmpeg seeks
    # (`-ss`) count on the container clock, so seek = pts + origin_s.
    origin_s: float = 0.0

    def __post_init__(self) -> None:
        pts = self.pts_s
        if len(pts) == 0:
            raise TimelineError("frame_timeline needs at least one frame")
        for i, t in enumerate(pts):
            if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
                raise TimelineError(f"pts_s[{i}] is not a finite number: {t!r}")
            if i and not t > pts[i - 1]:
                raise TimelineError(
                    f"pts_s must be strictly increasing: pts_s[{i - 1}]={pts[i - 1]!r}, pts_s[{i}]={t!r}"
                )
        if self.source not in SOURCES:
            raise TimelineError(f"unknown timeline source {self.source!r}; allowed: {SOURCES}")
        if not isinstance(self.origin_s, (int, float)) or not math.isfinite(self.origin_s):
            raise TimelineError(f"origin_s must be finite, got {self.origin_s!r}")

    @classmethod
    def from_pts(cls, pts: Sequence[float], clip_id: str = "", source: str = "container_pts",
                 origin_s: float = 0.0) -> "FrameTimeline":
        return cls(tuple(float(t) for t in pts), clip_id=clip_id, source=source, origin_s=float(origin_s))

    # -- lookup ---------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.pts_s)

    @property
    def frame_count(self) -> int:
        return len(self.pts_s)

    @property
    def start_s(self) -> float:
        return self.pts_s[0]

    @property
    def end_s(self) -> float:
        return self.pts_s[-1]

    def pts(self, frame_index: int) -> float:
        if not 0 <= frame_index < len(self.pts_s):
            raise IndexError(f"frame {frame_index} outside 0..{len(self.pts_s) - 1}")
        return self.pts_s[frame_index]

    def frame_at(self, t: float) -> int | None:
        """Index of the frame on screen at time `t` (last frame with pts <= t).

        Returns None before the first frame. After the last frame the last
        index is returned; callers that need a bound should compare against
        `end_s` themselves.
        """
        if not math.isfinite(t):
            raise TimelineError(f"time must be finite, got {t!r}")
        i = bisect.bisect_right(self.pts_s, t) - 1
        return None if i < 0 else i

    def bracket(self, t: float) -> tuple[int, int, float] | None:
        """(i0, i1, w) with pts[i0] <= t <= pts[i1] and t = lerp(pts[i0], pts[i1], w).

        Returns None outside [start_s, end_s].
        """
        if not math.isfinite(t) or t < self.pts_s[0] or t > self.pts_s[-1]:
            return None
        i0 = bisect.bisect_right(self.pts_s, t) - 1
        if i0 >= len(self.pts_s) - 1:
            return (len(self.pts_s) - 1, len(self.pts_s) - 1, 0.0)
        t0, t1 = self.pts_s[i0], self.pts_s[i0 + 1]
        return (i0, i0 + 1, (t - t0) / (t1 - t0))

    def interpolate(self, t: float, values: "np.ndarray | Sequence") -> np.ndarray | None:
        """Linear interpolation of per-frame `values` (first axis = frame) at time `t`."""
        arr = np.asarray(values, dtype=float)
        if arr.shape[0] != len(self.pts_s):
            raise TimelineError(f"values have {arr.shape[0]} rows; timeline has {len(self.pts_s)} frames")
        b = self.bracket(t)
        if b is None:
            return None
        i0, i1, w = b
        return arr[i0] * (1.0 - w) + arr[i1] * w

    def frames_for_times(self, times: Sequence[float]) -> list[int | None]:
        return [self.frame_at(float(t)) for t in times]

    def nominal_fps(self) -> float:
        """Median frame rate, for display and the manifest's `fps_nominal` only."""
        if len(self.pts_s) < 2:
            return 0.0
        d = np.diff(np.asarray(self.pts_s))
        return float(1.0 / np.median(d))

    def duration_s(self) -> float:
        """Span covered by the frames, counting the last frame's display time.

        The last frame is assumed to last as long as the median frame interval.
        """
        if len(self.pts_s) < 2:
            return 0.0
        d = np.diff(np.asarray(self.pts_s))
        return float(self.pts_s[-1] - self.pts_s[0] + np.median(d))

    # -- serialization ---------------------------------------------------------

    def to_json(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "clip_id": self.clip_id,
            "timebase": "seconds",
            "source": self.source,
            "frame_count": len(self.pts_s),
            "origin_s": self.origin_s,
            "pts_s": list(self.pts_s),
        }

    @classmethod
    def from_json(cls, obj: dict) -> "FrameTimeline":
        if not isinstance(obj, dict):
            raise TimelineError("frame_timeline JSON must be an object")
        if obj.get("schema_version") != SCHEMA_VERSION:
            raise TimelineError(f"expected schema_version {SCHEMA_VERSION!r}, got {obj.get('schema_version')!r}")
        if obj.get("timebase", "seconds") != "seconds":
            raise TimelineError(f"unsupported timebase {obj.get('timebase')!r}")
        pts = obj.get("pts_s")
        if not isinstance(pts, list):
            raise TimelineError("pts_s must be a list")
        tl = cls(tuple(pts), clip_id=str(obj.get("clip_id", "")), source=obj.get("source", "container_pts"),
                 origin_s=obj.get("origin_s", 0.0))
        fc = obj.get("frame_count")
        if fc is not None and fc != len(pts):
            raise TimelineError(f"frame_count {fc} does not match {len(pts)} pts entries")
        return tl

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: Path) -> "FrameTimeline":
        return cls.from_json(json.loads(Path(path).read_text()))


def synthetic_timeline(frame_count: int, fps: float = 30.0, jitter: float = 0.1, seed: int = 0, clip_id: str = "") -> FrameTimeline:
    """Deterministic variable-rate timeline for tests and the synthetic backend.

    Intervals vary by up to +/-`jitter` of the nominal interval so code that
    quietly assumes constant frame spacing fails its tests.
    """
    if frame_count < 1:
        raise TimelineError("frame_count must be >= 1")
    if not 0 <= jitter < 0.9:
        raise TimelineError("jitter must be in [0, 0.9)")
    rng = np.random.default_rng(seed)
    base = 1.0 / fps
    steps = base * (1.0 + rng.uniform(-jitter, jitter, size=max(frame_count - 1, 0)))
    pts = np.concatenate([[0.0], np.cumsum(steps)])
    return FrameTimeline.from_pts(pts.tolist(), clip_id=clip_id, source="synthetic")


def _ffprobe_csv(exe: str, video: Path, entries: str, extra: list[str]) -> str:
    cmd = [exe, "-v", "error", *extra, "-show_entries", entries, "-of", "csv=p=0", str(video)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        raise TimelineError(f"ffprobe failed on {Path(video).name}: {proc.stderr.strip()[:300]}")
    return proc.stdout


def timeline_from_video(video: Path, clip_id: str = "", ffprobe: str | None = None) -> FrameTimeline:
    """Read per-frame presentation timestamps with ffprobe.

    Refuses to guess: if ffprobe is missing or any frame lacks a timestamp,
    this raises instead of falling back to frame-rate arithmetic. PTS are
    rebased so the first frame is 0; `origin_s` keeps the offset from the
    container start for ffmpeg seeks.
    """
    exe = ffprobe or shutil.which("ffprobe")
    if not exe:
        raise TimelineError("ffprobe not found on PATH; install FFmpeg to read frame timestamps")
    out = _ffprobe_csv(exe, video, "frame=best_effort_timestamp_time", ["-select_streams", "v:0"])
    pts: list[float] = []
    for n, line in enumerate(out.splitlines()):
        line = line.strip().rstrip(",")
        if not line:
            continue
        if line == "N/A":
            raise TimelineError(f"frame {n} of {Path(video).name} has no timestamp; refusing to re-index")
        pts.append(float(line))
    if not pts:
        raise TimelineError(f"no video frames decoded from {Path(video).name}")
    start = _ffprobe_csv(exe, video, "format=start_time", []).strip().rstrip(",")
    container_start = float(start) if start and start != "N/A" else 0.0
    t0 = pts[0]
    return FrameTimeline.from_pts([t - t0 for t in pts], clip_id=clip_id, source="container_pts",
                                  origin_s=t0 - container_start)


def resample_to_frames(timeline: FrameTimeline, t_s: Sequence[float], values: Sequence[float]) -> np.ndarray:
    """Sample a time series (e.g. 100 Hz IMU on the clip clock) at every frame PTS.

    Frames outside the series' time span get NaN rather than an extrapolated value.
    """
    t = np.asarray(t_s, dtype=float)
    v = np.asarray(values, dtype=float)
    if t.shape != v.shape or t.ndim != 1:
        raise TimelineError("t_s and values must be 1-D and the same length")
    if t.size and np.any(np.diff(t) <= 0):
        raise TimelineError("series timestamps must be strictly increasing")
    frames = np.asarray(timeline.pts_s)
    if t.size == 0:
        return np.full(frames.shape, np.nan)
    out = np.interp(frames, t, v)
    out[(frames < t[0]) | (frames > t[-1])] = np.nan
    return out
