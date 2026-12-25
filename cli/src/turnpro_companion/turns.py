"""Turn segmentation from the pelvis path, indexed through frame_timeline/1.0.

A turn runs from one transition to the next. Transitions are where the path
curvature changes sign (the yaw rate crosses zero); the apex is the point of
peak yaw rate inside the turn, which is where the skier crosses the fall line
on a regular carved turn. Partial turns at the clip edges are dropped.

Yaw rate is a derivative of an estimated (or simulated) pose, so turn
provenance can never be better than the pose's.
"""

from __future__ import annotations

import numpy as np

from .physics import horizontal_headings
from .provenance import Provenance, combine
from .timeline import FrameTimeline

SCHEMA_VERSION = "turns/1.0"


def _smooth_time(t: np.ndarray, v: np.ndarray, sigma_s: float) -> np.ndarray:
    """Gaussian smoothing in seconds (not frames), so variable frame spacing is honoured."""
    lo = np.searchsorted(t, t - 3 * sigma_s, side="left")
    hi = np.searchsorted(t, t + 3 * sigma_s, side="right")
    out = np.empty_like(v)
    for i in range(len(t)):
        w = np.exp(-0.5 * ((t[lo[i]:hi[i]] - t[i]) / sigma_s) ** 2)
        out[i] = np.sum(w * v[lo[i]:hi[i]]) / np.sum(w)
    return out


def yaw_rate(timeline: FrameTimeline, root_xyz: np.ndarray, sigma_s: float = 0.12) -> np.ndarray:
    """Heading change rate in rad/s about +Y; positive turns toward the skier's left."""
    t = np.asarray(timeline.pts_s, dtype=float)
    h = horizontal_headings(root_xyz, timeline)
    yaw = np.unwrap(np.arctan2(h[:, 0], h[:, 2]))
    if len(t) < 3:
        return np.zeros(len(t))
    return _smooth_time(t, np.gradient(yaw, t), sigma_s)


def detect_turns(timeline: FrameTimeline, root_xyz: np.ndarray, pose_provenance: "Provenance | str",
                 min_turn_s: float = 0.4) -> dict:
    t = np.asarray(timeline.pts_s, dtype=float)
    rate = yaw_rate(timeline, root_xyz)
    sign = np.sign(rate)
    crossings = []
    for i in range(1, len(rate)):
        if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
            r0, r1 = rate[i - 1], rate[i]
            ts = t[i - 1] + (t[i] - t[i - 1]) * (r0 / (r0 - r1))
            crossings.append(float(ts))
    turns = []
    for a, b in zip(crossings, crossings[1:]):
        if b - a < min_turn_s:
            continue
        i0 = timeline.frame_at(a)
        i1 = timeline.frame_at(b)
        if i0 is None or i1 is None or i1 <= i0:
            continue
        seg = slice(i0 + 1, i1 + 1)
        k = int(np.argmax(np.abs(rate[seg]))) + i0 + 1
        direction = "left" if rate[k] > 0 else "right"
        turns.append({
            "id": f"T{len(turns) + 1}",
            "direction": direction,
            "start_s": a, "apex_s": float(t[k]), "end_s": b,
            "start_frame": i0, "apex_frame": k, "end_frame": i1,
            "peak_yaw_rate_dps": round(float(np.degrees(rate[k])), 3),
        })
    prov = combine(pose_provenance, Provenance.ESTIMATED) if turns else Provenance.UNAVAILABLE
    return {
        "schema_version": SCHEMA_VERSION,
        "clock": "frame_timeline/1.0",
        "method": "pelvis yaw-rate zero crossings",
        "provenance": prov.value,
        "turns": turns,
    }
