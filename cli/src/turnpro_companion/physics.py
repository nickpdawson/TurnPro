"""Terrain slope, slope-pitch correction, turn mirroring and overhead metrics.

Body frame used throughout (and in `soma_track_77j/1.0`): metres, +Y up,
+Z the skier's direction of travel when heading is not given, and +X = Y x Z,
which points to the skier's left. Joint arrays are (frames, joints, 3).

Terrain frame: x east, y north, z elevation, all metres. Slope pitch is
positive when the ground falls away ahead along the direction of travel.
Camber is positive when the ground falls away to the skier's right.

Provenance: USGS 3DEP bare-earth elevation stands in for the winter snow
surface, so every slope number derived from it is `estimated`, never
`measured`.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .geotiff import GeoTiffError, Raster, latlon_to_utm, metres_per_degree, read_geotiff, utm_zone_from_epsg
from .provenance import Provenance, combine
from .timeline import FrameTimeline

UP = np.array([0.0, 1.0, 0.0])
FORWARD = np.array([0.0, 0.0, 1.0])

#: Public USGS 3DEP elevation image service. Override with TURNPRO_USGS_3DEP_URL.
USGS_3DEP_EXPORT_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"


# -- DEM ------------------------------------------------------------------------

class DemError(ValueError):
    pass


@dataclass
class Dem:
    raster: Raster

    @classmethod
    def load(cls, path: "str | Path") -> "Dem":
        try:
            return cls(read_geotiff(path))
        except (GeoTiffError, KeyError, OSError) as exc:
            raise DemError(f"cannot read DEM {Path(path).name}: {exc}") from exc

    def _xy(self, lat: float, lon: float) -> tuple[float, float]:
        r = self.raster
        if r.model_type == "geographic":
            return lon, lat
        zone = utm_zone_from_epsg(r.epsg)
        if zone is None:
            raise DemError(f"projected DEM with EPSG {r.epsg} is not supported; use a UTM or geographic tile")
        return latlon_to_utm(lat, lon, *zone)

    def _sample_xy(self, x: float, y: float) -> float:
        r = self.raster
        col = (x - r.x0) / r.dx
        row = (r.y0 - y) / r.dy
        rows, cols = r.z.shape
        if not (0 <= col <= cols - 1 and 0 <= row <= rows - 1):
            return math.nan
        c0, r0 = min(int(col), cols - 2) if cols > 1 else 0, min(int(row), rows - 2) if rows > 1 else 0
        fc, fr = col - c0, row - r0
        c1, r1 = min(c0 + 1, cols - 1), min(r0 + 1, rows - 1)
        z = r.z
        return float(z[r0, c0] * (1 - fc) * (1 - fr) + z[r0, c1] * fc * (1 - fr)
                     + z[r1, c0] * (1 - fc) * fr + z[r1, c1] * fc * fr)

    def elevation(self, lat: float, lon: float) -> float:
        return self._sample_xy(*self._xy(lat, lon))

    def gradient(self, lat: float, lon: float) -> tuple[float, float]:
        """(dz/d_east, dz/d_north) in metres per metre via central differences."""
        r = self.raster
        x, y = self._xy(lat, lon)
        if r.model_type == "geographic":
            m_lon, m_lat = metres_per_degree(lat)
            step_x, step_y = r.dx, r.dy
            dist_x, dist_y = 2 * step_x * m_lon, 2 * step_y * m_lat
        else:
            step_x, step_y = r.dx, r.dy
            dist_x, dist_y = 2 * step_x, 2 * step_y
        ze = self._sample_xy(x + step_x, y) - self._sample_xy(x - step_x, y)
        zn = self._sample_xy(x, y + step_y) - self._sample_xy(x, y - step_y)
        return ze / dist_x, zn / dist_y

    def local_metres(self, lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
        """East/north offset in metres of (lat, lon) from (lat0, lon0)."""
        m_lon, m_lat = metres_per_degree(lat0)
        return (lon - lon0) * m_lon, (lat - lat0) * m_lat


@dataclass
class SlopeProfile:
    t_s: np.ndarray
    pitch_deg: np.ndarray
    camber_deg: np.ndarray
    elevation_m: np.ndarray
    provenance: Provenance
    reason: str = ""

    def to_json(self) -> dict:
        def clean(a: np.ndarray) -> list:
            return [None if not math.isfinite(v) else round(float(v), 4) for v in a]
        return {
            "t_s": [float(t) for t in self.t_s],
            "pitch_deg": clean(self.pitch_deg),
            "camber_deg": clean(self.camber_deg),
            "elevation_m": clean(self.elevation_m),
            "provenance": self.provenance.value,
            "reason": self.reason,
        }


def _headings_en(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Unit east/north direction of travel per GPS sample (central differences)."""
    n = len(lat)
    out = np.zeros((n, 2))
    if n < 2:
        return out * np.nan
    m_lon, m_lat = metres_per_degree(float(np.nanmean(lat)))
    e = (lon - lon[0]) * m_lon
    nn = (lat - lat[0]) * m_lat
    de = np.gradient(e)
    dn = np.gradient(nn)
    norm = np.hypot(de, dn)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, 0], out[:, 1] = de / norm, dn / norm
    out[norm < 1e-6] = np.nan
    return out


def slope_profile(dem: Dem | None, t_s: Sequence[float], lat: Sequence[float], lon: Sequence[float],
                  heading_en: np.ndarray | None = None,
                  surface_label: str = "DEM bare earth used as the snow surface") -> SlopeProfile:
    """Slope pitch and camber along a GPS track.

    Returns an all-NaN profile with provenance `unavailable` when there is no
    DEM or the track leaves it; never invents a slope.
    """
    t = np.asarray(t_s, dtype=float)
    la, lo = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if not (t.shape == la.shape == lo.shape) or t.ndim != 1:
        raise DemError("t_s, lat and lon must be 1-D and the same length")
    nan = np.full(t.shape, np.nan)
    if dem is None:
        return SlopeProfile(t, nan, nan.copy(), nan.copy(), Provenance.UNAVAILABLE, "no DEM supplied")
    if len(t) < 2:
        return SlopeProfile(t, nan, nan.copy(), nan.copy(), Provenance.UNAVAILABLE, "need at least two GPS samples")
    hd = heading_en if heading_en is not None else _headings_en(la, lo)
    pitch, camber, elev = nan.copy(), nan.copy(), nan.copy()
    for i in range(len(t)):
        gx, gy = dem.gradient(la[i], lo[i])
        elev[i] = dem.elevation(la[i], lo[i])
        hx, hy = hd[i]
        if not all(math.isfinite(v) for v in (gx, gy, hx, hy)):
            continue
        # Ground rise along the heading is grad . h; pitch is the fall ahead.
        pitch[i] = math.degrees(math.atan(-(gx * hx + gy * hy)))
        # Skier's right in east/north is the heading rotated -90 degrees: (hy, -hx).
        camber[i] = math.degrees(math.atan(-(gx * hy + gy * -hx)))
    if np.all(np.isnan(pitch)):
        return SlopeProfile(t, pitch, camber, elev, Provenance.UNAVAILABLE, "GPS track does not overlap the DEM")
    return SlopeProfile(t, pitch, camber, elev, Provenance.ESTIMATED, surface_label)


def fetch_usgs_3dep(bbox_lonlat: tuple[float, float, float, float], out_path: Path, *, resolution_m: float = 1.0,
                    timeout_s: float = 60.0, max_pixels: int = 4000) -> Path | None:
    """Download a 3DEP elevation tile for a lon/lat bbox as a geographic GeoTIFF.

    Returns None on any network or service failure; the caller then marks
    LiDAR `unavailable`. Never called unless the user asks for a fetch.
    """
    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    if not (min_lon < max_lon and min_lat < max_lat):
        raise DemError("bbox must be (min_lon, min_lat, max_lon, max_lat) with min < max")
    m_lon, m_lat = metres_per_degree((min_lat + max_lat) / 2)
    w = int(min(max_pixels, max(2, math.ceil((max_lon - min_lon) * m_lon / resolution_m))))
    h = int(min(max_pixels, max(2, math.ceil((max_lat - min_lat) * m_lat / resolution_m))))
    params = {
        "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
        "bboxSR": "4326", "imageSR": "4326", "size": f"{w},{h}",
        "format": "tiff", "pixelType": "F32", "noDataInterpretation": "esriNoDataMatchAny",
        "interpolation": "RSP_BilinearInterpolation", "f": "image",
    }
    base = os.environ.get("TURNPRO_USGS_3DEP_URL", USGS_3DEP_EXPORT_URL)
    if not base.startswith("https://"):
        raise DemError("TURNPRO_USGS_3DEP_URL must be an https URL")
    url = base + "?" + urllib.parse.urlencode(params)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "turnpro-companion"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (https enforced above)
            data = resp.read()
    except (OSError, ValueError):
        return None
    if data[:2] not in (b"II", b"MM"):
        return None
    out_path = Path(out_path)
    out_path.write_bytes(data)
    try:
        read_geotiff(out_path)
    except GeoTiffError:
        out_path.unlink(missing_ok=True)
        return None
    return out_path


# -- vector helpers -------------------------------------------------------------

def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-12, v / n, np.nan)


def _rodrigues(points: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotate points (F, J, 3) about per-frame unit axes (F, 3) by angles (F,) radians."""
    k = axis[:, None, :]
    c = np.cos(angle)[:, None, None]
    s = np.sin(angle)[:, None, None]
    dot = np.sum(points * k, axis=-1, keepdims=True)
    return points * c + np.cross(k, points) * s + k * dot * (1 - c)


def horizontal_headings(root_xyz: np.ndarray, timeline: FrameTimeline | None = None) -> np.ndarray:
    """Per-frame unit direction of travel in the ground plane (perpendicular to +Y).

    Derivatives use the timeline's PTS when given, so variable frame spacing is
    respected. Frames with no motion fall back to +Z.
    """
    p = np.asarray(root_xyz, dtype=float)
    if len(p) < 2:
        return np.tile(FORWARD, (len(p), 1))
    t = np.asarray(timeline.pts_s) if timeline is not None else np.arange(len(p), dtype=float)
    v = np.gradient(p, t, axis=0)
    v[:, 1] = 0.0
    h = _normalize(v)
    bad = ~np.all(np.isfinite(h), axis=1)
    h[bad] = FORWARD
    return h


# -- slope-pitch correction -----------------------------------------------------

def correct_slope_pitch(joints: np.ndarray, pitch_deg: "np.ndarray | float", *, pivot: np.ndarray | None = None,
                        heading: np.ndarray | None = None) -> np.ndarray:
    """Tilt a flat-floor monocular pose forward into the real slope.

    Monocular 3D models assume a level floor, so a skier standing square to a
    30 degree slope comes out upright relative to gravity. Laid on sloped skis,
    that pose reads as 30 degrees in the back seat. Rotating each frame about
    the ski's lateral axis (up x heading), through `pivot` (default: the
    lowest joint, i.e. the boots), by the local downhill pitch restores the
    stance relative to the slope. NaN pitch leaves the frame unchanged.
    """
    j = np.asarray(joints, dtype=float)
    if j.ndim != 3 or j.shape[-1] != 3:
        raise ValueError("joints must be (frames, joints, 3)")
    f = j.shape[0]
    pitch = np.broadcast_to(np.asarray(pitch_deg, dtype=float), (f,)).copy()
    pitch[~np.isfinite(pitch)] = 0.0
    h = np.tile(FORWARD, (f, 1)) if heading is None else _normalize(np.asarray(heading, dtype=float))
    axis = _normalize(np.cross(np.tile(UP, (f, 1)), h))
    if pivot is None:
        low = np.argmin(j[:, :, 1], axis=1)
        pivot = j[np.arange(f), low]
    pv = np.asarray(pivot, dtype=float).reshape(f, 1, 3)
    return _rodrigues(j - pv, axis, np.radians(pitch)) + pv


def slope_normal(pitch_deg: float, heading: np.ndarray = FORWARD) -> np.ndarray:
    """Unit normal of a plane descending by `pitch_deg` along `heading`."""
    h = heading / np.linalg.norm(heading)
    p = math.radians(pitch_deg)
    return UP * math.cos(p) + h * math.sin(p)


def stance_tilt_deg(joints: np.ndarray, base: int, top: int, pitch_deg: float, heading: np.ndarray = FORWARD) -> np.ndarray:
    """Signed fore/aft angle of the base->top body axis from the slope normal.

    Negative means leaning uphill (back seat), positive means forward.
    """
    j = np.asarray(joints, dtype=float)
    axis = _normalize(j[:, top] - j[:, base])
    n = slope_normal(pitch_deg, heading)
    h = heading / np.linalg.norm(heading)
    lateral = np.cross(UP, h)
    # Signed angle from n to the body axis about the lateral axis.
    cross = np.cross(np.broadcast_to(n, axis.shape), axis)
    return np.degrees(np.arctan2(cross @ lateral, axis @ n))


# -- mirroring ------------------------------------------------------------------

_SIDE_PATTERNS = [
    (re.compile(r"Left"), "Left", "Right"), (re.compile(r"Right"), "Right", "Left"),
    (re.compile(r"left"), "left", "right"), (re.compile(r"right"), "right", "left"),
    (re.compile(r"^L_"), "L_", "R_"), (re.compile(r"^R_"), "R_", "L_"),
    (re.compile(r"^l_"), "l_", "r_"), (re.compile(r"^r_"), "r_", "l_"),
    (re.compile(r"_L$"), "_L", "_R"), (re.compile(r"_R$"), "_R", "_L"),
    (re.compile(r"_l$"), "_l", "_r"), (re.compile(r"_r$"), "_r", "_l"),
]


def mirror_permutation(joint_names: Sequence[str]) -> np.ndarray:
    """Index map that swaps every left joint with its right partner.

    Raises if a sided joint has no partner, so a mirrored ghost can never end up
    with two left hands.
    """
    names = list(joint_names)
    index = {n: i for i, n in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("joint names must be unique")
    perm = np.arange(len(names))
    for i, name in enumerate(names):
        for pat, _side, b in _SIDE_PATTERNS:
            if pat.search(name):
                partner = pat.sub(b, name, count=1)
                if partner not in index:
                    raise ValueError(f"joint {name!r} has no mirror partner {partner!r}")
                perm[i] = index[partner]
                break
    if not np.array_equal(perm[perm], np.arange(len(names))):
        raise ValueError("mirror permutation is not an involution")
    return perm


def mirror_pose(joints: np.ndarray, joint_names: Sequence[str], *, heading: np.ndarray | None = None,
                pivot: np.ndarray | None = None) -> np.ndarray:
    """Reflect a pose through the ski's forward plane (spanned by up and heading).

    Positions are reflected through the plane that passes through `pivot`
    (default: the per-frame joint centroid) and the left/right joints swap so
    the reflected skier still has an anatomically correct left side.
    """
    j = np.asarray(joints, dtype=float)
    f = j.shape[0]
    h = np.tile(FORWARD, (f, 1)) if heading is None else _normalize(np.asarray(heading, dtype=float))
    n = _normalize(np.cross(np.tile(UP, (f, 1)), h))[:, None, :]
    c = j.mean(axis=1, keepdims=True) if pivot is None else np.asarray(pivot, dtype=float).reshape(f, 1, 3)
    d = np.sum((j - c) * n, axis=-1, keepdims=True)
    reflected = j - 2 * d * n
    return reflected[:, mirror_permutation(joint_names)]


def mirror_quaternions_x(quat_wxyz: np.ndarray) -> np.ndarray:
    """Reflect rotations through the Y-Z plane: (w, x, y, z) -> (w, x, -y, -z)."""
    q = np.array(quat_wxyz, dtype=float, copy=True)
    q[..., 2] *= -1
    q[..., 3] *= -1
    return q


# -- overhead metrics -----------------------------------------------------------

def _signed_angle_about_up(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed angle (degrees) from a to b about +Y; positive = toward the skier's left."""
    a = a.copy()
    b = b.copy()
    a[..., 1] = 0.0
    b[..., 1] = 0.0
    cross_y = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross_y, dot))


@dataclass
class SeparationMetrics:
    separation_deg: np.ndarray           # shoulders relative to hips
    hip_counter_rotation_deg: np.ndarray  # hips relative to direction of travel
    shoulder_rotation_deg: np.ndarray     # shoulders relative to direction of travel
    provenance: Provenance

    def to_json(self) -> dict:
        def r(a: np.ndarray) -> list:
            return [None if not math.isfinite(v) else round(float(v), 3) for v in a]
        return {
            "separation_deg": r(self.separation_deg),
            "hip_counter_rotation_deg": r(self.hip_counter_rotation_deg),
            "shoulder_rotation_deg": r(self.shoulder_rotation_deg),
            "provenance": self.provenance.value,
        }


def overhead_separation(joints: np.ndarray, joint_names: Sequence[str], *, heading: np.ndarray | None = None,
                        pose_provenance: "Provenance | str" = Provenance.ESTIMATED,
                        hips: tuple[str, str] = ("LeftLeg", "RightLeg"),
                        shoulders: tuple[str, str] = ("LeftArm", "RightArm")) -> SeparationMetrics:
    """Upper/lower body separation and hip counter-rotation seen from above.

    Each body segment's facing direction is (left - right) x up, projected onto
    the ground plane. Angles are signed about +Y: positive turns toward the
    skier's left.
    """
    j = np.asarray(joints, dtype=float)
    idx = {n: i for i, n in enumerate(joint_names)}
    for n in (*hips, *shoulders):
        if n not in idx:
            raise ValueError(f"joint {n!r} not in track")
    f = j.shape[0]
    h = np.tile(FORWARD, (f, 1)) if heading is None else np.asarray(heading, dtype=float)
    hip_line = j[:, idx[hips[0]]] - j[:, idx[hips[1]]]
    sh_line = j[:, idx[shoulders[0]]] - j[:, idx[shoulders[1]]]
    up = np.tile(UP, (f, 1))
    hip_fwd = np.cross(hip_line, up)
    sh_fwd = np.cross(sh_line, up)
    return SeparationMetrics(
        separation_deg=_signed_angle_about_up(hip_fwd, sh_fwd),
        hip_counter_rotation_deg=_signed_angle_about_up(h, hip_fwd),
        shoulder_rotation_deg=_signed_angle_about_up(h, sh_fwd),
        provenance=combine(pose_provenance, Provenance.ESTIMATED),
    )


# -- turn comparison ------------------------------------------------------------

def canonicalize(joints: np.ndarray, heading: np.ndarray, root_index: int) -> np.ndarray:
    """Express each frame pelvis-centred with heading rotated onto +Z."""
    j = np.asarray(joints, dtype=float)
    yaw = np.arctan2(heading[:, 0], heading[:, 2])  # angle of heading from +Z toward +X
    c, s = np.cos(-yaw), np.sin(-yaw)
    centred = j - j[:, root_index:root_index + 1]
    x, y, z = centred[..., 0], centred[..., 1], centred[..., 2]
    out = np.empty_like(centred)
    out[..., 0] = c[:, None] * x + s[:, None] * z
    out[..., 1] = y
    out[..., 2] = -s[:, None] * x + c[:, None] * z
    return out


def resample_phase(timeline: FrameTimeline, values: np.ndarray, start_s: float, end_s: float, samples: int) -> np.ndarray:
    """Sample per-frame values at `samples` evenly spaced turn phases in [0, 1]."""
    if not end_s > start_s:
        raise ValueError("turn end must be after its start")
    out = []
    for ph in np.linspace(0.0, 1.0, samples):
        v = timeline.interpolate(start_s + ph * (end_s - start_s), values)
        if v is None:
            raise ValueError(f"turn time {start_s + ph * (end_s - start_s):.3f}s is outside the timeline")
        out.append(v)
    return np.stack(out)


@dataclass
class MirrorComparison:
    strong_turn: str
    weak_turn: str
    phase: np.ndarray
    rms_joint_distance_m: np.ndarray
    strong_mirrored_separation_deg: np.ndarray
    weak_separation_deg: np.ndarray
    strong_mirrored_hip_rotation_deg: np.ndarray
    weak_hip_rotation_deg: np.ndarray
    provenance: Provenance
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        def r(a: np.ndarray) -> list:
            return [None if not math.isfinite(v) else round(float(v), 4) for v in a]
        return {
            "schema_version": "mirror_compare/1.0",
            "strong_turn": self.strong_turn,
            "weak_turn": self.weak_turn,
            "phase": r(self.phase),
            "rms_joint_distance_m": r(self.rms_joint_distance_m),
            "mean_rms_joint_distance_m": round(float(np.nanmean(self.rms_joint_distance_m)), 4),
            "strong_mirrored_separation_deg": r(self.strong_mirrored_separation_deg),
            "weak_separation_deg": r(self.weak_separation_deg),
            "strong_mirrored_hip_rotation_deg": r(self.strong_mirrored_hip_rotation_deg),
            "weak_hip_rotation_deg": r(self.weak_hip_rotation_deg),
            "provenance": self.provenance.value,
            "notes": self.notes,
        }


def mirror_compare(timeline: FrameTimeline, joints: np.ndarray, joint_names: Sequence[str], root_index: int,
                   strong: dict, weak: dict, *, pose_provenance: "Provenance | str", samples: int = 50) -> MirrorComparison:
    """Mirror the strong turn onto the weak side and lock both by turn phase.

    `strong`/`weak` are turns.json entries (id, start_s, end_s, direction).
    Both turns are canonicalised (pelvis-centred, heading on +Z) before the
    strong one is reflected, so the comparison is about body shape, not where
    on the hill each turn happened.
    """
    if strong.get("direction") == weak.get("direction"):
        raise ValueError("mirror-compare needs a left turn and a right turn")
    j = np.asarray(joints, dtype=float)
    heading = horizontal_headings(j[:, root_index], timeline)
    canon = canonicalize(j, heading, root_index)
    flat = canon.reshape(len(canon), -1)
    s = resample_phase(timeline, flat, strong["start_s"], strong["end_s"], samples).reshape(samples, -1, 3)
    w = resample_phase(timeline, flat, weak["start_s"], weak["end_s"], samples).reshape(samples, -1, 3)
    s_m = mirror_pose(s, joint_names, pivot=np.zeros((samples, 3)))
    rms = np.sqrt(np.mean(np.sum((s_m - w) ** 2, axis=-1), axis=-1))
    sep_s = overhead_separation(s_m, joint_names, pose_provenance=pose_provenance)
    sep_w = overhead_separation(w, joint_names, pose_provenance=pose_provenance)
    return MirrorComparison(
        strong_turn=str(strong.get("id")), weak_turn=str(weak.get("id")),
        phase=np.linspace(0.0, 1.0, samples), rms_joint_distance_m=rms,
        strong_mirrored_separation_deg=sep_s.separation_deg, weak_separation_deg=sep_w.separation_deg,
        strong_mirrored_hip_rotation_deg=sep_s.hip_counter_rotation_deg, weak_hip_rotation_deg=sep_w.hip_counter_rotation_deg,
        provenance=combine(pose_provenance, Provenance.ESTIMATED),
        notes=["Phase 0 is turn start and 1 is turn end; both turns are time-normalised through frame_timeline/1.0."],
    )


def load_gps_track(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GPS JSON on the clip clock: {"t_s": [...], "lat": [...], "lon": [...]}."""
    obj = json.loads(Path(path).read_text())
    t, la, lo = (np.asarray(obj[k], dtype=float) for k in ("t_s", "lat", "lon"))
    if not (t.shape == la.shape == lo.shape) or t.ndim != 1 or len(t) < 2:
        raise DemError("GPS track needs equal-length t_s, lat and lon with at least two samples")
    if np.any(np.diff(t) <= 0):
        raise DemError("GPS t_s must be strictly increasing")
    if np.any(np.abs(la) > 90) or np.any(np.abs(lo) > 180):
        raise DemError("GPS lat/lon out of range")
    return t, la, lo
