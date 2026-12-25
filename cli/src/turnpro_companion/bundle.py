"""Read, write and validate `outboard_scene/1.0` bundles (directories or .zip).

A bundle directory holds::

    manifest.json            outboard_scene/1.0 manifest (schema/outboard_scene_1_0.schema.json)
    frame_timeline.json      frame_timeline/1.0
    soma_track_77j.json      soma_track_77j/1.0 (inline JSON, or a header for the .bin)
    soma_track_77j.bin       optional little-endian float32 arrays
    imu_g25.json             imu_g25/1.0
    turns.json               turns/1.0
    diorama.usdz             optional terrain relief plinth
    slope_profile.json       optional per-frame slope pitch/camber

Every per-frame array has exactly one row per timeline frame. The zip form
unpacks straight to this layout with no enclosing folder.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

import numpy as np

from . import __version__, ENGINE_NAME
from .provenance import Provenance, ProvenanceError, check_manifest_provenance, parse, rank
from .timeline import FrameTimeline, TimelineError

SCHEMA_VERSION = "outboard_scene/1.0"
TRACK_SCHEMA = "soma_track_77j/1.0"
IMU_SCHEMA = "imu_g25/1.0"
TURNS_SCHEMA = "turns/1.0"
TRACK_ARRAYS = (("joints_global_m", 3), ("root_translation_m", None), ("root_quat_wxyz", None), ("occlusion", 2))

MAX_ZIP_MEMBERS = 64
MAX_ZIP_BYTES = 4 * 1024 ** 3

FILES = {
    "timeline": "frame_timeline.json",
    "soma_track": "soma_track_77j.json",
    "soma_track_bin": "soma_track_77j.bin",
    "imu_g25": "imu_g25.json",
    "turns": "turns.json",
    "terrain_plinth_usdz": "diorama.usdz",
    "slope_profile": "slope_profile.json",
}


class BundleError(ValueError):
    pass


def load_schema() -> dict:
    text = resources.files("turnpro_companion").joinpath("schemas/outboard_scene_1_0.schema.json").read_text()
    return json.loads(text)


# -- soma track -------------------------------------------------------------------

@dataclass
class SomaTrack:
    joint_names: list[str]
    joints_global_m: np.ndarray
    root_translation_m: np.ndarray
    root_quat_wxyz: np.ndarray
    occlusion: np.ndarray
    provenance: str
    root_joint: str = "Hips"
    slope_pitch_corrected: bool = False
    soma: dict | None = None
    backend: str = ""
    occlusion_provenance: str = "unavailable"

    @property
    def frame_count(self) -> int:
        return int(self.joints_global_m.shape[0])

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "joints_global_m": self.joints_global_m,
            "root_translation_m": self.root_translation_m,
            "root_quat_wxyz": self.root_quat_wxyz,
            "occlusion": self.occlusion,
        }

    def header(self) -> dict:
        return {
            "schema_version": TRACK_SCHEMA,
            "clock": "frame_timeline/1.0",
            "frame_count": self.frame_count,
            "joint_count": len(self.joint_names),
            "joint_names": list(self.joint_names),
            "root_joint": self.root_joint,
            "coordinates": "Y_up_metres_X_left_Z_forward",
            "provenance": parse(self.provenance).value,
            "backend": self.backend,
            "slope_pitch_corrected": self.slope_pitch_corrected,
            "contact_ik_applied": False,
            "occlusion_provenance": parse(self.occlusion_provenance).value,
            "soma": self.soma or {},
        }


def _round_list(a: np.ndarray, nd: int = 5) -> list:
    return np.round(a.astype(float), nd).tolist()


def write_track(track: SomaTrack, out_dir: Path, encoding: str = "json") -> list[str]:
    """Write the track; returns the file names written."""
    hdr = track.header()
    if encoding == "json":
        hdr["encoding"] = "json"
        for name, arr in track.arrays().items():
            hdr[name] = _round_list(arr)
        (out_dir / FILES["soma_track"]).write_text(json.dumps(hdr))
        return [FILES["soma_track"]]
    if encoding != "bin":
        raise BundleError(f"unknown track encoding {encoding!r}")
    hdr["encoding"] = "bin"
    entries, offset, blobs = [], 0, []
    for name, arr in track.arrays().items():
        data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        entries.append({"name": name, "shape": list(arr.shape), "offset_bytes": offset, "length_bytes": len(data)})
        blobs.append(data)
        offset += len(data)
    hdr["binary"] = {"file": FILES["soma_track_bin"], "dtype": "float32", "byte_order": "little", "arrays": entries}
    (out_dir / FILES["soma_track_bin"]).write_bytes(b"".join(blobs))
    (out_dir / FILES["soma_track"]).write_text(json.dumps(hdr))
    return [FILES["soma_track"], FILES["soma_track_bin"]]


def read_track(path: Path) -> SomaTrack:
    hdr = json.loads(Path(path).read_text())
    if hdr.get("schema_version") != TRACK_SCHEMA:
        raise BundleError(f"soma track schema_version must be {TRACK_SCHEMA!r}")
    enc = hdr.get("encoding")
    arrays: dict[str, np.ndarray] = {}
    if enc == "json":
        for name, _ in TRACK_ARRAYS:
            if name not in hdr:
                raise BundleError(f"soma track is missing {name}")
            arrays[name] = np.asarray(hdr[name], dtype=float)
    elif enc == "bin":
        b = hdr.get("binary") or {}
        if b.get("dtype") != "float32" or b.get("byte_order") != "little":
            raise BundleError("soma track binary must be little-endian float32")
        bin_name = b.get("file", "")
        _check_relative(bin_name, "soma track binary file")
        raw = (Path(path).parent / bin_name).read_bytes()
        for e in b.get("arrays", []):
            shape = tuple(int(s) for s in e["shape"])
            off, length = int(e["offset_bytes"]), int(e["length_bytes"])
            if length != int(np.prod(shape)) * 4 or off < 0 or off + length > len(raw):
                raise BundleError(f"soma track binary entry {e.get('name')!r} has a bad offset or length")
            arrays[e["name"]] = np.frombuffer(raw, dtype="<f4", count=length // 4, offset=off).reshape(shape).astype(float)
        for name, _ in TRACK_ARRAYS:
            if name not in arrays:
                raise BundleError(f"soma track binary is missing {name}")
    else:
        raise BundleError(f"soma track encoding must be 'json' or 'bin', got {enc!r}")
    return SomaTrack(
        joint_names=list(hdr.get("joint_names", [])),
        joints_global_m=arrays["joints_global_m"], root_translation_m=arrays["root_translation_m"],
        root_quat_wxyz=arrays["root_quat_wxyz"], occlusion=arrays["occlusion"],
        provenance=hdr.get("provenance", ""), root_joint=hdr.get("root_joint", "Hips"),
        slope_pitch_corrected=bool(hdr.get("slope_pitch_corrected", False)), soma=hdr.get("soma"),
        backend=hdr.get("backend", ""), occlusion_provenance=hdr.get("occlusion_provenance", ""),
    )


# -- imu ----------------------------------------------------------------------------

def imu_json(timeline: FrameTimeline, t_s: np.ndarray | None, g25: np.ndarray | None, provenance: "Provenance | str",
             sync_offset_s: float = 0.0, source: str = "") -> dict:
    from .timeline import resample_to_frames

    prov = parse(provenance)
    if t_s is None or g25 is None or len(t_s) == 0:
        if prov != Provenance.UNAVAILABLE:
            raise BundleError("IMU provenance must be 'unavailable' when there is no IMU data")
        return {"schema_version": IMU_SCHEMA, "clock": "frame_timeline/1.0", "provenance": prov.value,
                "quantity": "resultant load (g)", "rate_hz_nominal": None, "sync_offset_s": None,
                "source": source, "t_s": [], "g25": [], "frame_g25": [None] * len(timeline)}
    if prov == Provenance.UNAVAILABLE:
        raise BundleError("IMU data present but provenance is 'unavailable'")
    t_s, g25 = np.asarray(t_s, float), np.asarray(g25, float)
    frame = resample_to_frames(timeline, t_s, g25)
    rate = float(1.0 / np.median(np.diff(t_s))) if len(t_s) > 1 else None
    return {
        "schema_version": IMU_SCHEMA, "clock": "frame_timeline/1.0", "provenance": prov.value,
        "quantity": "resultant load (g)", "rate_hz_nominal": rate, "sync_offset_s": sync_offset_s, "source": source,
        "t_s": np.round(t_s, 6).tolist(), "g25": np.round(g25, 5).tolist(),
        "frame_g25": [None if not math.isfinite(v) else round(float(v), 5) for v in frame],
    }


def load_imu_input(path: Path, sync_offset_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """IMU input JSON: {"t_s": [...], "g25": [...]} or {"t_s", "ax", "ay", "az"} in g.

    `t_s + sync_offset_s` must land on the clip clock.
    """
    obj = json.loads(Path(path).read_text())
    t = np.asarray(obj["t_s"], dtype=float) + sync_offset_s
    if "g25" in obj:
        g = np.asarray(obj["g25"], dtype=float)
    elif all(k in obj for k in ("ax", "ay", "az")):
        g = np.sqrt(np.asarray(obj["ax"], float) ** 2 + np.asarray(obj["ay"], float) ** 2 + np.asarray(obj["az"], float) ** 2)
    else:
        raise BundleError("IMU input needs g25 or ax/ay/az alongside t_s")
    if t.shape != g.shape or t.ndim != 1 or len(t) < 2:
        raise BundleError("IMU t_s and values must be 1-D, equal length, at least two samples")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise BundleError("IMU t_s must be finite and strictly increasing")
    if not np.all(np.isfinite(g)):
        raise BundleError("IMU values must be finite")
    return t, g


# -- manifest -----------------------------------------------------------------------

def build_manifest(*, clip_id: str, timeline: FrameTimeline, provenance: dict, video_filename: str | None,
                   backend: str, devices: dict | None, soma: dict | None, include_audio: bool,
                   slope: dict, terrain_plinth: bool, extra_assets: dict | None = None) -> dict:
    if include_audio:
        raise BundleError("include_audio must stay false: outboard exports are silent")
    vf = PurePosixPath(video_filename.replace("\\", "/")).name if video_filename else None
    assets = {
        "timeline": FILES["timeline"],
        "soma_rig_usdz": None,
        "soma_track": FILES["soma_track"],
        "imu_g25": FILES["imu_g25"],
        "terrain_plinth_usdz": FILES["terrain_plinth_usdz"] if terrain_plinth else None,
        "turns": FILES["turns"],
    }
    assets.update(extra_assets or {})
    return {
        "schema_version": SCHEMA_VERSION,
        "clip_id": clip_id,
        "video_filename": vf,
        "fps_nominal": round(timeline.nominal_fps(), 6),
        "duration_s": round(timeline.duration_s(), 6),
        "pipeline_version": f"{ENGINE_NAME}/{__version__} backend={backend}",
        "provenance": dict(provenance),
        "assets": assets,
        "engine": {"name": ENGINE_NAME, "version": __version__, "backend": backend, "devices": devices, "soma": soma},
        "sensors": {"dual_foot_force": False},
        "exports": {"include_audio": False},
        "slope_correction": slope,
    }


def write_scene(out_dir: Path, *, manifest: dict, timeline: FrameTimeline, track: SomaTrack, imu: dict, turns: dict,
                encoding: str = "json", slope_profile: dict | None = None, diorama_src: Path | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A rerun into the same directory must not leave files from the previous run behind.
    keep = Path(diorama_src).resolve() if diorama_src is not None else None
    for stale in ["manifest.json", *FILES.values()]:
        p = out_dir / stale
        if p.resolve() != keep:
            p.unlink(missing_ok=True)
    if track.frame_count != len(timeline):
        raise BundleError(f"track has {track.frame_count} frames; timeline has {len(timeline)}")
    timeline.save(out_dir / FILES["timeline"])
    write_track(track, out_dir, encoding)
    (out_dir / FILES["imu_g25"]).write_text(json.dumps(imu))
    (out_dir / FILES["turns"]).write_text(json.dumps(turns, indent=1))
    if slope_profile is not None:
        (out_dir / FILES["slope_profile"]).write_text(json.dumps(slope_profile))
    if diorama_src is not None:
        dst = out_dir / FILES["terrain_plinth_usdz"]
        if Path(diorama_src).resolve() != dst.resolve():
            shutil.copyfile(diorama_src, dst)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out_dir


# -- zip ----------------------------------------------------------------------------

def write_zip(scene_dir: Path, zip_path: Path) -> Path:
    scene_dir = Path(scene_dir)
    mpath = scene_dir / "manifest.json"
    if not mpath.is_file():
        raise BundleError(f"{scene_dir.name} has no manifest.json")
    # Only files the manifest points at (plus the track's binary sidecar) go in the zip.
    manifest = json.loads(mpath.read_text())
    wanted = set()
    for key, name in (manifest.get("assets") or {}).items():
        if isinstance(name, str):
            _check_relative(name, f"assets.{key}")
            wanted.add(name)
    track_name = (manifest.get("assets") or {}).get("soma_track")
    if isinstance(track_name, str) and (scene_dir / track_name).is_file():
        bin_name = (json.loads((scene_dir / track_name).read_text()).get("binary") or {}).get("file")
        if isinstance(bin_name, str):
            _check_relative(bin_name, "soma track binary file")
            wanted.add(bin_name)
    missing = sorted(n for n in wanted if not (scene_dir / n).is_file())
    if missing:
        raise BundleError(f"manifest names files that are missing: {', '.join(missing)}")
    names = sorted(wanted)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ["manifest.json"] + [n for n in names if n != "manifest.json"]:
            # .usdz is already a stored zip; deflating it again gains nothing.
            ctype = zipfile.ZIP_STORED if name.endswith((".usdz", ".bin")) else zipfile.ZIP_DEFLATED
            zf.write(scene_dir / name, arcname=name, compress_type=ctype)
    return Path(zip_path)


def _check_relative(name: str, what: str) -> None:
    if not isinstance(name, str) or not name:
        raise BundleError(f"{what} must be a non-empty relative path")
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":"):
        raise BundleError(f"{what} {name!r} must stay inside the bundle")


def extract_zip(zip_path: Path, dest: Path) -> Path:
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise BundleError(f"zip has {len(infos)} members; limit is {MAX_ZIP_MEMBERS}")
        if sum(i.file_size for i in infos) > MAX_ZIP_BYTES:
            raise BundleError("zip expands beyond the 4 GiB limit")
        for info in infos:
            _check_relative(info.filename, "zip member")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise BundleError(f"zip member {info.filename!r} is a symlink")
            if "/" in info.filename.strip("/"):
                raise BundleError(f"zip member {info.filename!r} is nested; bundles unpack flat")
        for info in infos:
            if info.is_dir():
                continue
            target = Path(dest) / PurePosixPath(info.filename).name
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    return Path(dest)


@contextmanager
def open_scene(path: Path) -> Iterator[Path]:
    """Yield a directory for a bundle given as a directory or a .zip."""
    path = Path(path)
    if path.is_dir():
        yield path
        return
    if not zipfile.is_zipfile(path):
        raise BundleError(f"{path.name} is neither a bundle directory nor a zip")
    with tempfile.TemporaryDirectory(prefix="turnpro-scene-") as tmp:
        yield extract_zip(path, Path(tmp))


# -- validation ---------------------------------------------------------------------

def _finite(a: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(a)))


def validate_scene_dir(d: Path) -> list[str]:
    import jsonschema

    errors: list[str] = []
    mpath = d / "manifest.json"
    if not mpath.is_file():
        return ["manifest.json is missing"]
    try:
        manifest = json.loads(mpath.read_text())
    except json.JSONDecodeError as exc:
        return [f"manifest.json is not valid JSON: {exc}"]
    validator = jsonschema.Draft202012Validator(load_schema())
    for err in sorted(validator.iter_errors(manifest), key=lambda e: list(e.path)):
        loc = "/".join(str(p) for p in err.path) or "(root)"
        errors.append(f"manifest {loc}: {err.message}")
    if errors:
        return errors

    sensors = manifest.get("sensors") or {}
    errors += [f"manifest {p}" for p in check_manifest_provenance(
        manifest["provenance"], dual_foot_force_sensors=bool(sensors.get("dual_foot_force")))]
    if (manifest.get("exports") or {}).get("include_audio"):
        errors.append("manifest exports.include_audio must be false")
    vf = manifest.get("video_filename")
    if vf and ("/" in vf or "\\" in vf):
        errors.append("manifest video_filename must be a bare file name, not a path")

    assets = manifest["assets"]
    paths: dict[str, Path] = {}
    for key, name in assets.items():
        if name is None:
            continue
        try:
            _check_relative(name, f"assets.{key}")
        except BundleError as exc:
            errors.append(str(exc))
            continue
        p = d / name
        if not p.is_file():
            errors.append(f"assets.{key}: {name} not found in bundle")
        else:
            paths[key] = p
    if errors:
        return errors

    prov = manifest["provenance"]
    try:
        tl = FrameTimeline.load(paths["timeline"])
    except (TimelineError, json.JSONDecodeError, KeyError) as exc:
        return errors + [f"frame_timeline: {exc}"]
    span = tl.end_s - tl.start_s
    if manifest["duration_s"] + 1e-6 < span:
        errors.append(f"duration_s {manifest['duration_s']} is shorter than the timeline span {span:.6f}")

    try:
        track = read_track(paths["soma_track"])
        n, j = track.frame_count, len(track.joint_names)
        if n != len(tl):
            errors.append(f"soma track has {n} frames; timeline has {len(tl)}")
        if j != 77:
            errors.append(f"soma track must have 77 joints, has {j}")
        if len(set(track.joint_names)) != j:
            errors.append("soma track joint names are not unique")
        shapes = {"joints_global_m": (n, j, 3), "root_translation_m": (n, 3), "root_quat_wxyz": (n, 4), "occlusion": (n, j)}
        for name, arr in track.arrays().items():
            if arr.shape != shapes[name]:
                errors.append(f"soma track {name} has shape {arr.shape}, expected {shapes[name]}")
            elif not _finite(arr):
                errors.append(f"soma track {name} has non-finite values")
        if track.occlusion.size and (track.occlusion.min() < 0 or track.occlusion.max() > 1):
            errors.append("soma track occlusion weights must be within [0, 1]")
        if track.provenance != prov["pose_3d"]:
            errors.append(f"soma track provenance {track.provenance!r} != manifest pose_3d {prov['pose_3d']!r}")
        # Fields this engine adds beyond the published contract are required only in
        # bundles it wrote; other producers' bundles are checked only if they carry them.
        ours = (manifest.get("engine") or {}).get("name") == ENGINE_NAME
        if track.occlusion_provenance or ours:
            try:
                if rank(track.occlusion_provenance) > rank(prov["pose_3d"]):
                    errors.append("soma track occlusion_provenance claims more than pose_3d")
            except ProvenanceError:
                errors.append(f"soma track occlusion_provenance {track.occlusion_provenance!r} is not a provenance state")
        if track.occlusion_provenance == "unavailable" and track.occlusion.size and not np.all(track.occlusion == 1.0):
            errors.append("soma track occlusion is unavailable but carries weights other than 1.0")
        engine_soma = (manifest.get("engine") or {}).get("soma")
        checks = [("soma track", track.soma)] + [("manifest engine", engine_soma)]
        for label, soma in checks:
            if soma is None and not ours:
                continue
            soma = soma or {}
            if (soma.get("identity_model_type") != "soma" or soma.get("identity_coeffs_zeroed") is not True
                    or soma.get("contact_ik_disabled") is not True):
                errors.append(f"{label} must record identity_model_type 'soma', zeroed identity_coeffs and contact/IK disabled")
        if json.loads(paths["soma_track"].read_text()).get("contact_ik_applied"):
            errors.append("soma track says contact/IK was applied; skiing needs raw global predictions")
    except (BundleError, KeyError, ValueError, OSError) as exc:
        errors.append(f"soma track: {exc}")

    try:
        imu = json.loads(paths["imu_g25"].read_text())
        if imu.get("schema_version") != IMU_SCHEMA:
            errors.append(f"imu_g25 schema_version must be {IMU_SCHEMA!r}")
        if imu.get("provenance") != prov["imu"]:
            errors.append(f"imu_g25 provenance {imu.get('provenance')!r} != manifest imu {prov['imu']!r}")
        t, g = imu.get("t_s", []), imu.get("g25", [])
        if len(t) != len(g):
            errors.append("imu_g25 t_s and g25 lengths differ")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in t + g):
            errors.append("imu_g25 t_s/g25 must be finite numbers")
        elif len(t) > 1 and any(b <= a for a, b in zip(t, t[1:])):
            errors.append("imu_g25 t_s must be strictly increasing")
        if prov["imu"] == "unavailable" and t:
            errors.append("imu_g25 carries samples but provenance is unavailable")
        if prov["imu"] != "unavailable" and not t:
            errors.append(f"imu provenance is {prov['imu']!r} but imu_g25 has no samples")
        if len(imu.get("frame_g25", [])) != len(tl):
            errors.append("imu_g25 frame_g25 must have one entry per timeline frame")
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        errors.append(f"imu_g25: {exc}")

    try:
        turns = json.loads(paths["turns"].read_text())
        if turns.get("schema_version") != TURNS_SCHEMA:
            errors.append(f"turns schema_version must be {TURNS_SCHEMA!r}")
        if turns.get("provenance") != prov["turns"]:
            errors.append(f"turns provenance {turns.get('provenance')!r} != manifest turns {prov['turns']!r}")
        try:
            if rank(prov["turns"]) > rank(prov["pose_3d"]) and prov["turns"] != "unavailable":
                errors.append("turns provenance claims more than the pose it was derived from")
        except ProvenanceError:
            pass
        for tr in turns.get("turns", []):
            tid = tr.get("id")
            s, a, e = tr.get("start_s"), tr.get("apex_s"), tr.get("end_s")
            if not all(isinstance(v, (int, float)) for v in (s, a, e)) or not (s <= a <= e):
                errors.append(f"turn {tid}: needs start_s <= apex_s <= end_s")
                continue
            if s < tl.start_s or e > tl.end_s:
                errors.append(f"turn {tid}: outside the timeline")
                continue
            for key, tkey in (("start_frame", s), ("apex_frame", a), ("end_frame", e)):
                if key in tr and tr[key] != tl.frame_at(tkey):
                    errors.append(f"turn {tid}: {key} {tr[key]} does not match frame_timeline lookup {tl.frame_at(tkey)}")
            if tr.get("direction") not in ("left", "right"):
                errors.append(f"turn {tid}: direction must be left or right")
    except (json.JSONDecodeError, OSError) as exc:
        errors.append(f"turns: {exc}")

    for key in ("terrain_plinth_usdz", "soma_rig_usdz"):
        if key in paths:
            if not zipfile.is_zipfile(paths[key]):
                errors.append(f"assets.{key} is not a USDZ (zip) package")
            else:
                with zipfile.ZipFile(paths[key]) as zf:
                    first = zf.infolist()[0].filename if zf.infolist() else ""
                    if not first.endswith((".usda", ".usdc", ".usd")):
                        errors.append(f"assets.{key}: first USDZ entry must be a USD layer, got {first!r}")
    if prov["lidar"] != "unavailable" and not (manifest.get("slope_correction") or {}).get("source"):
        errors.append("lidar provenance is set but slope_correction.source is empty")
    return errors


def validate_scene(path: Path) -> list[str]:
    try:
        with open_scene(path) as d:
            return validate_scene_dir(d)
    except (BundleError, zipfile.BadZipFile, OSError) as exc:
        return [str(exc)]


def summarize(path: Path) -> dict[str, Any]:
    with open_scene(path) as d:
        manifest = json.loads((d / "manifest.json").read_text())
        assets = manifest.get("assets", {})
        tl = FrameTimeline.load(d / assets["timeline"])
        turns = json.loads((d / assets["turns"]).read_text())
        track = read_track(d / assets["soma_track"])
        sizes = {p.name: p.stat().st_size for p in sorted(d.iterdir()) if p.is_file()}
        return {
            "clip_id": manifest.get("clip_id"),
            "schema_version": manifest.get("schema_version"),
            "pipeline_version": manifest.get("pipeline_version"),
            "video_filename": manifest.get("video_filename"),
            "frames": len(tl),
            "timeline_source": tl.source,
            "fps_nominal": manifest.get("fps_nominal"),
            "duration_s": manifest.get("duration_s"),
            "provenance": manifest.get("provenance"),
            "slope_correction": manifest.get("slope_correction"),
            "track": {"backend": track.backend, "joints": len(track.joint_names),
                      "slope_pitch_corrected": track.slope_pitch_corrected},
            "turns": [{k: t[k] for k in ("id", "direction", "start_s", "apex_s", "end_s")} for t in turns.get("turns", [])],
            "files": sizes,
        }
