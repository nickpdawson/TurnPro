"""outboard_scene/1.0 validation, zip packing, hashing, and USDZ writing."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import zipfile
from functools import lru_cache
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from .models import PROVENANCE_RANK, provenance_violations

# Files every outboard_scene.zip carries at its root (docs/outboard_api_v1.md,
# client invariant 1).
REQUIRED_SCENE_FILES = (
    "manifest.json",
    "frame_timeline.json",
    "soma_track_77j.json",
    "imu_g25.json",
    "turns.json",
)

# Fixed zip timestamp so identical scenes produce identical archives.
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


class BundleError(Exception):
    """The runner produced output that does not meet the scene contract."""


@lru_cache(maxsize=1)
def scene_validator() -> Draft202012Validator:
    text = (
        resources.files("turnpro_server")
        .joinpath("schemas/outboard_scene_1_0.schema.json")
        .read_text(encoding="utf-8")
    )
    schema = json.loads(text)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _walk_regular_files(root: Path) -> list[Path]:
    """All regular files under root. Symlinks and special files are errors,
    so a runner cannot smuggle host files into an artifact."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            mode = os.lstat(path).st_mode
            if stat.S_ISLNK(mode):
                raise BundleError(f"scene contains a symlink: {path.relative_to(root)}")
            if name in filenames and not stat.S_ISREG(mode):
                raise BundleError(f"scene contains a non-regular file: {path.relative_to(root)}")
            if name in filenames:
                found.append(path)
    return sorted(found)


def _safe_relative(value: str) -> bool:
    p = PurePosixPath(value)
    return bool(value) and not p.is_absolute() and ".." not in p.parts and "\\" not in value


def validate_scene_dir(scene_dir: Path, ceiling: Mapping[str, str]) -> dict[str, Any]:
    """Check a scene directory against outboard_scene/1.0 and the provenance
    ceiling. Returns the parsed manifest."""
    if not scene_dir.is_dir() or scene_dir.is_symlink():
        raise BundleError("runner did not produce an outboard_scene directory")
    _walk_regular_files(scene_dir)

    for name in REQUIRED_SCENE_FILES:
        path = scene_dir / name
        if not path.is_file() or path.is_symlink():
            raise BundleError(f"scene is missing {name}")

    try:
        manifest = json.loads((scene_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"manifest.json is not valid JSON: {exc}") from exc

    errors = sorted(
        scene_validator().iter_errors(manifest), key=lambda e: [str(p) for p in e.path]
    )
    if errors:
        first = errors[0]
        where = "/".join(str(p) for p in first.path) or "(root)"
        raise BundleError(f"manifest.json fails outboard_scene/1.0 at {where}: {first.message}")

    for key, value in manifest["assets"].items():
        # Required assets are strings (the schema checks that). Additive
        # non-string entries are not file references and are left alone.
        if value is None or not isinstance(value, str):
            continue
        if not _safe_relative(value):
            raise BundleError(f"manifest asset {key} has an unsafe path")
        target = scene_dir / value
        if not target.is_file() or target.is_symlink():
            raise BundleError(f"manifest asset {key} points to a missing file: {value}")

    problems = provenance_violations(manifest["provenance"], ceiling)
    if problems:
        raise BundleError("provenance upgrade rejected: " + "; ".join(problems))
    _check_sidecars(scene_dir, ceiling)
    return manifest


# Per-file provenance in the scene must respect the same ceiling as the manifest.
_SIDECAR_PROVENANCE = {
    "imu_g25.json": "imu",
    "turns.json": "turns",
    "soma_track_77j.json": "pose_3d",
}


def _load_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BundleError(f"{path.name} must be a JSON object")
    return data


def _check_sidecars(scene_dir: Path, ceiling: Mapping[str, str]) -> None:
    timeline = _load_object(scene_dir / "frame_timeline.json")
    if timeline.get("schema_version") != "frame_timeline/1.0":
        raise BundleError("frame_timeline.json must declare schema_version frame_timeline/1.0")

    for name, field_name in _SIDECAR_PROVENANCE.items():
        data = _load_object(scene_dir / name)
        if "provenance" in data:
            claimed = data["provenance"]
            if not isinstance(claimed, str) or claimed not in PROVENANCE_RANK:
                raise BundleError(f"{name} provenance {claimed!r} is not a provenance state")
            cap = ceiling[field_name]
            if PROVENANCE_RANK[claimed] > PROVENANCE_RANK[cap]:
                raise BundleError(
                    f"provenance upgrade rejected: {name} claims {claimed}, inputs allow {cap}"
                )
        if name == "soma_track_77j.json":
            # SOMA identity stays locked to the native neutral body (ATTRIBUTIONS.md).
            if data.get("identity_model_type") != "soma":
                raise BundleError('soma_track_77j.json must set identity_model_type "soma"')
            coeffs = data.get("identity_coeffs")
            if (
                not isinstance(coeffs, list)
                or not coeffs
                or any(isinstance(c, bool) or not isinstance(c, (int, float)) or c != 0 for c in coeffs)
            ):
                raise BundleError("soma_track_77j.json identity_coeffs must all be 0")


def pack_scene_zip(scene_dir: Path, zip_path: Path) -> None:
    """Zip the scene with its files at the archive root, in sorted order."""
    files = _walk_regular_files(scene_dir)
    tmp = zip_path.with_suffix(zip_path.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(scene_dir).as_posix(), _ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(path, "rb") as src, zf.open(info, "w") as dst:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(block)
    os.replace(tmp, zip_path)


def write_usdz(path: Path, entries: list[tuple[str, bytes]]) -> None:
    """Write a USDZ package: uncompressed zip, first entry a USD layer, every
    file's data aligned to 64 bytes (the USDZ spec requirement)."""
    if not entries or not entries[0][0].endswith((".usda", ".usdc", ".usd")):
        raise ValueError("first USDZ entry must be a USD layer")
    with open(path, "wb") as raw, zipfile.ZipFile(raw, "w", zipfile.ZIP_STORED) as zf:
        for name, data in entries:
            info = zipfile.ZipInfo(name, _ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            offset = raw.tell()
            # Local header is 30 bytes + name + extra; pad the extra field so
            # the file data starts on a 64-byte boundary.
            base = offset + 30 + len(name.encode("utf-8")) + 4
            pad = (-base) % 64
            info.extra = struct.pack("<HH", 0x1986, pad) + b"\0" * pad
            zf.writestr(info, data)
