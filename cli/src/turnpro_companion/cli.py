"""`turnpro-companion` command line."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from . import __version__
from .boxes import (BoxesError, LicenseError, assert_detector_allowed, load_boxes, precheck_boxes_file,
                    run_vision_bridge)
from .bundle import (BundleError, SomaTrack, build_manifest, imu_json, load_imu_input, summarize, validate_scene,
                     write_scene, write_zip, open_scene, read_track)
from .diorama import DioramaError, build_diorama, synthetic_dem_raster
from .geotiff import metres_per_degree
from .physics import (Dem, DemError, correct_slope_pitch, fetch_usgs_3dep, horizontal_headings, load_gps_track,
                      mirror_compare, slope_profile)
from .provenance import Provenance, combine, per_ski_force_state
from .soma_engine import (EngineError, SomaConfig, SyntheticParams, available_backends, module_available,
                          plan_devices, reconstruct, synthetic_imu, weights_report)
from .timeline import FrameTimeline, TimelineError, synthetic_timeline, timeline_from_video
from .turns import detect_turns

EXIT_OK, EXIT_INVALID, EXIT_LICENSE, EXIT_USAGE = 0, 1, 2, 64


def _env_path(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v) if v else None


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def _synthetic_gps(recon, timeline: FrameTimeline, lat0: float, lon0: float, every: int = 3):
    """GPS fixes along the synthetic path: skier +Z = south (downhill), +X (left) = east."""
    root = recon.root_translation_m
    idx = np.arange(0, len(timeline), every)
    m_lon, m_lat = metres_per_degree(lat0)
    east, north = root[idx, 0], 40.0 - root[idx, 2]
    t = np.asarray(timeline.pts_s)[idx]
    return t, lat0 + north / m_lat, lon0 + east / m_lon


_CLIP_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")

def _clip_id_from_name(stem: str) -> str:
    """Video file stem as a clip id: unsafe characters become '_', no leading dot."""
    cid = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).lstrip(".")[:128]
    return cid or "clip"


_SURFACE_LABELS = {
    "synthetic": "synthetic slope; not real terrain",
    "dem_file": "supplied DEM used as the snow surface",
    "usgs_3dep_dem": "USGS 3DEP bare earth used as the snow surface",
    None: "DEM bare earth used as the snow surface",
}


def cmd_reconstruct(args: argparse.Namespace) -> int:
    out = Path(args.out)
    clip_id = args.clip_id or (_clip_id_from_name(Path(args.video).stem) if args.video else "synthetic")
    if not _CLIP_ID.fullmatch(clip_id):
        raise SystemExit(f"clip id {clip_id!r} must match [A-Za-z0-9_-][A-Za-z0-9._-]* (use --clip-id)")
    notes: list[str] = []

    if args.backend == "synthetic":
        frames = max(2, int(round(args.duration_s * args.fps)))
        timeline = synthetic_timeline(frames, fps=args.fps, seed=args.seed, clip_id=clip_id)
        recon = reconstruct("synthetic", timeline, synthetic_params=SyntheticParams(seed=args.seed))
    else:
        if not args.video:
            raise SystemExit("reconstruct --backend gemx needs a video path")
        if not args.boxes and not args.vision_bridge and not os.environ.get("TURNPRO_VISION_BRIDGE"):
            raise SystemExit("GEM-X needs person boxes: pass --boxes FILE or --vision-bridge CMD (no built-in detector)")
        gemx_config = Path(args.gemx_config) if args.gemx_config else _env_path("TURNPRO_GEMX_CONFIG")
        soma_assets = Path(args.soma_assets) if args.soma_assets else _env_path("TURNPRO_SOMA_ASSETS")
        if gemx_config is None or soma_assets is None:
            raise SystemExit("set --gemx-config/--soma-assets (or TURNPRO_GEMX_CONFIG/TURNPRO_SOMA_ASSETS)")
        if args.boxes:
            precheck_boxes_file(Path(args.boxes))
        timeline = timeline_from_video(Path(args.video), clip_id=clip_id)
        boxes = load_boxes(Path(args.boxes), timeline) if args.boxes else run_vision_bridge(Path(args.video), args.vision_bridge, timeline)
        recon = reconstruct("gemx", timeline, video=Path(args.video), boxes=boxes, gemx_config=gemx_config,
                            soma_assets=soma_assets, device=args.device, config=SomaConfig(),
                            start_s=args.start_s, duration_s=args.clip_duration_s)
    if recon.timeline is not None:
        timeline = recon.timeline
    notes.extend(recon.notes)

    # -- terrain ---------------------------------------------------------------
    dem, terrain_source, gps = None, None, None
    synthetic_terrain = bool(args.synthetic_terrain)
    if synthetic_terrain:
        if args.backend != "synthetic":
            raise SystemExit("--synthetic-terrain only pairs with --backend synthetic")
        raster = synthetic_dem_raster()
        dem = Dem(raster)
        gps = _synthetic_gps(recon, timeline, 47.0, -121.0)
        terrain_source = "synthetic"
    else:
        if args.gps:
            gps = load_gps_track(Path(args.gps))
        if args.dem:
            dem = Dem.load(Path(args.dem))
            terrain_source = "dem_file"
        elif args.fetch_usgs and gps is not None:
            cache = Path(args.cache_dir) if args.cache_dir else (_env_path("TURNPRO_CACHE_DIR") or Path(tempfile.gettempdir()))
            cache.mkdir(parents=True, exist_ok=True)
            _, la, lo = gps
            m_lon, m_lat = metres_per_degree(float(np.mean(la)))
            bbox = (float(lo.min()) - 60 / m_lon, float(la.min()) - 60 / m_lat, float(lo.max()) + 60 / m_lon, float(la.max()) + 60 / m_lat)
            fetched = fetch_usgs_3dep(bbox, cache / f"{clip_id}_usgs_3dep.tif")
            if fetched is None:
                notes.append("USGS 3DEP fetch failed; lidar marked unavailable")
            else:
                dem = Dem.load(fetched)
                terrain_source = "usgs_3dep_dem"
        elif args.fetch_usgs:
            notes.append("--fetch-usgs needs --gps; lidar marked unavailable")

    prof = None
    if gps is not None:
        prof = slope_profile(dem, *gps, surface_label=_SURFACE_LABELS.get(terrain_source, _SURFACE_LABELS[None]))
        if synthetic_terrain:
            prof.provenance = combine(prof.provenance, Provenance.SIMULATED)
    elif dem is not None:
        notes.append("DEM given without GPS; cannot place the skier on the terrain")
    lidar_prov = prof.provenance if prof is not None else Provenance.UNAVAILABLE

    joints = recon.joints_global_m
    quats = recon.root_quat_wxyz
    pose_prov = recon.pose_provenance
    slope_info = {"applied": False, "source": None, "mean_pitch_deg": None, "dem_file": None}
    frame_pitch = None
    skip_reason = None
    if args.no_slope_correction:
        skip_reason = "disabled with --no-slope-correction"
    elif recon.backend != "synthetic" and not args.slope_correction:
        # The synthetic body is built on a level floor, so the correction is exact there.
        # Whether GEM-X's gravity-view output needs it has not been checked on a measured slope.
        skip_reason = "off by default for GEM-X until checked on a measured slope; pass --slope-correction to apply"
    if skip_reason and prof is not None:
        notes.append(f"slope correction skipped: {skip_reason}")
        slope_info["skipped_reason"] = skip_reason
        slope_info["source"] = terrain_source
    if prof is not None and lidar_prov != Provenance.UNAVAILABLE and skip_reason is None:
        t_frames = np.asarray(timeline.pts_s)
        ok = np.isfinite(prof.pitch_deg)
        frame_pitch = np.interp(t_frames, prof.t_s[ok], prof.pitch_deg[ok], left=np.nan, right=np.nan)
        heading = horizontal_headings(recon.root_translation_m, timeline)
        joints = correct_slope_pitch(joints, frame_pitch, heading=heading)
        up = np.array([0.0, 1.0, 0.0])
        axis = np.cross(np.tile(up, (len(heading), 1)), heading)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        half = np.radians(np.nan_to_num(frame_pitch)) / 2
        q_pitch = np.concatenate([np.cos(half)[:, None], axis * np.sin(half)[:, None]], axis=1)
        quats = _quat_mul(q_pitch, quats)
        pose_prov = combine(pose_prov, lidar_prov)
        if recon.backend != "synthetic":
            notes.append("slope correction applied to GEM-X output on request; not yet checked on a measured slope")
        slope_info = {"applied": True, "source": terrain_source,
                      "mean_pitch_deg": round(float(np.nanmean(frame_pitch)), 3) if np.isfinite(frame_pitch).any() else None,
                      "dem_file": Path(args.dem).name if args.dem else None}

    root_i = recon.root_index
    track = SomaTrack(
        joint_names=list(recon.joint_names), joints_global_m=joints, root_translation_m=joints[:, root_i].copy(),
        root_quat_wxyz=quats, occlusion=recon.occlusion, provenance=pose_prov.value,
        root_joint=recon.joint_names[root_i], slope_pitch_corrected=bool(slope_info["applied"]),
        soma=recon.soma_config.to_json(), backend=recon.backend,
        occlusion_provenance=recon.occlusion_provenance.value,
    )

    # -- IMU, turns ------------------------------------------------------------
    if args.imu and args.synthetic_imu:
        raise SystemExit("use --imu or --synthetic-imu, not both")
    if args.imu:
        t_imu, g_imu = load_imu_input(Path(args.imu), args.imu_offset_s)
        imu = imu_json(timeline, t_imu, g_imu, Provenance.MEASURED, args.imu_offset_s, source=Path(args.imu).name)
    elif args.synthetic_imu:
        t_imu, g_imu = synthetic_imu(timeline)
        imu = imu_json(timeline, t_imu, g_imu, Provenance.SIMULATED, 0.0, source="synthetic")
    else:
        t_imu = g_imu = None
        imu = imu_json(timeline, None, None, Provenance.UNAVAILABLE)
    turns = detect_turns(timeline, track.root_translation_m, pose_prov)

    provenance = {
        "imu": imu["provenance"],
        "lidar": lidar_prov.value,
        "pose_3d": pose_prov.value,
        "turns": turns["provenance"],
        "coaching": Provenance.UNAVAILABLE.value,
        "per_ski_force": per_ski_force_state().value,
    }

    diorama_tmp = None
    if args.diorama:
        if dem is None or gps is None:
            notes.append("--diorama needs a DEM and GPS (or --synthetic-terrain); skipped")
        else:
            tmpdir = tempfile.mkdtemp(prefix="turnpro-diorama-")
            diorama_tmp = Path(tmpdir) / "diorama.usdz"
            build_diorama(dem, diorama_tmp, track_t=gps[0], track_lat=gps[1], track_lon=gps[2],
                          g25_t=t_imu, g25=g_imu, texture_px=args.texture_px, grid_max=args.grid_max,
                          use_pxr=False if args.no_pxr else None,
                          surface_label=_SURFACE_LABELS.get(terrain_source, _SURFACE_LABELS[None]))

    slope_json = None
    if prof is not None:
        slope_json = {"schema_version": "slope_profile/1.0", "clock": "frame_timeline/1.0", **prof.to_json()}
        slope_json["frame_pitch_deg"] = (None if frame_pitch is None else
                                         [None if not math.isfinite(v) else round(float(v), 4) for v in frame_pitch])
    manifest = build_manifest(
        clip_id=clip_id, timeline=timeline, provenance=provenance,
        video_filename=Path(args.video).name if args.video else None, backend=recon.backend,
        devices=recon.devices.to_json() if recon.devices else None, soma=recon.soma_config.to_json(),
        include_audio=False, slope=slope_info, terrain_plinth=diorama_tmp is not None,
        extra_assets={"slope_profile": "slope_profile.json"} if slope_json else None,
    )
    if notes:
        manifest["notes"] = notes
    write_scene(out, manifest=manifest, timeline=timeline, track=track, imu=imu, turns=turns,
                encoding=args.track_encoding, slope_profile=slope_json, diorama_src=diorama_tmp)
    if diorama_tmp is not None:
        shutil.rmtree(diorama_tmp.parent, ignore_errors=True)
    errors = validate_scene(out)
    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        return EXIT_INVALID
    if args.zip:
        write_zip(out, Path(args.zip))
    print(json.dumps({"scene": out.name, "zip": Path(args.zip).name if args.zip else None, "frames": len(timeline),
                      "turns": len(turns["turns"]), "provenance": provenance, "notes": notes}, indent=2))
    return EXIT_OK


def cmd_diorama(args: argparse.Namespace) -> int:
    gps = load_gps_track(Path(args.gps)) if args.gps else None
    source = None
    if args.synthetic_terrain:
        dem, source = Dem(synthetic_dem_raster()), "synthetic"
    elif args.dem:
        dem, source = Dem.load(Path(args.dem)), "dem_file"
    elif args.fetch_usgs and gps is not None:
        _, la, lo = gps
        m_lon, m_lat = metres_per_degree(float(np.mean(la)))
        bbox = (float(lo.min()) - 60 / m_lon, float(la.min()) - 60 / m_lat, float(lo.max()) + 60 / m_lon, float(la.max()) + 60 / m_lat)
        cache = Path(args.cache_dir) if args.cache_dir else (_env_path("TURNPRO_CACHE_DIR") or Path(tempfile.gettempdir()))
        cache.mkdir(parents=True, exist_ok=True)
        fetched = fetch_usgs_3dep(bbox, cache / "diorama_usgs_3dep.tif")
        if fetched is None:
            print("error: USGS 3DEP fetch failed; supply --dem", file=sys.stderr)
            return EXIT_INVALID
        dem, source = Dem.load(fetched), "usgs_3dep_dem"
    else:
        raise SystemExit("diorama needs --dem, --synthetic-terrain, or --fetch-usgs with --gps")
    g_t = g = None
    if args.imu_g25:
        obj = json.loads(Path(args.imu_g25).read_text())
        if obj.get("t_s"):
            g_t, g = np.asarray(obj["t_s"], float), np.asarray(obj.get("g25", []), float)
    res = build_diorama(dem, Path(args.out), track_t=gps[0] if gps else None, track_lat=gps[1] if gps else None,
                        track_lon=gps[2] if gps else None, g25_t=g_t, g25=g, scale=args.scale, grid_max=args.grid_max,
                        texture_px=args.texture_px, vertical_exaggeration=args.vertical_exaggeration,
                        use_pxr=False if args.no_pxr else None, surface_label=_SURFACE_LABELS[source])
    print(json.dumps(res.to_json(), indent=2))
    return EXIT_OK


def cmd_inspect(args: argparse.Namespace) -> int:
    s = summarize(Path(args.scene))
    if args.json:
        print(json.dumps(s, indent=2))
        return EXIT_OK
    print(f"clip        {s['clip_id']}  ({s['schema_version']})")
    print(f"pipeline    {s['pipeline_version']}")
    print(f"frames      {s['frames']}  timeline={s['timeline_source']}  fps_nominal={s['fps_nominal']}  duration={s['duration_s']}s")
    print("provenance  " + "  ".join(f"{k}={v}" for k, v in s["provenance"].items()))
    sc = s.get("slope_correction") or {}
    print(f"slope       applied={sc.get('applied')} source={sc.get('source')} mean_pitch_deg={sc.get('mean_pitch_deg')}")
    print(f"track       backend={s['track']['backend']} joints={s['track']['joints']}")
    for t in s["turns"]:
        print(f"turn        {t['id']:>3} {t['direction']:<5} {t['start_s']:.3f}s -> {t['apex_s']:.3f}s -> {t['end_s']:.3f}s")
    for name, size in s["files"].items():
        print(f"file        {name}  {size} bytes")
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    errors = validate_scene(Path(args.scene))
    if args.json:
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
    elif errors:
        for e in errors:
            print(f"error: {e}")
    else:
        print(f"{Path(args.scene).name}: valid outboard_scene/1.0")
    return EXIT_OK if not errors else EXIT_INVALID


def cmd_mirror_compare(args: argparse.Namespace) -> int:
    with open_scene(Path(args.scene)) as d:
        manifest = json.loads((d / "manifest.json").read_text())
        assets = manifest["assets"]
        tl = FrameTimeline.load(d / assets["timeline"])
        track = read_track(d / assets["soma_track"])
        turns = {t["id"]: t for t in json.loads((d / assets["turns"]).read_text()).get("turns", [])}
    for tid in (args.strong, args.weak):
        if tid not in turns:
            raise SystemExit(f"turn {tid!r} not in turns.json (have: {', '.join(turns) or 'none'})")
    root_i = track.joint_names.index(track.root_joint) if track.root_joint in track.joint_names else 0
    cmp_ = mirror_compare(tl, track.joints_global_m, track.joint_names, root_i, turns[args.strong], turns[args.weak],
                          pose_provenance=manifest["provenance"]["pose_3d"], samples=args.samples)
    out = cmp_.to_json()
    text = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(text)
        print(json.dumps({k: out[k] for k in ("strong_turn", "weak_turn", "mean_rms_joint_distance_m", "provenance")}, indent=2))
    else:
        print(text)
    return EXIT_OK


def cmd_doctor(args: argparse.Namespace) -> int:
    weights_dir = Path(args.weights_dir) if args.weights_dir else _env_path("TURNPRO_WEIGHTS_DIR")
    report: dict = {
        "turnpro_companion": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "modules": {m: module_available(m) for m in ("numpy", "jsonschema", "torch", "gem", "soma", "warp", "pxr", "onnxruntime")},
        "ffprobe": shutil.which("ffprobe") is not None,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "backends": available_backends(),
    }
    try:
        report["devices"] = plan_devices("auto").to_json()
    except EngineError as exc:
        report["devices"] = {"error": str(exc)}
    report["weights"] = weights_report(weights_dir)
    problems = []
    for var in ("TURNPRO_GEMX_CONFIG",):
        p = _env_path(var)
        if p is not None:
            try:
                assert_detector_allowed(p)
                text = p.read_text() if p.is_file() else ""
                if "humanart" in text.lower().replace("_", "").replace("-", ""):
                    report.setdefault("notes", []).append(
                        f"{var} names the stock Human-Art detector; reconstruct replaces it with --boxes and never loads it")
            except LicenseError as exc:
                problems.append(str(exc))
    if report["weights"]["forbidden"]:
        problems.append("non-commercial weights present: " + ", ".join(sorted(report["weights"]["forbidden"])))
    report["license_problems"] = problems
    report["licenses"] = {
        "allowed": ["nvidia/GEM-X (NVIDIA Open Model License)", "nvidia/SOMA-X v0.3.3 (Apache-2.0)", "USGS 3DEP (public domain)"],
        "refused": ["Human-Art detectors (non-commercial)", "SMPL / SMPL-X / MANO identity backends (non-commercial)"],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"turnpro-companion {report['turnpro_companion']}  python {report['python']}  {report['platform']}")
        for m, ok in report["modules"].items():
            print(f"  module {m:<12} {'ok' if ok else 'missing'}")
        print(f"  ffprobe {'ok' if report['ffprobe'] else 'missing'}   ffmpeg {'ok' if report['ffmpeg'] else 'missing'}")
        print(f"  backends {report['backends']}   devices {report['devices']}")
        w = report["weights"]
        print(f"  weights dir set: {w['weights_dir_set']}")
        for repo, files in w["missing"].items():
            if files:
                print(f"  missing from {repo}: {', '.join(files)}")
        for n in report.get("notes", []):
            print(f"  note: {n}")
        for p in problems:
            print(f"  LICENSE PROBLEM: {p}")
    return EXIT_LICENSE if problems else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="turnpro-companion", description="TurnPro outboard 3D ski analysis.")
    p.add_argument("--version", action="version", version=f"turnpro-companion {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("reconstruct", help="video (+ IMU, GPS, LiDAR) -> outboard_scene/1.0 bundle")
    r.add_argument("video", nargs="?", help="ski clip (.mov/.mp4); omit with --backend synthetic")
    r.add_argument("--out", required=True, help="output bundle directory")
    r.add_argument("--zip", help="also write the bundle as this .zip")
    r.add_argument("--clip-id")
    r.add_argument("--backend", choices=("gemx", "synthetic"), default="gemx")
    r.add_argument("--boxes", help="boxes/1.0, Apple Vision JSON, or CaptureBundle sidecar with person_boxes")
    r.add_argument("--vision-bridge", help="command that prints Apple Vision JSON for a video (macOS)")
    r.add_argument("--gemx-config", help="GEM-X body_video_native77 config (or TURNPRO_GEMX_CONFIG)")
    r.add_argument("--soma-assets", help="SOMA v0.3.3 asset directory (or TURNPRO_SOMA_ASSETS)")
    r.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    r.add_argument("--start-s", type=float, default=0.0)
    r.add_argument("--clip-duration-s", type=float, help="seconds of video to analyse (GEM-X limit 60)")
    r.add_argument("--imu", help="IMU JSON on the clip clock (t_s + g25, or t_s + ax/ay/az in g)")
    r.add_argument("--imu-offset-s", type=float, default=0.0, help="added to IMU t_s to reach the clip clock")
    r.add_argument("--synthetic-imu", action="store_true", help="simulated g25 (marked simulated)")
    r.add_argument("--gps", help="GPS JSON on the clip clock: t_s, lat, lon")
    r.add_argument("--dem", help="GeoTIFF elevation tile (USGS 3DEP 1 m recommended)")
    r.add_argument("--fetch-usgs", action="store_true", help="download a 3DEP tile around --gps when --dem is absent")
    r.add_argument("--cache-dir", help="where fetched DEM tiles go (or TURNPRO_CACHE_DIR)")
    r.add_argument("--synthetic-terrain", action="store_true", help="synthetic slope + GPS for the synthetic backend")
    sc = r.add_mutually_exclusive_group()
    sc.add_argument("--slope-correction", action="store_true",
                    help="rotate GEM-X output by the DEM slope pitch (unverified; synthetic always applies it)")
    sc.add_argument("--no-slope-correction", action="store_true",
                    help="keep the engine's body frame; record slope pitch without rotating the body")
    r.add_argument("--diorama", action="store_true", help="add a terrain relief plinth .usdz to the bundle")
    r.add_argument("--texture-px", type=int, default=1024)
    r.add_argument("--grid-max", type=int, default=128)
    r.add_argument("--no-pxr", action="store_true", help="always use the pure-Python USDZ writer")
    r.add_argument("--track-encoding", choices=("json", "bin"), default="json")
    r.add_argument("--duration-s", type=float, default=6.4, help="synthetic clip length")
    r.add_argument("--fps", type=float, default=30.0, help="synthetic nominal frame rate (timeline is still variable)")
    r.add_argument("--seed", type=int, default=7)
    r.set_defaults(func=cmd_reconstruct)

    d = sub.add_parser("diorama", help="solid LiDAR relief plinth .usdz")
    d.add_argument("--out", required=True, help="output .usdz path")
    d.add_argument("--dem")
    d.add_argument("--gps", help="GPS JSON (t_s, lat, lon): crops the terrain and draws the track ribbon")
    d.add_argument("--imu-g25", help="imu_g25.json (or IMU input with t_s + g25) to colour the track")
    d.add_argument("--fetch-usgs", action="store_true")
    d.add_argument("--cache-dir")
    d.add_argument("--synthetic-terrain", action="store_true")
    d.add_argument("--scale", type=float, default=0.01, help="model scale (0.01 = 1:100)")
    d.add_argument("--grid-max", type=int, default=128)
    d.add_argument("--texture-px", type=int, default=1024)
    d.add_argument("--vertical-exaggeration", type=float, default=1.0)
    d.add_argument("--no-pxr", action="store_true")
    d.set_defaults(func=cmd_diorama)

    i = sub.add_parser("inspect", help="summarise a bundle directory or .zip")
    i.add_argument("scene")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_inspect)

    v = sub.add_parser("validate-scene", help="check a bundle against outboard_scene/1.0")
    v.add_argument("scene")
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_validate)

    m = sub.add_parser("mirror-compare", help="mirror the strong turn onto the weak side, locked by turn phase")
    m.add_argument("scene")
    m.add_argument("--strong", required=True, help="turn id, e.g. T2")
    m.add_argument("--weak", required=True, help="turn id of the opposite direction, e.g. T3")
    m.add_argument("--samples", type=int, default=50)
    m.add_argument("--out", help="write the full comparison JSON here")
    m.set_defaults(func=cmd_mirror_compare)

    dr = sub.add_parser("doctor", help="check devices, GEM-X/SOMA availability, weights and licenses")
    dr.add_argument("--weights-dir", help="(or TURNPRO_WEIGHTS_DIR)")
    dr.add_argument("--json", action="store_true")
    dr.set_defaults(func=cmd_doctor)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except LicenseError as exc:
        print(f"license error: {exc}", file=sys.stderr)
        return EXIT_LICENSE
    except (BundleError, BoxesError, DemError, DioramaError, EngineError, TimelineError, ValueError, KeyError,
            IndexError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
