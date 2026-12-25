import io
import zipfile

import numpy as np
import pytest

from turnpro_companion.cli import main
from turnpro_companion.diorama import (build_diorama, build_geometry, patch_from_dem, png_bytes,
                                       synthetic_dem_raster, usdz_alignment_ok, write_usdz)
from turnpro_companion.geotiff import metres_per_degree
from turnpro_companion.physics import Dem


def _track(n=40):
    m_lon, m_lat = metres_per_degree(47.0)
    north = np.linspace(40, -40, n)
    east = 8 * np.sin(north / 10)
    return np.linspace(0, 8, n), 47.0 + north / m_lat, -121.0 + east / m_lon


def test_plinth_is_a_closed_solid():
    patch = patch_from_dem(Dem(synthetic_dem_raster(size_m=60)))
    from turnpro_companion.diorama import downsample
    geom = build_geometry(downsample(patch, 12), scale=0.01)
    pts = np.asarray(geom.plinth.points)
    normals = np.asarray(geom.plinth.face_normals)
    # Four wall directions plus a downward base: a block, not a single-sided sheet.
    dirs = {tuple(np.round(n).astype(int)) for n in normals}
    assert {(0, 0, -1), (0, 0, 1), (-1, 0, 0), (1, 0, 0), (0, -1, 0)} <= dirs
    assert pts[:, 1].min() == pytest.approx(0.0)
    top = np.asarray(geom.terrain.points)
    assert top[:, 1].min() > 0.0  # base thickness below the lowest terrain point
    # Terrain quads face up.
    p = top[np.asarray(geom.terrain.indices).reshape(-1, 4)]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
    assert np.all(n[:, 1] > 0)


def test_usdz_packaging_rules(tmp_path):
    out = write_usdz(tmp_path / "x.usdz", [("a.usda", b"#usda 1.0\n"), ("textures/t.png", png_bytes(np.zeros((3, 5, 3), np.uint8))),
                                          ("b.png", b"x" * 7)])
    assert usdz_alignment_ok(out)
    with zipfile.ZipFile(out) as zf:
        assert zf.infolist()[0].filename == "a.usda"
    with pytest.raises(Exception):
        write_usdz(tmp_path / "y.usdz", [("t.png", b"")])


def test_png_is_decodable():
    PIL = pytest.importorskip("PIL")
    from PIL import Image
    a = (np.arange(4 * 6 * 3) % 255).astype(np.uint8).reshape(4, 6, 3)
    img = Image.open(io.BytesIO(png_bytes(a)))
    assert np.array_equal(np.asarray(img), a)


def test_diorama_pure_python(tmp_path):
    t, lat, lon = _track()
    g_t = np.arange(0, 8, 0.01)
    res = build_diorama(Dem(synthetic_dem_raster()), tmp_path / "d.usdz", track_t=t, track_lat=lat, track_lon=lon,
                        g25_t=g_t, g25=1 + 0.5 * np.abs(np.sin(g_t)), texture_px=64, grid_max=20, use_pxr=False)
    assert res.method == "pure-python" and res.has_track
    assert usdz_alignment_ok(res.path)
    with zipfile.ZipFile(res.path) as zf:
        names = zf.namelist()
        usda = zf.read("diorama.usda").decode()
    assert names[0] == "diorama.usda"
    assert {"textures/terrain_albedo.png", "textures/terrain_normal.png", "textures/track_g25.png"} <= set(names)
    for needle in ('def Mesh "Terrain"', 'def Mesh "Plinth"', 'def Mesh "Track"', "UsdPreviewSurface", 'upAxis = "Y"',
                   "MaterialBindingAPI"):
        assert needle in usda


def test_diorama_opens_in_usd_core(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdValidation

    t, lat, lon = _track()
    for use_pxr in (False, True):
        res = build_diorama(Dem(synthetic_dem_raster()), tmp_path / f"d{use_pxr}.usdz", track_t=t, track_lat=lat,
                            track_lon=lon, texture_px=32, grid_max=16, use_pxr=use_pxr)
        stage = Usd.Stage.Open(str(res.path))
        assert UsdGeom.GetStageUpAxis(stage) == "Y"
        meshes = [p.GetName() for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        assert {"Terrain", "Plinth", "Track"} <= set(meshes)
        ctx = UsdValidation.ValidationContext(UsdValidation.ValidationRegistry().GetOrLoadAllValidators())
        assert [e.GetMessage() for e in ctx.Validate(stage)] == []


def test_diorama_cli_synthetic(tmp_path):
    out = tmp_path / "plinth.usdz"
    assert main(["diorama", "--synthetic-terrain", "--out", str(out), "--texture-px", "32", "--grid-max", "12", "--no-pxr"]) == 0
    assert usdz_alignment_ok(out)
    with pytest.raises(SystemExit):
        main(["diorama", "--out", str(tmp_path / "x.usdz")])


def test_normal_map_holds_only_detail_beyond_the_mesh():
    from turnpro_companion.diorama import bake_terrain_textures, downsample
    patch = patch_from_dem(Dem(synthetic_dem_raster(size_m=80)))
    plane = patch.__class__(patch.east[None, :] * 0.0 + patch.north[:, None] * 0.5, patch.east, patch.north)
    _, n_full = bake_terrain_textures(plane, 32)
    _, n_detail = bake_terrain_textures(plane, 32, mesh_grid=downsample(plane, 8))
    # A plane is carried entirely by the mesh: the detail normal map is flat (+Z, 128/128/255).
    assert np.abs(n_detail[..., :2].astype(int) - 128).max() <= 1
    assert np.abs(n_full[..., :2].astype(int) - 128).max() > 10


def test_track_ribbon_u_runs_with_time():
    from turnpro_companion.diorama import downsample
    patch = downsample(patch_from_dem(Dem(synthetic_dem_raster(size_m=120))), 24)
    north = np.linspace(40, -40, 9)
    en = np.stack([np.zeros_like(north), north], 1)       # evenly spaced in distance
    t = np.linspace(0, 1, 9) ** 2                            # but accelerating in time
    geom = build_geometry(patch, scale=0.01, track_en=en, track_t=t)
    assert geom.track_t_range == pytest.approx((0.0, 1.0))
    us = sorted({round(st[0], 6) for st in geom.track.st})
    assert us == pytest.approx(sorted(set(np.round(t, 6))))
