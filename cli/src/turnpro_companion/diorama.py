"""Solid terrain relief plinth exported as `.usdz` for Quick Look / AR.

The terrain is extruded into a closed block: a textured relief top, matte
dark-slate side walls and a flat base. A single-sided height field renders like
a sheet of paper in Quick Look, so this module never writes one.

`UsdPreviewSurface` ignores procedural shading, so the hillshade, 5 m / 1 m
contours and the `g25` track colours are baked into PNG textures. With
`usd-core` installed the package is assembled by `UsdUtils`; otherwise this
module writes the USDA layer and packs a spec-conformant USDZ (stored, 64-byte
aligned) itself. Both paths produce the same scene.

Scene frame: metres, +Y up, +X east, +Z south, scaled by `scale` (1:100 by
default for a tabletop model).
"""

from __future__ import annotations

import io
import math
import struct
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .geotiff import Raster, latlon_to_utm, metres_per_degree, utm_zone_from_epsg
from .physics import Dem

SLATE = (0.16, 0.18, 0.20)


class DioramaError(ValueError):
    pass


# -- PNG ----------------------------------------------------------------------------

def png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array as an 8-bit RGB PNG."""
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise DioramaError("png_bytes needs an (H, W, 3) uint8 array")
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


# -- terrain patch --------------------------------------------------------------------

@dataclass
class TerrainPatch:
    """Elevation grid in local metres: rows run north to south, columns west to east."""
    z: np.ndarray        # (R, C) metres, no NaN
    east: np.ndarray     # (C,) metres from the patch origin
    north: np.ndarray    # (R,) metres from the patch origin (decreasing with row)
    lat0: float | None = None
    lon0: float | None = None
    raster: Raster | None = None

    @property
    def cell_e(self) -> float:
        return float(abs(self.east[1] - self.east[0])) if len(self.east) > 1 else 1.0

    @property
    def cell_n(self) -> float:
        return float(abs(self.north[1] - self.north[0])) if len(self.north) > 1 else 1.0


def patch_from_dem(dem: Dem, bbox_lonlat: tuple[float, float, float, float] | None = None) -> TerrainPatch:
    r = dem.raster
    rows, cols = r.z.shape
    if bbox_lonlat is None:
        c0, c1, r0, r1 = 0, cols, 0, rows
    else:
        min_lon, min_lat, max_lon, max_lat = bbox_lonlat
        if r.model_type == "geographic":
            xs, ys = [min_lon, max_lon], [min_lat, max_lat]
        else:
            zone = utm_zone_from_epsg(r.epsg)
            if zone is None:
                raise DioramaError(f"cannot crop projected DEM with EPSG {r.epsg}")
            corners = [latlon_to_utm(la, lo, *zone) for la in (min_lat, max_lat) for lo in (min_lon, max_lon)]
            xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        c0 = max(0, int(math.floor((min(xs) - r.x0) / r.dx)))
        c1 = min(cols, int(math.ceil((max(xs) - r.x0) / r.dx)) + 1)
        r0 = max(0, int(math.floor((r.y0 - max(ys)) / r.dy)))
        r1 = min(rows, int(math.ceil((r.y0 - min(ys)) / r.dy)) + 1)
    if c1 - c0 < 3 or r1 - r0 < 3:
        raise DioramaError("terrain crop is smaller than 3x3 cells; the track may not overlap the DEM")
    z = r.z[r0:r1, c0:c1].astype(float)
    nan_frac = float(np.isnan(z).mean())
    if nan_frac > 0.2:
        raise DioramaError(f"{nan_frac:.0%} of the terrain crop is nodata")
    if nan_frac:
        z = np.where(np.isnan(z), np.nanmin(z), z)
    xs_c = r.x0 + np.arange(c0, c1) * r.dx
    ys_c = r.y0 - np.arange(r0, r1) * r.dy
    if r.model_type == "geographic":
        lat0, lon0 = float(ys_c.mean()), float(xs_c.mean())
        m_lon, m_lat = metres_per_degree(lat0)
        east, north = (xs_c - lon0) * m_lon, (ys_c - lat0) * m_lat
    else:
        lat0 = lon0 = None
        east, north = xs_c - xs_c.mean(), ys_c - ys_c.mean()
    return TerrainPatch(z=z, east=east, north=north, lat0=lat0, lon0=lon0, raster=r)


def downsample(patch: TerrainPatch, grid_max: int) -> TerrainPatch:
    rows, cols = patch.z.shape
    step = max(1, int(math.ceil(max(rows, cols) / grid_max)))
    ri = np.unique(np.r_[np.arange(0, rows, step), rows - 1])
    ci = np.unique(np.r_[np.arange(0, cols, step), cols - 1])
    return TerrainPatch(patch.z[np.ix_(ri, ci)], patch.east[ci], patch.north[ri], patch.lat0, patch.lon0, patch.raster)


def hillshade(z: np.ndarray, cell_e: float, cell_n: float, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    dz_dn, dz_de = np.gradient(z, cell_n, cell_e)
    dz_dn = -dz_dn  # rows run north to south
    slope = np.arctan(np.hypot(dz_de, dz_dn))
    aspect = np.arctan2(-dz_de, -dz_dn)  # direction the slope faces, from north, clockwise
    az, alt = math.radians(azimuth_deg), math.radians(altitude_deg)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(shade, 0.0, 1.0)


def _resize_nearest(a: np.ndarray, h: int, w: int) -> np.ndarray:
    ri = np.minimum((np.arange(h) * a.shape[0] / h).astype(int), a.shape[0] - 1)
    ci = np.minimum((np.arange(w) * a.shape[1] / w).astype(int), a.shape[1] - 1)
    return a[np.ix_(ri, ci)]


def _contour_mask(z: np.ndarray, interval: float) -> np.ndarray:
    band = np.floor(z / interval)
    m = np.zeros(z.shape, bool)
    m[:, 1:] |= band[:, 1:] != band[:, :-1]
    m[1:, :] |= band[1:, :] != band[:-1, :]
    return m


def _coarse_on_fine(fine: TerrainPatch, coarse: TerrainPatch) -> np.ndarray:
    """Bilinear surface of the coarse mesh grid, evaluated at the fine grid's cells."""
    cols = np.stack([np.interp(fine.east, coarse.east, row) for row in coarse.z])     # (Rc, Cf)
    # north decreases with row; np.interp needs increasing x.
    return np.stack([np.interp(-fine.north, -coarse.north, cols[:, c]) for c in range(cols.shape[1])], axis=1)


def bake_terrain_textures(patch: TerrainPatch, texture_px: int,
                          mesh_grid: TerrainPatch | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(albedo, normal map) as uint8 RGB arrays, north at the top of the image.

    The mesh vertex normals already carry the shape of `mesh_grid`; the normal map holds
    only the detail the mesh cannot (full heightfield minus the mesh surface), so the
    slope is not applied twice.
    """
    rows, cols = patch.z.shape
    aspect = (patch.cell_e * cols) / max(patch.cell_n * rows, 1e-9)
    w = int(texture_px if aspect >= 1 else max(8, round(texture_px * aspect)))
    h = int(texture_px if aspect < 1 else max(8, round(texture_px / aspect)))
    z = _resize_nearest(patch.z, h, w)
    ce, cn = patch.cell_e * cols / w, patch.cell_n * rows / h
    shade = hillshade(z, ce, cn)
    snow = np.array([0.93, 0.95, 0.98])
    albedo = (0.55 + 0.45 * shade)[..., None] * snow
    minor, major = _contour_mask(z, 1.0), _contour_mask(z, 5.0)
    albedo[minor] = albedo[minor] * 0.82
    albedo[major] = np.array(SLATE) * 1.6
    detail = patch.z - _coarse_on_fine(patch, mesh_grid) if mesh_grid is not None else patch.z
    dz_dn, dz_de = np.gradient(_resize_nearest(detail, h, w), cn, ce)
    dz_dn = -dz_dn
    n = np.stack([-dz_de, -dz_dn, np.ones_like(z)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    to8 = lambda a: np.clip(np.round(a * 255), 0, 255).astype(np.uint8)  # noqa: E731
    return to8(albedo), to8((n + 1.0) / 2.0)


def g25_strip(values: np.ndarray, width: int = 512, height: int = 4) -> np.ndarray:
    """Colour ramp along the track: light load cool blue, heavy load warm orange.

    `values` must already be sampled uniformly in time across the ribbon; texel u is
    time, matching the ribbon's u coordinate. NaN (no IMU at that moment) is neutral
    grey so missing data never reads as a load.
    """
    v = np.asarray(values, float)
    xs = np.linspace(0, len(v) - 1, width) if len(v) > 1 else np.zeros(width)
    sampled = np.interp(xs, np.arange(len(v)), v) if len(v) else np.full(width, np.nan)
    finite = np.isfinite(sampled)
    lo, hi = (np.nanmin(sampled), np.nanmax(sampled)) if finite.any() else (0.0, 1.0)
    t = np.clip((sampled - lo) / max(hi - lo, 1e-6), 0, 1)
    cool, warm = np.array([0.15, 0.45, 0.85]), np.array([0.98, 0.55, 0.10])
    rgb = cool[None] * (1 - t[:, None]) + warm[None] * t[:, None]
    rgb[~finite] = (0.6, 0.6, 0.6)
    img = np.tile(rgb[None], (height, 1, 1))
    return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)


# -- meshes ---------------------------------------------------------------------------

@dataclass
class Mesh:
    points: list[tuple[float, float, float]] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    face_normals: list[tuple[float, float, float]] = field(default_factory=list)
    st: list[tuple[float, float]] | None = None
    vertex_normals: list[tuple[float, float, float]] | None = None

    def add_quad(self, a: Sequence[float], b: Sequence[float], c: Sequence[float], d: Sequence[float],
                 outward: Sequence[float]) -> None:
        """Append a quad wound counter-clockwise when seen from `outward`."""
        pa, pb, pc, pd = (np.asarray(p, float) for p in (a, b, c, d))
        n = np.cross(pb - pa, pd - pa)
        if np.dot(n, outward) < 0:
            pb, pd = pd, pb
            n = -n
        nn = np.linalg.norm(n)
        base = len(self.points)
        self.points += [tuple(map(float, p)) for p in (pa, pb, pc, pd)]
        self.counts.append(4)
        self.indices += [base, base + 1, base + 2, base + 3]
        self.face_normals.append(tuple(map(float, n / nn)) if nn > 0 else tuple(map(float, outward)))

    def extent(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        p = np.asarray(self.points)
        return tuple(p.min(0)), tuple(p.max(0))


@dataclass
class PlinthGeometry:
    terrain: Mesh
    plinth: Mesh
    track: Mesh | None
    size_m: tuple[float, float, float]
    track_t_range: tuple[float, float] | None = None   # time at ribbon u=0 and u=1


def build_geometry(patch: TerrainPatch, *, scale: float, base_thickness_m: float | None = None,
                   vertical_exaggeration: float = 1.0, track_en: np.ndarray | None = None,
                   track_t: np.ndarray | None = None,
                   track_width_m: float = 3.0, track_lift_m: float = 0.4) -> PlinthGeometry:
    z = patch.z
    rows, cols = z.shape
    zmin = float(z.min())
    relief = float(z.max() - zmin)
    base = base_thickness_m if base_thickness_m is not None else max(5.0, 0.12 * max(relief, 1.0))
    y = ((z - zmin) * vertical_exaggeration + base) * scale
    X = patch.east * scale
    Z = -patch.north * scale

    terrain = Mesh(st=[], vertex_normals=[])
    for r in range(rows):
        for c in range(cols):
            terrain.points.append((float(X[c]), float(y[r, c]), float(Z[r])))
            terrain.st.append((c / (cols - 1), 1.0 - r / (rows - 1)))
    dy_dr, dy_dc = np.gradient(y, (Z[-1] - Z[0]) / (rows - 1), (X[-1] - X[0]) / (cols - 1))
    vn = np.stack([-dy_dc, np.ones_like(y), -dy_dr], axis=-1)
    vn /= np.linalg.norm(vn, axis=-1, keepdims=True)
    terrain.vertex_normals = [tuple(map(float, v)) for v in vn.reshape(-1, 3)]
    for r in range(rows - 1):
        for c in range(cols - 1):
            i00, i01 = r * cols + c, r * cols + c + 1
            i10, i11 = (r + 1) * cols + c, (r + 1) * cols + c + 1
            # Rows run toward +Z (south), columns toward +X: this order faces +Y.
            terrain.counts.append(4)
            terrain.indices += [i00, i10, i11, i01]
            terrain.face_normals.append((0.0, 1.0, 0.0))

    plinth = Mesh()
    def wall(edge_pts: list[tuple[float, float, float]], outward: tuple[float, float, float]) -> None:
        for a, b in zip(edge_pts, edge_pts[1:]):
            plinth.add_quad(a, b, (b[0], 0.0, b[2]), (a[0], 0.0, a[2]), outward)
    north_edge = [(float(X[c]), float(y[0, c]), float(Z[0])) for c in range(cols)]
    south_edge = [(float(X[c]), float(y[-1, c]), float(Z[-1])) for c in range(cols)]
    west_edge = [(float(X[0]), float(y[r, 0]), float(Z[r])) for r in range(rows)]
    east_edge = [(float(X[-1]), float(y[r, -1]), float(Z[r])) for r in range(rows)]
    wall(north_edge, (0.0, 0.0, -1.0))
    wall(south_edge, (0.0, 0.0, 1.0))
    wall(west_edge, (-1.0, 0.0, 0.0))
    wall(east_edge, (1.0, 0.0, 0.0))
    x0, x1, z0, z1 = float(X[0]), float(X[-1]), float(Z[0]), float(Z[-1])
    plinth.add_quad((x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1), (0.0, -1.0, 0.0))

    track, t_range = None, None
    if track_en is not None and len(track_en) >= 2:
        res = _ribbon(patch, track_en, track_t, y, X, Z, scale, track_width_m, track_lift_m)
        if res is not None:
            track, t_range = res
    size = (abs(x1 - x0), float(y.max()), abs(z1 - z0))
    return PlinthGeometry(terrain, plinth, track, size, t_range)


def _surface_y(patch: TerrainPatch, y: np.ndarray, e: float, n: float) -> float:
    ci = np.interp(e, patch.east, np.arange(len(patch.east)))
    ri = np.interp(-n, -patch.north, np.arange(len(patch.north)))
    c0, r0 = int(min(ci, len(patch.east) - 2)), int(min(ri, len(patch.north) - 2))
    fc, fr = ci - c0, ri - r0
    return float(y[r0, c0] * (1 - fc) * (1 - fr) + y[r0, c0 + 1] * fc * (1 - fr)
                 + y[r0 + 1, c0] * (1 - fc) * fr + y[r0 + 1, c0 + 1] * fc * fr)


def _ribbon(patch, track_en, track_t, y, X, Z, scale, width_m, lift_m) -> tuple[Mesh, tuple[float, float] | None] | None:
    """Track ribbon; u runs with time when `track_t` is given, else with distance."""
    en = np.asarray(track_en, float)
    t = None if track_t is None else np.asarray(track_t, float)
    if t is not None and len(t) != len(en):
        raise DioramaError("track_t and the track positions differ in length")
    inside = (en[:, 0] >= patch.east.min()) & (en[:, 0] <= patch.east.max()) \
        & (en[:, 1] >= patch.north.min()) & (en[:, 1] <= patch.north.max())
    en = en[inside]
    t = None if t is None else t[inside]
    if len(en) < 2:
        return None
    seg = np.diff(en, axis=0)
    keep = np.r_[True, np.hypot(seg[:, 0], seg[:, 1]) > 1e-3]
    en = en[keep]
    t = None if t is None else t[keep]
    if len(en) < 2:
        return None
    d = np.gradient(en, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    side = np.stack([d[:, 1], -d[:, 0]], axis=1)  # right of travel, east/north
    t_range = None
    if t is not None and t[-1] > t[0]:
        u = (t - t[0]) / (t[-1] - t[0])
        t_range = (float(t[0]), float(t[-1]))
    else:
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(en, axis=0).T))]
        u = cum / cum[-1] if cum[-1] > 0 else np.linspace(0, 1, len(en))
    m = Mesh(st=[])
    half = width_m / 2
    for i in range(len(en) - 1):
        quad, uv = [], []
        for k, sgn in ((i, -1), (i, 1), (i + 1, 1), (i + 1, -1)):
            e, n = en[k] + sgn * half * side[k]
            yy = _surface_y(patch, y, float(np.clip(e, patch.east.min(), patch.east.max())),
                            float(np.clip(n, patch.north.min(), patch.north.max()))) + lift_m * scale
            quad.append((float(e * scale), yy, float(-n * scale)))
            uv.append((float(u[k]), 0.0 if sgn < 0 else 1.0))
        before = len(m.points)
        m.add_quad(*quad, outward=(0.0, 1.0, 0.0))
        added = m.points[before:]
        # add_quad may swap b/d; keep st aligned with the stored point order.
        lookup = {q: t for q, t in zip(quad, uv)}
        m.st += [lookup[p] for p in added]
    return m, t_range


# -- USDA -------------------------------------------------------------------------------

def _f(v: float) -> str:
    s = f"{v:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _tuples(vals: Sequence[Sequence[float]]) -> str:
    return "[" + ", ".join("(" + ", ".join(_f(x) for x in t) + ")" for t in vals) + "]"


def _ints(vals: Sequence[int]) -> str:
    return "[" + ", ".join(str(int(v)) for v in vals) + "]"


def _mesh_usda(name: str, mesh: Mesh, material: str, indent: str = "    ") -> str:
    lo, hi = mesh.extent()
    lines = [
        f'{indent}def Mesh "{name}" (',
        f'{indent}    prepend apiSchemas = ["MaterialBindingAPI"]',
        f"{indent})",
        f"{indent}{{",
        f"{indent}    float3[] extent = {_tuples([lo, hi])}",
        f"{indent}    int[] faceVertexCounts = {_ints(mesh.counts)}",
        f"{indent}    int[] faceVertexIndices = {_ints(mesh.indices)}",
        f"{indent}    point3f[] points = {_tuples(mesh.points)}",
    ]
    if mesh.vertex_normals:
        lines += [f"{indent}    normal3f[] normals = {_tuples(mesh.vertex_normals)} (",
                  f'{indent}        interpolation = "vertex"', f"{indent}    )"]
    else:
        lines += [f"{indent}    normal3f[] normals = {_tuples(mesh.face_normals)} (",
                  f'{indent}        interpolation = "uniform"', f"{indent}    )"]
    if mesh.st:
        lines += [f"{indent}    texCoord2f[] primvars:st = {_tuples(mesh.st)} (",
                  f'{indent}        interpolation = "vertex"', f"{indent}    )"]
    lines += [
        f'{indent}    uniform token subdivisionScheme = "none"',
        f"{indent}    uniform bool doubleSided = 0",
        f"{indent}    rel material:binding = </Diorama/Materials/{material}>",
        f"{indent}}}",
    ]
    return "\n".join(lines)


def _textured_material(name: str, albedo: str, normal: str | None, roughness: float) -> str:
    p = f"/Diorama/Materials/{name}"
    lines = [
        f'        def Material "{name}"',
        "        {",
        f"            token outputs:surface.connect = <{p}/Surface.outputs:surface>",
        '            def Shader "Surface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        f"                color3f inputs:diffuseColor.connect = <{p}/AlbedoTex.outputs:rgb>",
    ]
    if normal:
        lines.append(f"                normal3f inputs:normal.connect = <{p}/NormalTex.outputs:rgb>")
    lines += [
        f"                float inputs:roughness = {_f(roughness)}",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        '            def Shader "Primvar"',
        "            {",
        '                uniform token info:id = "UsdPrimvarReader_float2"',
        '                string inputs:varname = "st"',
        "                float2 outputs:result",
        "            }",
    ]

    def texture(shader: str, path: str, colorspace: str, extra: list[str]) -> list[str]:
        return [
            f'            def Shader "{shader}"',
            "            {",
            '                uniform token info:id = "UsdUVTexture"',
            f"                asset inputs:file = @{path}@",
            f"                float2 inputs:st.connect = <{p}/Primvar.outputs:result>",
            f'                token inputs:sourceColorSpace = "{colorspace}"',
            *extra,
            '                token inputs:wrapS = "clamp"',
            '                token inputs:wrapT = "clamp"',
            "                float3 outputs:rgb",
            "            }",
        ]

    lines += texture("AlbedoTex", albedo, "sRGB", [])
    if normal:
        lines += texture("NormalTex", normal, "raw",
                         ["                float4 inputs:scale = (2, 2, 2, 1)", "                float4 inputs:bias = (-1, -1, -1, 0)"])
    lines.append("        }")
    return "\n".join(lines)


def scene_usda(geom: PlinthGeometry, *, has_track: bool, doc: str) -> str:
    parts = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Diorama"',
        "    metersPerUnit = 1",
        '    upAxis = "Y"',
        f'    doc = "{doc}"',
        ")",
        "",
        'def Xform "Diorama" (',
        '    kind = "component"',
        ")",
        "{",
        _mesh_usda("Terrain", geom.terrain, "TerrainMat"),
        _mesh_usda("Plinth", geom.plinth, "SlateMat"),
    ]
    if has_track and geom.track is not None:
        parts.append(_mesh_usda("Track", geom.track, "TrackMat"))
    parts += [
        '    def Scope "Materials"',
        "    {",
        _textured_material("TerrainMat", "textures/terrain_albedo.png", "textures/terrain_normal.png", 0.95),
        f"""        def Material "SlateMat"
        {{
            token outputs:surface.connect = </Diorama/Materials/SlateMat/Surface.outputs:surface>

            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({_f(SLATE[0])}, {_f(SLATE[1])}, {_f(SLATE[2])})
                float inputs:roughness = 0.9
                float inputs:metallic = 0
                token outputs:surface
            }}
        }}""",
    ]
    if has_track and geom.track is not None:
        parts.append(_textured_material("TrackMat", "textures/track_g25.png", None, 0.6))
    parts += ["    }", "}", ""]
    return "\n".join(parts)


# -- USDZ packaging -----------------------------------------------------------------------

def write_usdz(path: Path, files: list[tuple[str, bytes]]) -> Path:
    """Write an uncompressed zip whose file data all start on 64-byte boundaries.

    The first entry must be the root USD layer (USDZ spec).
    """
    if not files or not files[0][0].endswith((".usda", ".usdc", ".usd")):
        raise DioramaError("the first USDZ entry must be a USD layer")
    with open(path, "wb") as fh, zipfile.ZipFile(fh, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in files:
            offset = fh.tell()
            base = offset + 30 + len(name.encode())
            pad = (-base) % 64
            if 0 < pad < 4:
                pad += 64
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            if pad:
                info.extra = struct.pack("<HH", 0x1986, pad - 4) + b"\x00" * (pad - 4)
            zf.writestr(info, data)
    return Path(path)


def usdz_alignment_ok(path: Path) -> bool:
    """True when every member's data starts on a 64-byte boundary and is stored."""
    raw = Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for info in zf.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                return False
            ho = info.header_offset
            n_len, x_len = struct.unpack_from("<HH", raw, ho + 26)
            if (ho + 30 + n_len + x_len) % 64:
                return False
    return True


def _pxr_available() -> bool:
    try:
        from pxr import UsdUtils  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class DioramaResult:
    path: Path
    method: str
    grid: tuple[int, int]
    size_m: tuple[float, float, float]
    has_track: bool

    def to_json(self) -> dict:
        return {"path": self.path.name, "method": self.method, "grid": list(self.grid),
                "size_m": [round(v, 4) for v in self.size_m], "has_track": self.has_track}


def build_diorama(dem: Dem, out_path: Path, *, track_t: np.ndarray | None = None, track_lat: np.ndarray | None = None,
                  track_lon: np.ndarray | None = None, g25_t: np.ndarray | None = None, g25: np.ndarray | None = None,
                  margin_m: float = 30.0, scale: float = 0.01, grid_max: int = 128, texture_px: int = 1024,
                  vertical_exaggeration: float = 1.0, use_pxr: bool | None = None,
                  surface_label: str = "DEM bare earth (estimated snow surface)") -> DioramaResult:
    if not 0 < scale <= 1:
        raise DioramaError("scale must be in (0, 1]")
    if grid_max < 4 or texture_px < 16:
        raise DioramaError("grid_max must be >= 4 and texture_px >= 16")
    bbox = None
    if track_lat is not None and track_lon is not None and len(track_lat):
        m_lon, m_lat = metres_per_degree(float(np.mean(track_lat)))
        bbox = (float(np.min(track_lon)) - margin_m / m_lon, float(np.min(track_lat)) - margin_m / m_lat,
                float(np.max(track_lon)) + margin_m / m_lon, float(np.max(track_lat)) + margin_m / m_lat)
    full = patch_from_dem(dem, bbox)
    patch = downsample(full, grid_max)
    albedo, normal = bake_terrain_textures(full, texture_px, mesh_grid=patch)

    track_en = None
    strip = None
    if bbox is not None:
        r = dem.raster
        if r.model_type == "geographic":
            m_lon, m_lat = metres_per_degree(full.lat0)
            track_en = np.stack([(np.asarray(track_lon) - full.lon0) * m_lon, (np.asarray(track_lat) - full.lat0) * m_lat], 1)
        else:
            zone = utm_zone_from_epsg(r.epsg)
            utm = np.array([latlon_to_utm(la, lo, *zone) for la, lo in zip(track_lat, track_lon)])
            track_en = utm - np.asarray(_projected_crop_mean(dem, bbox))[None]
    geom = build_geometry(patch, scale=scale, vertical_exaggeration=vertical_exaggeration, track_en=track_en,
                          track_t=None if track_t is None else np.asarray(track_t, float))
    has_track = geom.track is not None
    if has_track:
        width = 512
        g_strip = np.full(width, np.nan)
        if geom.track_t_range is not None and g25_t is not None and g25 is not None and len(g25_t) > 1:
            t_uniform = np.linspace(*geom.track_t_range, width)
            g_strip = np.interp(t_uniform, np.asarray(g25_t, float), np.asarray(g25, float), left=np.nan, right=np.nan)
        strip = g25_strip(g_strip, width=width)
    usda = scene_usda(geom, has_track=has_track,
                      doc=f"TurnPro terrain relief plinth. Elevation: {surface_label}.")
    files = [("diorama.usda", usda.encode()), ("textures/terrain_albedo.png", png_bytes(albedo)),
             ("textures/terrain_normal.png", png_bytes(normal))]
    if has_track and strip is not None:
        files.append(("textures/track_g25.png", png_bytes(strip)))
    out_path = Path(out_path)
    want_pxr = _pxr_available() if use_pxr is None else use_pxr
    method = "pure-python"
    if want_pxr:
        if not _pxr_available():
            raise DioramaError("usd-core (pxr) requested but not installed")
        from pxr import UsdUtils  # type: ignore

        with tempfile.TemporaryDirectory(prefix="turnpro-usd-") as tmp:
            for name, data in files:
                p = Path(tmp) / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            if not UsdUtils.CreateNewUsdzPackage(str(Path(tmp) / "diorama.usda"), str(out_path)):
                raise DioramaError("UsdUtils.CreateNewUsdzPackage failed")
        method = "usd-core"
    else:
        write_usdz(out_path, files)
    return DioramaResult(out_path, method, patch.z.shape, geom.size_m, has_track)


def _projected_crop_mean(dem: Dem, bbox) -> tuple[float, float]:
    """Projected (x, y) of the crop centre used as the local origin by patch_from_dem."""
    r = dem.raster
    rows, cols = r.z.shape
    zone = utm_zone_from_epsg(r.epsg)
    min_lon, min_lat, max_lon, max_lat = bbox
    corners = [latlon_to_utm(la, lo, *zone) for la in (min_lat, max_lat) for lo in (min_lon, max_lon)]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    c0 = max(0, int(math.floor((min(xs) - r.x0) / r.dx)))
    c1 = min(cols, int(math.ceil((max(xs) - r.x0) / r.dx)) + 1)
    r0 = max(0, int(math.floor((r.y0 - max(ys)) / r.dy)))
    r1 = min(rows, int(math.ceil((r.y0 - min(ys)) / r.dy)) + 1)
    return (float((r.x0 + np.arange(c0, c1) * r.dx).mean()), float((r.y0 - np.arange(r0, r1) * r.dy).mean()))


def synthetic_dem_raster(size_m: float = 240.0, cell_m: float = 1.0, pitch_deg: float = 30.0,
                         lat0: float = 47.0, lon0: float = -121.0) -> Raster:
    """A tilted, rolling test slope in geographic coordinates (falls toward the south)."""
    n = int(size_m / cell_m)
    m_lon, m_lat = metres_per_degree(lat0)
    north = (np.arange(n)[::-1] - n / 2) * cell_m  # row 0 is the northern edge
    east = (np.arange(n) - n / 2) * cell_m
    E, N = np.meshgrid(east, north)
    z = 2500.0 + N * math.tan(math.radians(pitch_deg)) + 3.0 * np.sin(E / 17.0) * np.cos(N / 23.0)
    dx, dy = cell_m / m_lon, cell_m / m_lat
    return Raster(z=z, model_type="geographic", epsg=4326, x0=lon0 + east[0] / m_lon, y0=lat0 + north[0] / m_lat, dx=dx, dy=dy)
