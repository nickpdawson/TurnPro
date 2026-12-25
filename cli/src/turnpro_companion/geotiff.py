"""Minimal single-band GeoTIFF reader and writer for elevation tiles.

Covers what USGS 3DEP exports and GDAL write for DEMs: classic (non-Big) TIFF,
little or big endian, strips or tiles, no compression / LZW / Deflate,
predictors 1, 2 and 3, and geographic or UTM coordinate systems described by
ModelPixelScale + ModelTiepoint. Anything else raises `GeoTiffError` so the
caller can mark LiDAR `unavailable` instead of reading garbage.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class GeoTiffError(ValueError):
    pass


_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
_TYPE_FMT = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d"}

T_WIDTH, T_LENGTH, T_BITS, T_COMPRESSION = 256, 257, 258, 259
T_STRIP_OFFSETS, T_SPP, T_ROWS_PER_STRIP, T_STRIP_BYTES = 273, 277, 278, 279
T_PLANAR, T_PREDICTOR = 284, 317
T_TILE_W, T_TILE_L, T_TILE_OFFSETS, T_TILE_BYTES = 322, 323, 324, 325
T_SAMPLE_FORMAT = 339
T_PIXEL_SCALE, T_TIEPOINT, T_TRANSFORM, T_GEOKEYS = 33550, 33922, 34264, 34735
T_NODATA = 42113

GK_MODEL_TYPE, GK_RASTER_TYPE, GK_GEOGRAPHIC, GK_PROJECTED, GK_LINEAR_UNITS = 1024, 1025, 2048, 3072, 3076


# -- LZW (TIFF flavour: MSB-first codes, early change) --------------------------

def lzw_decode(data: bytes) -> bytes:
    out = bytearray()
    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    nbits, bitpos, prev = 9, 0, None
    total = len(data) * 8
    buf = bytes(data) + b"\x00\x00\x00"
    while bitpos + nbits <= total:
        byte = bitpos >> 3
        word = int.from_bytes(buf[byte:byte + 3], "big")
        code = (word >> (24 - (bitpos & 7) - nbits)) & ((1 << nbits) - 1)
        bitpos += nbits
        if code == 256:
            del table[258:]
            nbits, prev = 9, None
            continue
        if code == 257:
            break
        if prev is None:
            if code >= 256:
                raise GeoTiffError("corrupt LZW stream")
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            table.append(entry)
        else:
            raise GeoTiffError("corrupt LZW stream")
        out += entry
        prev = entry
        if len(table) >= (1 << nbits) - 1 and nbits < 12:
            nbits += 1
    return bytes(out)


def lzw_encode(data: bytes) -> bytes:
    out_bits: list[tuple[int, int]] = []
    nbits = 9
    table: dict[bytes, int] = {bytes([i]): i for i in range(256)}
    next_code = 258
    out_bits.append((256, nbits))
    w = b""
    for c in data:
        wc = w + bytes([c])
        if wc in table:
            w = wc
            continue
        out_bits.append((table[w], nbits))
        table[wc] = next_code
        next_code += 1
        if next_code >= (1 << nbits):
            if nbits < 12:
                nbits += 1
            else:
                out_bits.append((256, nbits))
                table = {bytes([i]): i for i in range(256)}
                next_code, nbits = 258, 9
        w = bytes([c])
    if w:
        out_bits.append((table[w], nbits))
        # The decoder adds a table entry for this code too; keep widths in step.
        next_code += 1
        if next_code >= (1 << nbits) and nbits < 12:
            nbits += 1
    out_bits.append((257, nbits))
    acc, acc_bits, out = 0, 0, bytearray()
    for code, n in out_bits:
        acc = (acc << n) | code
        acc_bits += n
        while acc_bits >= 8:
            acc_bits -= 8
            out.append((acc >> acc_bits) & 0xFF)
    if acc_bits:
        out.append((acc << (8 - acc_bits)) & 0xFF)
    return bytes(out)


# -- raster container -----------------------------------------------------------

@dataclass
class Raster:
    z: np.ndarray            # (rows, cols) float64, NaN where nodata
    model_type: str          # "geographic" | "projected"
    epsg: int | None
    x0: float                # x of the centre of column 0
    y0: float                # y of the centre of row 0
    dx: float                # > 0, x step per column
    dy: float                # > 0, y decreases by dy per row

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape  # type: ignore[return-value]


def _read_entries(buf: bytes, bo: str, ifd_off: int) -> dict[int, tuple]:
    if ifd_off + 2 > len(buf):
        raise GeoTiffError("IFD offset outside file")
    (n,) = struct.unpack_from(bo + "H", buf, ifd_off)
    tags: dict[int, tuple] = {}
    for k in range(n):
        off = ifd_off + 2 + 12 * k
        tag, typ, count = struct.unpack_from(bo + "HHI", buf, off)
        size = _TYPE_SIZES.get(typ)
        if size is None:
            continue
        nbytes = size * count
        if nbytes <= 4:
            data_off = off + 8
        else:
            (data_off,) = struct.unpack_from(bo + "I", buf, off + 8)
        if data_off + nbytes > len(buf):
            raise GeoTiffError(f"tag {tag} points outside the file")
        raw = buf[data_off:data_off + nbytes]
        if typ == 2:
            tags[tag] = (raw.split(b"\x00", 1)[0].decode("ascii", "replace"),)
        elif typ in (5, 10):
            f = "I" if typ == 5 else "i"
            vals = struct.unpack(bo + f * (2 * count), raw)
            tags[tag] = tuple(vals[i] / vals[i + 1] if vals[i + 1] else 0.0 for i in range(0, len(vals), 2))
        elif typ == 7:
            tags[tag] = tuple(raw)
        else:
            tags[tag] = struct.unpack(bo + _TYPE_FMT[typ] * count, raw)
    return tags


def _dtype(bits: int, fmt: int, bo: str) -> np.dtype:
    kind = {1: "u", 2: "i", 3: "f"}.get(fmt)
    if kind is None or bits not in (8, 16, 32, 64) or (kind == "f" and bits < 32):
        raise GeoTiffError(f"unsupported sample format {fmt} with {bits} bits")
    return np.dtype(("<" if bo == "<" else ">") + kind + str(bits // 8))


def _decode_block(raw: bytes, compression: int) -> bytes:
    if compression == 1:
        return raw
    if compression == 5:
        return lzw_decode(raw)
    if compression in (8, 32946):
        return zlib.decompress(raw)
    raise GeoTiffError(f"unsupported TIFF compression {compression}")


def _undo_predictor(block: bytes, predictor: int, rows: int, cols: int, dt: np.dtype) -> np.ndarray:
    bps = dt.itemsize
    if predictor == 1:
        return np.frombuffer(block[:rows * cols * bps], dtype=dt).reshape(rows, cols)
    if predictor == 2:
        if dt.kind == "f":
            raise GeoTiffError("predictor 2 on floating point samples is not supported")
        a = np.frombuffer(block[:rows * cols * bps], dtype=dt).reshape(rows, cols)
        return np.cumsum(a, axis=1, dtype=dt)
    if predictor == 3:
        b = np.frombuffer(block[:rows * cols * bps], dtype=np.uint8).reshape(rows, cols * bps)
        b = np.cumsum(b, axis=1, dtype=np.uint8)
        b = b.reshape(rows, bps, cols).transpose(0, 2, 1).copy()
        return b.view(np.dtype(">" + dt.kind + str(bps))).reshape(rows, cols)
    raise GeoTiffError(f"unsupported TIFF predictor {predictor}")


def read_geotiff(path: "str | Path") -> Raster:
    buf = Path(path).read_bytes()
    if len(buf) < 8:
        raise GeoTiffError("file too short to be a TIFF")
    if buf[:2] == b"II":
        bo = "<"
    elif buf[:2] == b"MM":
        bo = ">"
    else:
        raise GeoTiffError("not a TIFF file")
    (magic,) = struct.unpack_from(bo + "H", buf, 2)
    if magic == 43:
        raise GeoTiffError("BigTIFF is not supported; re-export as classic GeoTIFF")
    if magic != 42:
        raise GeoTiffError("not a TIFF file")
    (ifd,) = struct.unpack_from(bo + "I", buf, 4)
    tags = _read_entries(buf, bo, ifd)

    width, height = tags[T_WIDTH][0], tags[T_LENGTH][0]
    spp = tags.get(T_SPP, (1,))[0]
    planar = tags.get(T_PLANAR, (1,))[0]
    if spp != 1 and planar != 1:
        raise GeoTiffError("planar multi-band TIFF not supported")
    if spp != 1:
        raise GeoTiffError(f"expected a single-band elevation raster, got {spp} bands")
    bits = tags.get(T_BITS, (1,))[0]
    fmt = tags.get(T_SAMPLE_FORMAT, (1,))[0]
    dt = _dtype(bits, fmt, bo)
    compression = tags.get(T_COMPRESSION, (1,))[0]
    predictor = tags.get(T_PREDICTOR, (1,))[0]

    z = np.empty((height, width), dtype=np.float64)
    if T_TILE_OFFSETS in tags:
        tw, tl = tags[T_TILE_W][0], tags[T_TILE_L][0]
        offs, counts = tags[T_TILE_OFFSETS], tags[T_TILE_BYTES]
        across = (width + tw - 1) // tw
        down = (height + tl - 1) // tl
        if len(offs) < across * down:
            raise GeoTiffError("too few tile offsets")
        for t in range(across * down):
            r0, c0 = (t // across) * tl, (t % across) * tw
            block = _decode_block(buf[offs[t]:offs[t] + counts[t]], compression)
            if len(block) < tw * tl * dt.itemsize:
                raise GeoTiffError(f"tile {t} is truncated")
            tile = _undo_predictor(block, predictor, tl, tw, dt)
            rr, cc = min(tl, height - r0), min(tw, width - c0)
            z[r0:r0 + rr, c0:c0 + cc] = tile[:rr, :cc]
    elif T_STRIP_OFFSETS in tags:
        rps = tags.get(T_ROWS_PER_STRIP, (height,))[0]
        rps = min(rps, height)
        offs, counts = tags[T_STRIP_OFFSETS], tags[T_STRIP_BYTES]
        for s, (o, c) in enumerate(zip(offs, counts)):
            r0 = s * rps
            if r0 >= height:
                break
            rows = min(rps, height - r0)
            block = _decode_block(buf[o:o + c], compression)
            if len(block) < rows * width * dt.itemsize:
                raise GeoTiffError(f"strip {s} is truncated")
            z[r0:r0 + rows] = _undo_predictor(block, predictor, rows, width, dt)
    else:
        raise GeoTiffError("TIFF has neither strips nor tiles")

    if T_NODATA in tags:
        try:
            nod = float(tags[T_NODATA][0].strip())
            z[z == nod] = np.nan
        except ValueError:
            pass
    z[~np.isfinite(z)] = np.nan
    # USGS uses very large negative fill values in some exports.
    z[z < -1.0e4] = np.nan

    if T_TRANSFORM in tags and T_PIXEL_SCALE not in tags:
        raise GeoTiffError("rotated ModelTransformation rasters are not supported")
    if T_PIXEL_SCALE not in tags or T_TIEPOINT not in tags:
        raise GeoTiffError("missing ModelPixelScale/ModelTiepoint georeferencing")
    sx, sy = tags[T_PIXEL_SCALE][0], tags[T_PIXEL_SCALE][1]
    ti, tj, _, tx, ty, _ = tags[T_TIEPOINT][:6]
    if sx <= 0 or sy <= 0:
        raise GeoTiffError("pixel scale must be positive")

    keys: dict[int, int] = {}
    gk = tags.get(T_GEOKEYS)
    if gk and len(gk) >= 4:
        for k in range(gk[3]):
            key_id, loc, _count, val = gk[4 + 4 * k: 8 + 4 * k]
            if loc == 0:
                keys[key_id] = val
    mt = keys.get(GK_MODEL_TYPE)
    if mt == 2:
        model_type, epsg = "geographic", keys.get(GK_GEOGRAPHIC, 4326)
    elif mt == 1:
        model_type, epsg = "projected", keys.get(GK_PROJECTED)
        units = keys.get(GK_LINEAR_UNITS, 9001)
        if units != 9001:
            raise GeoTiffError(f"projected raster uses linear units {units}; only metres (9001) are supported")
    else:
        raise GeoTiffError("GeoTIFF lacks a geographic or projected model type")
    pixel_is_point = keys.get(GK_RASTER_TYPE, 1) == 2
    half = 0.0 if pixel_is_point else 0.5
    x0 = tx + (0 - ti + half) * sx
    y0 = ty - (0 - tj + half) * sy
    return Raster(z=z, model_type=model_type, epsg=epsg, x0=x0, y0=y0, dx=sx, dy=sy)


def write_geotiff(path: "str | Path", z: np.ndarray, *, model_type: str, epsg: int, x_corner: float, y_corner: float,
                  dx: float, dy: float, compression: int = 1, predictor: int = 1, rows_per_strip: int | None = None,
                  nodata: float | None = None) -> None:
    """Write a little-endian float32 single-band GeoTIFF (PixelIsArea, strips)."""
    z = np.asarray(z, dtype="<f4")
    rows, cols = z.shape
    rps = rows_per_strip or rows
    strips = []
    for r0 in range(0, rows, rps):
        block = z[r0:r0 + rps]
        if predictor == 3:
            b = block.astype(">f4").view(np.uint8).reshape(block.shape[0], cols, 4).transpose(0, 2, 1).reshape(block.shape[0], cols * 4)
            d = b.copy()
            d[:, 1:] = (b[:, 1:].astype(np.int16) - b[:, :-1].astype(np.int16)).astype(np.uint8)
            raw = d.tobytes()
        elif predictor == 1:
            raw = block.tobytes()
        else:
            raise GeoTiffError("writer supports predictor 1 or 3")
        if compression == 1:
            strips.append(raw)
        elif compression == 5:
            strips.append(lzw_encode(raw))
        elif compression == 8:
            strips.append(zlib.compress(raw))
        else:
            raise GeoTiffError("writer supports compression 1, 5 or 8")

    geokeys = [1, 1, 0, 0]
    entries_gk = [(GK_MODEL_TYPE, 0, 1, 2 if model_type == "geographic" else 1), (GK_RASTER_TYPE, 0, 1, 1)]
    if model_type == "geographic":
        entries_gk.append((GK_GEOGRAPHIC, 0, 1, epsg))
    else:
        entries_gk += [(GK_PROJECTED, 0, 1, epsg), (GK_LINEAR_UNITS, 0, 1, 9001)]
    geokeys[3] = len(entries_gk)
    for e in entries_gk:
        geokeys += list(e)

    tags: list[tuple[int, int, list]] = [
        (T_WIDTH, 4, [cols]), (T_LENGTH, 4, [rows]), (T_BITS, 3, [32]), (T_COMPRESSION, 3, [compression]),
        (262, 3, [1]), (T_STRIP_OFFSETS, 4, [0] * len(strips)), (T_SPP, 3, [1]), (T_ROWS_PER_STRIP, 4, [rps]),
        (T_STRIP_BYTES, 4, [len(s) for s in strips]), (T_PLANAR, 3, [1]), (T_PREDICTOR, 3, [predictor]),
        (T_SAMPLE_FORMAT, 3, [3]), (T_PIXEL_SCALE, 12, [dx, dy, 0.0]),
        (T_TIEPOINT, 12, [0.0, 0.0, 0.0, x_corner, y_corner, 0.0]), (T_GEOKEYS, 3, geokeys),
    ]
    if nodata is not None:
        tags.append((T_NODATA, 2, list(f"{nodata:g}".encode() + b"\x00")))
    tags.sort(key=lambda t: t[0])

    header = b"II" + struct.pack("<HI", 42, 8)
    ifd_size = 2 + 12 * len(tags) + 4
    extra = bytearray()
    extra_base = 8 + ifd_size
    data_base_guess = None
    entries = []
    fmt_for = {2: "B", 3: "H", 4: "I", 12: "d"}
    for tag, typ, vals in tags:
        packed = struct.pack("<" + fmt_for[typ] * len(vals), *vals)
        entries.append([tag, typ, len(vals), packed])
    # Lay out out-of-line values, then strip data.
    for e in entries:
        if len(e[3]) > 4:
            e.append(extra_base + len(extra))
            extra += e[3]
            if len(extra) % 2:
                extra += b"\x00"
        else:
            e.append(None)
    data_base_guess = extra_base + len(extra)
    offsets, pos = [], data_base_guess
    for s in strips:
        offsets.append(pos)
        pos += len(s)
    # Patch strip offsets (stored out of line when more than one strip).
    for e in entries:
        if e[0] == T_STRIP_OFFSETS:
            packed = struct.pack("<" + "I" * len(offsets), *offsets)
            if e[4] is None:
                e[3] = packed
            else:
                start = e[4] - extra_base
                extra[start:start + len(packed)] = packed
    ifd = bytearray(struct.pack("<H", len(entries)))
    for tag, typ, count, packed, off in entries:
        if off is None:
            ifd += struct.pack("<HHI", tag, typ, count) + packed.ljust(4, b"\x00")
        else:
            ifd += struct.pack("<HHII", tag, typ, count, off)
    ifd += struct.pack("<I", 0)
    Path(path).write_bytes(header + bytes(ifd) + bytes(extra) + b"".join(strips))


# -- coordinate helpers ---------------------------------------------------------

def metres_per_degree(lat_deg: float) -> tuple[float, float]:
    """(metres per degree of longitude, metres per degree of latitude) on WGS84."""
    p = math.radians(lat_deg)
    m_lat = 111132.92 - 559.82 * math.cos(2 * p) + 1.175 * math.cos(4 * p) - 0.0023 * math.cos(6 * p)
    m_lon = 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p) + 0.118 * math.cos(5 * p)
    return m_lon, m_lat


def utm_zone_from_epsg(epsg: int | None) -> tuple[int, bool] | None:
    """(zone, northern) for WGS84 UTM (326zz/327zz) and NAD83 UTM (269zz)."""
    if epsg is None:
        return None
    if 32601 <= epsg <= 32660:
        return epsg - 32600, True
    if 32701 <= epsg <= 32760:
        return epsg - 32700, False
    if 26901 <= epsg <= 26923:
        return epsg - 26900, True
    return None


def latlon_to_utm(lat: float, lon: float, zone: int, northern: bool = True) -> tuple[float, float]:
    """WGS84 geographic -> UTM easting/northing in metres (Snyder's series)."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    k0 = 0.9996
    phi, lam = math.radians(lat), math.radians(lon)
    lam0 = math.radians((zone - 1) * 6 - 180 + 3)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    t = math.tan(phi) ** 2
    c = ep2 * math.cos(phi) ** 2
    aa = math.cos(phi) * (lam - lam0)
    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
    x = k0 * n * (aa + (1 - t + c) * aa ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * aa ** 5 / 120) + 500000.0
    y = k0 * (m + n * math.tan(phi) * (aa ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * aa ** 4 / 24
                                        + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * aa ** 6 / 720))
    if not northern:
        y += 10000000.0
    return x, y
