import os

import numpy as np
import pytest

from turnpro_companion.geotiff import GeoTiffError, lzw_decode, lzw_encode, read_geotiff, write_geotiff


@pytest.mark.parametrize("n", [0, 1, 2, 300, 9000, 120_000])
def test_lzw_round_trip(n):
    data = os.urandom(n // 2) + bytes((np.arange(n - n // 2) % 11).astype("u1"))
    assert lzw_decode(lzw_encode(data)) == data


@pytest.mark.parametrize("compression,predictor,rps", [(1, 1, None), (8, 1, 7), (8, 3, 5), (5, 1, 9), (5, 3, None)])
def test_geotiff_round_trip(tmp_path, compression, predictor, rps):
    z = (np.random.default_rng(0).normal(2500, 30, (23, 31))).astype("f4")
    z[3, 4] = -9999
    p = tmp_path / "dem.tif"
    write_geotiff(p, z, model_type="geographic", epsg=4326, x_corner=-121.0, y_corner=47.0, dx=1e-5, dy=1e-5,
                  compression=compression, predictor=predictor, rows_per_strip=rps, nodata=-9999)
    r = read_geotiff(p)
    assert r.model_type == "geographic" and r.epsg == 4326
    assert np.isnan(r.z[3, 4])
    mask = ~np.isnan(r.z)
    assert np.allclose(r.z[mask], z.astype(float)[mask])
    assert r.x0 == pytest.approx(-121.0 + 0.5e-5) and r.y0 == pytest.approx(47.0 - 0.5e-5)


def test_projected_utm(tmp_path):
    p = tmp_path / "utm.tif"
    write_geotiff(p, np.zeros((4, 4), "f4"), model_type="projected", epsg=32612, x_corner=500000, y_corner=4980000, dx=1, dy=1)
    r = read_geotiff(p)
    assert r.model_type == "projected" and r.epsg == 32612 and r.x0 == pytest.approx(500000.5)


def test_rejects_non_tiff_and_bigtiff(tmp_path):
    p = tmp_path / "x.tif"
    p.write_bytes(b"not a tiff at all")
    with pytest.raises(GeoTiffError):
        read_geotiff(p)
    p.write_bytes(b"II+\x00" + b"\x00" * 20)
    with pytest.raises(GeoTiffError):
        read_geotiff(p)


def test_reads_libtiff_lzw_written_by_pillow(tmp_path):
    PIL = pytest.importorskip("PIL")
    from PIL import Image, TiffImagePlugin

    z = (np.arange(40 * 50, dtype="f4").reshape(40, 50) * 0.25 + 1800).astype("f4")
    img = Image.fromarray(z, mode="F")
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[33550] = (0.5, 0.5, 0.0)
    info.tagtype[33550] = 12
    info[33922] = (0.0, 0.0, 0.0, 500000.0, 4980000.0, 0.0)
    info.tagtype[33922] = 12
    info[34735] = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32612)
    info.tagtype[34735] = 3
    p = tmp_path / "pil.tif"
    img.save(p, compression="tiff_lzw", tiffinfo=info)
    r = read_geotiff(p)
    assert np.allclose(r.z, z)
    assert r.dx == 0.5 and r.epsg == 32612
