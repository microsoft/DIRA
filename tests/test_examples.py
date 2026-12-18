# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import numpy as np
import pytest
from parts import raster
from parts.pixels import PixelStatsEncoder
from parts.sentinel import Sentinel2

from tests.fixtures.synthetic_run import label_rows
from tests.fixtures.world import make_world, write_project


def test_a_square_smaller_than_a_pixel_reads_that_pixel(tmp_path):
    from rasterio.warp import transform

    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    img = np.arange(1, 17, dtype=np.uint8).reshape(1, 4, 4).repeat(3, 0)
    path = write(tmp_path / "coarse.tif", img, res=30.0, descriptions=("r", "g", "b"))
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    assert ds.dates() == []
    for x, y, value in ((400045.0, 4299955.0, 6), (400060.0, 4299940.0, 11)):
        (lon,), (lat,) = transform("EPSG:32618", "EPSG:4326", [x], [y])
        box = box_at("EPSG:32618", lon, lat, 10)
        data, labels = ds.read(box)
        assert data.shape == (1, 3, 1, 1) and labels == [""]
        assert data[0, 0, 0, 0] == value
        assert not np.isnan(ds.read(box, width=4, height=4)[0]).any()


@pytest.mark.parametrize("epsg,tagged", [(32618, False), (5070, False), (32618, True)])
def test_display_reads_preserve_bands_dates_scaling_and_nodata(tmp_path, epsg, tagged):
    from rasterio.warp import transform

    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    class Scaled(raster.RasterDataset):
        scale = 0.1
        offset = 2.0
        nodata = 0

    img = np.broadcast_to(np.array([100, 200, 300, 400])[:, None, None], (4, 32, 32)).copy()
    img[:, :8, :8] = 0
    names = tuple(
        f"{date}_{band}" for date in ("2024-06-01", "2024-07-01") for band in ("red", "nir")
    )
    path = write(
        tmp_path / "stack.tif",
        img.astype(np.uint16),
        epsg=epsg,
        res=10,
        descriptions=None if tagged else names,
        tags={"time_labels": '["2024-06-01", "2024-07-01"]', "bands": "red,nir"}
        if tagged
        else None,
    )
    ds = Scaled(path, cache_dir=tmp_path)
    (lon,), (lat,) = transform(f"EPSG:{epsg}", "EPSG:4326", [400160], [4299840])
    box = box_at(f"EPSG:{epsg}", lon, lat, 640)
    out, labels = ds.read(box, ["nir", "red"], ["2024-07-01"], width=64, height=64)
    assert ds.dates() == ["2024-06-01", "2024-07-01"] and labels == ["2024-07-01"]
    assert out.shape == (1, 2, 64, 64)
    assert np.allclose(out[0, :, 32, 32], [42, 32])
    assert np.isnan(out[0, :, 0, 0]).all()
    assert np.isnan(out[0, :, 18, 18]).all()
    ds.close()


def test_off_grid_rectangle_has_exact_pixel_coordinates(tmp_path):
    from dira import Box
    from tests.fixtures.rasters import write

    rows, cols = np.indices((32, 48), dtype=np.float32)
    path = write(
        tmp_path / "coordinates.tif",
        np.stack([cols + 0.5, rows + 0.5]),
        res=10,
        descriptions=("col", "row"),
    )
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    box = Box(ds.crs, (400032.5, 4299807.5, 400172.5, 4299957.5))
    out = ds.read(box, ["row", "col"], width=7, height=5)[0]
    assert out.dtype == np.float32 and out.shape == (1, 2, 5, 7)
    assert np.allclose(out[0, 0], (5.75 + 3 * np.arange(5))[:, None], atol=1e-5)
    assert np.allclose(out[0, 1], (4.25 + 2 * np.arange(7))[None, :], atol=1e-5)
    for dims in ({"width": 7}, {"height": 5}, {"width": 0, "height": 5}):
        with pytest.raises(ValueError, match="width and height"):
            ds.read(box, width=dims.get("width"), height=dims.get("height"))
    ds.close()


def test_geographic_source_keeps_its_grid_and_serves_a_projected_box(tmp_path):
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    rows, cols = np.indices((32, 32), dtype=np.float32)
    path = write(
        tmp_path / "geographic.tif",
        np.stack([cols + 0.5, rows + 0.5]),
        epsg=4326,
        origin=(-76.15, 38.85),
        res=0.0001,
        descriptions=("col", "row"),
    )
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    assert ds.crs.to_epsg() == 4326
    assert ds.transform == from_origin(-76.15, 38.85, 0.0001, 0.0001)
    box = box_at("EPSG:32618", -76.1484, 38.8484, 100)
    out = ds.read(box, width=9, height=5)[0]
    assert out.shape == (1, 2, 5, 9)
    west, south, east, north = box.bounds
    (x,), (y,) = transform(box.crs, ds.crs, [(west + east) / 2], [(south + north) / 2])
    assert np.allclose(out[0, :, 2, 4], [(x + 76.15) / 0.0001, (38.85 - y) / 0.0001], atol=0.6)
    assert np.isfinite(ds.read(box)[0]).any()
    ds.close()


def test_backend_selection_scales_each_requested_band_and_date(tmp_path):
    from dira import Box
    from tests.fixtures.rasters import write

    class Scaled(raster.RasterDataset):
        scale = {"red": 0.1, "nir": 2.0, "qa": 1.0}
        offset = {"red": -3.0, "nir": 7.0}
        nodata = 0

    values = np.arange(10, 100, 10, dtype=np.uint16)
    raw = np.broadcast_to(values[:, None, None], (9, 32, 32)).copy()
    raw[:, :4, :4] = 0
    dates = ("2024-06-01", "2024-07-01", "2024-08-01")
    names = tuple(f"{day}_{band}" for day in dates for band in ("red", "nir", "qa"))
    ds = Scaled(
        write(tmp_path / "bands.tif", raw, res=10, nodata=0, descriptions=names),
        cache_dir=tmp_path,
    )
    box = Box(ds.crs, ds.bounds)
    picked = ["2024-08-01", "2024-06-01"]
    out, labels = ds.read(box, ["nir", "red"], picked, width=32, height=32)
    assert labels == ["2024-06-01", "2024-08-01"]
    assert np.allclose(out[:, :, 16, 16], [[47, -2], [167, 4]])
    assert np.isnan(out[:, :, :4, :4]).all()
    native, native_labels = ds.read(box, ["nir", "red"], picked)
    assert native_labels == labels
    np.testing.assert_allclose(native, out, equal_nan=True)
    summer, labels = ds.read(box, ["qa"], ["2024-06-15/2024-08-31"], width=2, height=2)
    assert labels == ["2024-07-01", "2024-08-01"] and np.allclose(summer[:, 0, 0, 0], [60, 90])
    with pytest.raises(ValueError, match="no image on 2025-01-01"):
        ds.read(box, dates=["2025-01-01"])
    ds.close()


@pytest.mark.parametrize(
    "source_epsg,epsg,rotation", [(32618, 32618, 30), (32618, 5070, 0), (4326, 32660, 20)]
)
def test_native_reads_use_unwarped_source_centres_in_run_box(tmp_path, source_epsg, epsg, rotation):
    import rasterio
    from rasterio import Affine
    from rasterio.warp import transform

    from dira import Box
    from tests.fixtures.rasters import write

    codes = np.arange(1, 1025, dtype=np.float32).reshape(1, 32, 32)
    geographic = source_epsg == 4326
    origin, res = ((174.7, 5), 0.25) if geographic else ((400000, 4300000), 10)
    path = write(tmp_path / "native.tif", codes, epsg=source_epsg, res=res, descriptions=("code",))
    with rasterio.open(path, "r+") as src:
        src.transform = (
            Affine.translation(*origin) * Affine.rotation(rotation) * Affine.scale(res, -res)
        )
        grid = src.transform
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    cx, cy = grid * (16.25, 16.25)
    (x,), (y,) = transform(ds.crs, f"EPSG:{epsg}", [cx], [cy])
    unit = 1000 if geographic else 1
    box = Box(f"EPSG:{epsg}", (x - 47 * unit, y - 31 * unit, x + 47 * unit, y + 31 * unit))
    rows, cols = np.indices((32, 32))
    xs = grid.a * (cols + 0.5) + grid.b * (rows + 0.5) + grid.c
    ys = grid.d * (cols + 0.5) + grid.e * (rows + 0.5) + grid.f
    xs, ys = transform(ds.crs, box.crs, xs.ravel(), ys.ravel())
    west, south, east, north = box.bounds
    keep = (
        (np.asarray(xs) >= west)
        & (np.asarray(xs) <= east)
        & (np.asarray(ys) >= south)
        & (np.asarray(ys) <= north)
    )
    out = ds.read(box)[0]
    assert np.array_equal(np.sort(out[np.isfinite(out)]), codes.ravel()[keep])
    tiny = ds.read(Box(box.crs, (x - 0.1, y - 0.1, x + 0.1, y + 0.1)))[0]
    assert tiny.shape == (1, 1, 1, 1) and tiny.item() == codes[0, 16, 16]
    ds.close()


@pytest.mark.parametrize("epsg,lat", [(3031, -70), (32660, 0)])
@pytest.mark.parametrize("west", [-180, 0])
def test_wrapped_native_reads_return_only_the_selected_longitude_strips(tmp_path, epsg, lat, west):
    from rasterio.warp import transform, transform_bounds

    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    codes = np.arange(1, 180 * 360 + 1, dtype=np.float32).reshape(1, 180, 360)
    path = write(
        tmp_path / "globe.tif", codes, epsg=4326, origin=(west, 90), res=1, descriptions=("code",)
    )
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    box = box_at(f"EPSG:{epsg}", 179.9, lat, 200000)
    bounds = transform_bounds(box.crs, ds.crs, *box.bounds)
    assert bounds[0] > bounds[2]
    lon = (west + np.arange(360) + 180.5) % 360 - 180
    rows, cols = np.meshgrid(np.arange(180), np.flatnonzero(abs(lon) > 170), indexing="ij")
    xs, ys = ds.transform * (cols + 0.5, rows + 0.5)
    xs, ys = transform(ds.crs, box.crs, xs.ravel(), ys.ravel())
    x0, y0, x1, y1 = box.bounds
    keep = (
        (np.asarray(xs) >= x0)
        & (np.asarray(xs) <= x1)
        & (np.asarray(ys) >= y0)
        & (np.asarray(ys) <= y1)
    )
    expected = codes[0, rows, cols].ravel()[keep]
    out = ds.read(box)[0]
    assert out.size < 100 and expected.size > 0
    np.testing.assert_array_equal(np.sort(out[np.isfinite(out)]), np.sort(expected))
    ds.close()


def test_qa_bands_do_not_prepare_copies_or_change_reflectance_overviews(tmp_path):
    import rasterio
    from rasterio.enums import Resampling

    from dira import Box
    from tests.fixtures.rasters import write

    category, reflectance, mean = "scl", "b04", 0.5
    codes = np.where(np.indices((512, 512)).sum(0) % 2, 1, 9).astype(np.uint16)
    path = write(
        tmp_path / "categories.tif",
        np.stack([codes * 1000, codes]),
        res=10,
        nodata=0,
        tiled=True,
        descriptions=(reflectance, category),
    )
    with rasterio.open(path, "r+") as src:
        src.build_overviews([2, 4], Resampling.average)
        assert set(np.unique(src.read(2, out_shape=(128, 128)))) == {5}
    cache = tmp_path / "cache"
    ds = Sentinel2(path, cache_dir=cache)
    assert ds.path == path and not cache.exists()
    box = Box(ds.crs, ds.bounds)
    west, south, east, north = ds.bounds
    outside = Box(ds.crs, (east + 100, south, 2 * east - west + 100, north))
    assert np.isnan(ds.read(outside, [category], width=32, height=32)[0]).all()
    native = ds.read(Box(ds.crs, (west, north - 40, west + 40, north)), [category])[0]
    np.testing.assert_array_equal(native[0, 0], codes[:4, :4])
    ds.read(box, [category], width=43, height=29)
    np.testing.assert_allclose(ds.read(box, [reflectance], width=32, height=32)[0], mean, atol=1e-7)
    assert not cache.exists()
    with rasterio.open(path) as src:
        assert set(np.unique(src.read(2, out_shape=(128, 128)))) == {5}
    ds.close()


def test_huge_virtual_extent_is_decimated_before_warping(tmp_path):
    import rasterio.warp

    from dira import Box
    from tests.fixtures.rasters import write

    seed = write(tmp_path / "seed.tif", np.full((1, 32, 32), 17, np.uint8), res=1)
    path = tmp_path / "huge.vrt"
    path.write_text(
        '<VRTDataset rasterXSize="1000000" rasterYSize="1000000">'
        "<SRS>EPSG:32618</SRS><GeoTransform>400000,1,0,4300000,0,-1</GeoTransform>"
        '<OverviewList resampling="nearest">1024 4096 16384</OverviewList>'
        '<VRTRasterBand dataType="Byte" band="1"><SimpleSource>'
        f'<SourceFilename relativeToVRT="0">{seed}</SourceFilename><SourceBand>1</SourceBand>'
        '<SrcRect xOff="0" yOff="0" xSize="32" ySize="32"/>'
        '<DstRect xOff="0" yOff="0" xSize="1000000" ySize="1000000"/>'
        "</SimpleSource></VRTRasterBand></VRTDataset>"
    )
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    assert ds.path == path
    out = ds.read(Box(ds.crs, ds.bounds), width=37, height=19)[0]
    assert out.shape == (1, 1, 19, 37) and np.all(out == 17)
    west, south, east, north = ds.bounds
    out = ds.read(Box(ds.crs, (west - (east - west), south, east, north)), width=38, height=19)[0]
    assert np.isnan(out[..., :19]).all() and np.all(out[..., 19:] == 17)
    out = ds.read(Box(ds.crs, (east, south, east + 10, north)), width=37, height=19)[0]
    assert np.isnan(out).all()
    box = Box("EPSG:5070", rasterio.warp.transform_bounds(ds.crs, "EPSG:5070", *ds.bounds))
    out = ds.read(box, width=37, height=19)[0]
    assert out.shape == (1, 1, 19, 37)
    assert np.isfinite(out).any() and np.all(out[np.isfinite(out)] == 17)
    np.testing.assert_array_equal(ds.read(box, width=37, height=19)[0], out)
    ds.close()


@pytest.mark.parametrize(
    "col,nodata,jitter", [(24, None, 0), (24, 0, 1e-7), (-24, None, 1e-7), (-24, 0, 0)]
)
def test_display_reads_keep_overview_sampling_and_batch_dates(tmp_path, col, nodata, jitter):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from dira import Box
    from tests.fixtures.rasters import write

    raw = np.random.default_rng(71).integers(1, 10001, (6, 512, 512), dtype=np.uint16)
    dates = ("2024-06-01", "2024-07-01", "2024-08-01")
    names = tuple(f"{day}_{band}" for day in dates for band in ("red", "nir"))
    path = write(tmp_path / "stack.tif", raw, res=10, descriptions=names, tiled=True)
    with rasterio.open(path, "r+") as src:
        src.build_overviews([2, 4, 8], Resampling.average)
    ds = raster.RasterDataset(path, cache_dir=tmp_path, nodata=nodata)
    left = max(0, -col // 12)
    expected = np.full((2, 2, 37, 37), np.nan, np.float32)
    expected[..., left:] = ds.src.read(
        [2, 1, 6, 5],
        window=Window.from_slices((24, 468), (max(0, col), col + 444)),
        out_shape=(4, 37, 37 - left),
        resampling=Resampling.average,
        masked=True,
    ).reshape(2, 2, 37, 37 - left)
    west, north = ds.transform * (col, 24)
    east, south = ds.transform * (col + 444, 468)
    box = Box(ds.crs, (west + jitter, south + jitter, east + jitter, north + jitter))
    out, labels = ds.read(box, ["nir", "red"], ["2024-08-01", "2024-06-01"], width=37, height=37)
    assert labels == ["2024-06-01", "2024-08-01"]
    np.testing.assert_array_equal(out, expected)
    ds.close()


@pytest.mark.parametrize(
    "source_epsg,epsg,rotation", [(32618, 5070, 0), (32618, 32618, 30), (4326, 32618, 20)]
)
def test_display_grids_locate_source_pixels_after_reprojection(
    tmp_path, source_epsg, epsg, rotation
):
    import rasterio
    from rasterio import Affine
    from rasterio.transform import from_bounds
    from rasterio.warp import transform

    from dira import Box
    from tests.fixtures.rasters import write

    rows, cols = np.indices((64, 64), dtype=np.float32)
    geographic = source_epsg == 4326
    origin, res = ((-76.15, 38.85), 0.0001) if geographic else ((400000, 4300000), 10)
    path = write(
        tmp_path / "coordinates.tif",
        np.stack([cols + 0.5, rows + 0.5]),
        epsg=source_epsg,
        res=res,
        origin=origin,
        descriptions=("col", "row"),
    )
    with rasterio.open(path, "r+") as src:
        src.transform = (
            Affine.translation(*origin) * Affine.rotation(rotation) * Affine.scale(res, -res)
        )
        grid = src.transform
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    cx, cy = grid * (32, 32)
    (x,), (y,) = transform(ds.crs, f"EPSG:{epsg}", [cx], [cy])
    box = Box(f"EPSG:{epsg}", (x - 90, y - 60, x + 90, y + 60))
    out = ds.read(box, width=17, height=9)[0][0]
    r, c = np.indices((9, 17))
    xs, ys = from_bounds(*box.bounds, 17, 9) * (c + 0.5, r + 0.5)
    xs, ys = transform(box.crs, ds.crs, xs.ravel(), ys.ravel())
    cs, rs = ~grid * (np.asarray(xs), np.asarray(ys))
    expected = np.stack([cs, rs]).reshape(out.shape)
    np.testing.assert_allclose(out[:, 1:-1, 1:-1], expected[:, 1:-1, 1:-1], atol=0.6)
    ds.close()


@pytest.mark.parametrize("west", [-180, 0])
def test_display_reads_both_sides_of_the_antimeridian(tmp_path, west):
    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    longitude = (west + np.arange(360) + 180.5) % 360 - 180
    values = np.broadcast_to(np.where(longitude > 0, 7, 9), (1, 180, 360)).astype(np.float32)
    path = write(
        tmp_path / "globe.tif",
        values,
        epsg=4326,
        origin=(west, 90),
        res=1,
        descriptions=("red",),
    )
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    out = ds.read(box_at("EPSG:32660", 179.9, 0, 200000), width=17, height=9)[0]
    assert np.isfinite(out).all()
    assert np.all(out[..., :7] == 7) and np.all(out[..., -7:] == 9)
    assert np.all((out >= 7) & (out <= 9))
    ds.close()


def test_clipped_display_preserves_grid_without_smoothing(tmp_path):
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT

    from dira import Box
    from tests.fixtures.rasters import write

    raw = np.random.default_rng(71).integers(1, 256, (4, 64, 64)).astype(np.float32)
    names = tuple(
        f"{date}_{band}" for date in ("2024-06-01", "2024-07-01") for band in ("red", "nir")
    )
    ds = raster.RasterDataset(
        write(tmp_path / "edge.tif", raw, res=10, descriptions=names), cache_dir=tmp_path
    )
    x, y = ds.transform * (1.25, 32.25)
    box = Box(ds.crs, (x - 70, y - 70, x + 70, y + 70))
    with WarpedVRT(
        ds.src,
        transform=from_bounds(*box.bounds, 37, 37),
        width=37,
        height=37,
        nodata=np.nan,
        resampling=Resampling.average,
    ) as view:
        expected = view.read([2, 4], masked=True).filled(np.nan).reshape(2, 1, 37, 37)
    out = ds.read(box, ["nir"], ["2024-07-01", "2024-06-01"], width=37, height=37)[0]
    np.testing.assert_allclose(out, expected, atol=1e-5)
    ds.close()


def test_nodata_override_does_not_prepare_an_existing_cog(tmp_path):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds

    from dira import Box
    from tests.fixtures.rasters import write

    class ZeroMissing(raster.RasterDataset):
        nodata = 0

    raw = np.where(np.indices((512, 512)).sum(0) % 2, 0, 100).astype(np.uint16)
    path = write(tmp_path / "nodata.tif", raw[None], res=10, tiled=True)
    with rasterio.open(path, "r+") as src:
        src.build_overviews([2, 4, 8], Resampling.average)
    cache = tmp_path / "cache"
    ds = ZeroMissing(path, cache_dir=cache)
    assert ds.path == path and not cache.exists()
    west, _, _, north = ds.bounds
    native = ds.read(Box(ds.crs, (west, north - 40, west + 40, north)))[0]
    np.testing.assert_array_equal(native[0, 0], np.where(raw[:4, :4] == 0, np.nan, 100))
    ds.read(Box(ds.crs, ds.bounds), width=32, height=32)
    ds.read(
        Box("EPSG:5070", transform_bounds(ds.crs, "EPSG:5070", *ds.bounds)),
        width=32,
        height=32,
    )
    assert not cache.exists()
    ds.close()


def test_preparation_preserves_masks(tmp_path):
    import rasterio

    from dira import Box
    from tests.fixtures.rasters import write

    path = write(tmp_path / "mask.tif", np.full((1, 32, 32), 100, np.uint16), res=10)
    with rasterio.open(path, "r+") as src:
        mask = np.full((32, 32), 255, np.uint8)
        mask[:16, :16] = 0
        src.write_mask(mask)
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    for dims in ({}, {"width": 32, "height": 32}):
        out = ds.read(Box(ds.crs, ds.bounds), width=dims.get("width"), height=dims.get("height"))[0]
        assert np.isnan(out[0, 0, :16, :16]).all()
        assert np.all(out[0, 0, 16:] == 100)
    ds.close()


@pytest.mark.parametrize("nodata", [None, 255])
def test_preparation_preserves_independent_band_masks(tmp_path, nodata):
    import rasterio
    from rasterio.warp import transform

    from dira import Box
    from tests.fixtures.rasters import write

    size = 256
    raw = np.broadcast_to(np.array([0, 7], np.uint8)[:, None, None], (2, size, size))
    data = write(tmp_path / "data.tif", raw, res=10)
    masks = np.full((2, size, size), 255, np.uint8)
    masks[0, : size // 2], masks[1, size // 2 :] = 0, 0
    mask_file = write(tmp_path / "masks.tif", masks, res=10)

    def source(path, band):
        return (
            "<SimpleSource>"
            f'<SourceFilename relativeToVRT="0">{path}</SourceFilename>'
            f"<SourceBand>{band}</SourceBand>"
            f'<SrcRect xOff="0" yOff="0" xSize="{size}" ySize="{size}"/>'
            f'<DstRect xOff="0" yOff="0" xSize="{size}" ySize="{size}"/>'
            "</SimpleSource>"
        )

    bands = [
        f'<VRTRasterBand dataType="Byte" band="{i}"><Description>{name}</Description>'
        f'{source(data, i)}<MaskBand><VRTRasterBand dataType="Byte">'
        f"{source(mask_file, i)}</VRTRasterBand></MaskBand></VRTRasterBand>"
        for i, name in enumerate(("red", "scl"), 1)
    ]
    vrt = tmp_path / "masked.vrt"
    vrt.write_text(
        f'<VRTDataset rasterXSize="{size}" rasterYSize="{size}">'
        "<SRS>EPSG:32618</SRS><GeoTransform>400000,10,0,4300000,0,-10</GeoTransform>"
        '<OverviewList resampling="nearest">2 4</OverviewList>' + "".join(bands) + "</VRTDataset>"
    )
    with rasterio.open(vrt) as src:
        assert not raster.needs_prepare(src)
    ds = raster.RasterDataset(vrt, cache_dir=tmp_path, nodata=nodata)
    assert ds.path != vrt
    try:
        with rasterio.open(ds.path) as prepared:
            np.testing.assert_array_equal(prepared.read_masks(), masks)
            np.testing.assert_array_equal(
                prepared.read_masks(out_shape=(2, 8, 8)), masks[:, :: size // 8, :: size // 8]
            )
        for side in (None, 8):
            out = ds.read(Box(ds.crs, ds.bounds), width=side, height=side)[0][0]
            expected_masks = masks if side is None else masks[:, :: size // 8, :: size // 8]
            np.testing.assert_array_equal(np.isnan(out), expected_masks == 0)
            assert np.all(out[0][np.isfinite(out[0])] == 0)
            assert np.all(out[1][np.isfinite(out[1])] == 7)
        for row, missing in ((size // 4, 0), (3 * size // 4, 1)):
            (x,), (y,) = transform(ds.crs, "EPSG:5070", [400000 + size * 5], [4300000 - row * 10])
            box = Box("EPSG:5070", (x - 20, y - 20, x + 20, y + 20))
            out = ds.read(box, width=3, height=3)[0][0]
            assert np.isnan(out[missing]).all()
            assert np.all(out[1 - missing] == (7 if missing == 0 else 0))
        means = PixelStatsEncoder(ds).encode(0, 0, size, size)[:, :2].T.reshape(2, size, size)
        np.testing.assert_array_equal(np.isnan(means), masks == 0)
    finally:
        ds.close()


@pytest.mark.parametrize("transpose", [False, True])
def test_rectangular_reprojection_keeps_detail_on_the_finer_axis(tmp_path, transpose):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, transform_bounds

    from dira import Box
    from tests.fixtures.rasters import write

    raw = np.where(np.indices((1024, 256))[1] % 4 < 2, 1, 9).astype(np.float32)[None]
    if transpose:
        raw = raw.transpose(0, 2, 1)
    path = write(tmp_path / "stripes.tif", raw, res=1, tiled=True)
    with rasterio.open(path, "r+") as src:
        src.build_overviews([2, 4, 8, 16], Resampling.average)
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    x, y = ds.transform * (ds.width / 2, ds.height / 2)
    dx, dy = (256, 64) if transpose else (64, 256)
    bounds = transform_bounds(ds.crs, "EPSG:3857", x - dx, y - dy, x + dx, y + dy)
    box = Box("EPSG:3857", bounds)
    width, height = (8, 128) if transpose else (128, 8)
    expected = np.full((height, width), np.nan, np.float32)
    reproject(
        raw[0],
        expected,
        src_transform=ds.transform,
        src_crs=ds.crs,
        dst_transform=from_bounds(*box.bounds, width, height),
        dst_crs=box.crs,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    try:
        out = ds.read(box, width=width, height=height)[0][0, 0]
        np.testing.assert_allclose(out, expected, atol=1e-5)
    finally:
        ds.close()


@pytest.mark.parametrize("rotation", [0, 30])
def test_display_preview_keeps_source_coordinates(tmp_path, rotation):
    import rasterio
    from rasterio import Affine
    from rasterio.transform import from_bounds
    from rasterio.warp import transform

    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    rows, cols = np.indices((64, 64), dtype=np.float32)
    path = write(
        tmp_path / "coordinates.tif",
        np.stack([cols + 0.5, rows + 0.5]),
        res=10,
        descriptions=("col", "row"),
    )
    with rasterio.open(path, "r+") as src:
        src.transform = src.transform * Affine.rotation(rotation)
    ds = raster.RasterDataset(path, cache_dir=tmp_path)
    x, y = ds.transform * (32.25, 32.25)
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [x], [y])
    out = ds.read(box_at(ds.crs, lon, lat, 140), width=7, height=7)[0][0]
    r, c = np.indices((7, 7))
    xs, ys = from_bounds(x - 70, y - 70, x + 70, y + 70, 7, 7) * (c + 0.5, r + 0.5)
    cs, rs = ~ds.transform * (xs, ys)
    np.testing.assert_allclose(out[:, 1:-1, 1:-1], np.stack([cs, rs])[:, 1:-1, 1:-1], atol=0.6)
    ds.close()


def test_display_respects_source_nodata_across_dates(tmp_path):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds

    from dira import Box
    from tests.fixtures.rasters import write

    raw = np.where(np.indices((512, 512)).sum(0) % 2, 0, 100).astype(np.uint16)
    path = write(
        tmp_path / "nodata.tif",
        np.stack([raw, (100 - raw) * 2, np.zeros_like(raw)]),
        res=10,
        tiled=True,
        nodata=0,
        descriptions=("2024-06-01_red", "2024-07-01_red", "2024-08-01_red"),
    )
    with rasterio.open(path, "r+") as src:
        src.build_overviews([2, 4, 8], Resampling.average)
        assert np.all(src.read(1, out_shape=(32, 32)) == 100)
    cache = tmp_path / "cache"
    ds = raster.RasterDataset(path, cache_dir=cache)
    assert ds.path == path and not cache.exists()
    assert ds.dates() == ["2024-06-01", "2024-07-01", "2024-08-01"]
    x, y = ds.transform * (256, 256)
    bounds = (x - 20, y - 20, x + 20, y + 20)
    for crs in (ds.crs, "EPSG:5070"):
        box = Box(crs, transform_bounds(ds.crs, crs, *bounds))
        fine = ds.read(box, width=7, height=7)[0]
        for band, value in zip(fine[:2], (100, 200)):
            valid = band[np.isfinite(band)]
            assert valid.size > 0 and np.all(valid == value)
        assert np.isnan(fine[2]).all()
    out = ds.read(Box(ds.crs, ds.bounds), width=32, height=32)[0]
    assert np.all(out[0] == 100) and np.all(out[1] == 200) and np.isnan(out[2]).all()
    assert not cache.exists()
    ds.close()


def test_raster_without_crs_fails_before_preparation(tmp_path):
    from tests.fixtures.rasters import write

    path = write(tmp_path / "missing-crs.tif", np.ones((1, 16, 16), np.uint8), epsg=None)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="raster has no CRS"):
        raster.RasterDataset(path, cache_dir=cache)
    assert not cache.exists()


@pytest.mark.parametrize("nodata", [0, 65535])
def test_display_respects_source_nodata_before_averaging(tmp_path, nodata):
    from rasterio.warp import transform

    from dira.dataset import box_at
    from tests.fixtures.rasters import write

    raw = np.where(np.indices((512, 512)).sum(0) % 2, nodata, 100).astype(np.uint16)
    ds = raster.RasterDataset(
        write(tmp_path / "nodata.tif", raw[None], res=10, nodata=nodata),
        nodata=0,
        cache_dir=tmp_path,
    )
    (lon,), (lat,) = transform(ds.crs, "EPSG:4326", [402560], [4297440])
    box = box_at(ds.crs, lon, lat, 5120)
    assert np.all(ds.read(box, width=32, height=32)[0] == 100)
    ds.close()


def test_random_forest_trainer_learns_points_and_polygons_also_outside_the_region(tmp_path):
    import pickle

    import rasterio
    from rasterio.warp import transform
    from shapely.geometry import box

    from dira import Box, config
    from dira import labels as lab
    from dira.run import Run
    from dira.train import MODEL, train

    world = make_world(tmp_path / "demo.tif", size=128)
    cfg = write_project(tmp_path / "dira", world, test=True)
    with rasterio.open(world) as src:
        west, south, east, north = src.bounds
        region = Box(src.crs, (west, south, (west + east) / 2, (south + north) / 2))
    config.save(cfg.project_dir, project={"region": region.as_dict()})
    run = Run.create(cfg.run_root, config.load(cfg.project_dir))
    lay, classes = run.layout, run.pipeline.classes
    outside = lay.places([lay.width - 1])[0]
    xs, ys = transform(region.crs, "EPSG:4326", [west + 20, west + 120], [south + 20, south + 120])
    df = label_rows([outside, outside], [0, 1], classes)
    df.loc[1, "geometry"] = box(xs[0], ys[0], xs[1], ys[1])
    lab.save(run.root / lab.FILE, df)
    result = train(run)
    assert result["n_labels"] == 2 and result["pixels"] == 16 * 16
    assert not lay.in_region(run.pipeline.region, [lay.width - 1])[0]
    model = pickle.loads((run.it_dir() / MODEL).read_bytes())
    assert list(model.present) == [0, 1]
    encoder = run.pipeline.encoder
    assert encoder is not None
    F = encoder.encode(0, 0, 4, 4)
    P = model.predict_proba(F)
    assert P.shape == (16, len(classes)) and np.allclose(P.sum(1), 1)
    assert not P[:, 2:].any()


def test_the_uncertainty_sampler_picks_unsure_open_places_apart(synthetic_run):
    from parts.uncertainty import UncertaintySampler

    from dira import sample
    from tests.fixtures.synthetic_run import fabricate

    p = synthetic_run
    first = UncertaintySampler().pick(sample.context(p, sample.last_map(p)), 5)
    assert len(first) == 5 and all(not x.hint for x in first)
    fabricate(p, n_disagreements=4)
    p.meta["iteration"] = 1
    ctx = sample.context(p, sample.last_map(p))
    unsure = UncertaintySampler().pick(ctx, 5)
    rows = ctx.places.tolist()
    at = [rows.index([x.lon, x.lat]) for x in unsure]
    probs = np.asarray(ctx.predicted_probs[at], dtype=np.float32)
    unc, cls = 1 - probs.max(1), probs.argmax(1)
    assert len(unsure) == 10 and len(set(cls[:2])) == 2
    assert all((np.diff(unc[cls == c]) <= 0).all() for c in set(cls))
    lonlat = np.array([[x.lon, x.lat] for x in unsure])
    xy = lonlat * [111_320 * np.cos(np.radians(lonlat[:, 1].mean())), 110_540]
    gaps = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))[np.triu_indices(10, 1)]
    assert gaps.min() >= 14 * ctx.unit_m
    assert not set(at) & set(ctx.labels["row"])


def test_outline_score_counts_only_scored_polygons(tmp_path):
    import json

    from shapely.geometry import box, mapping

    from examples.score import outline_f1
    from tests.fixtures.rasters import write

    write(tmp_path / "tile.tif", np.ones((3, 32, 32), dtype=np.uint8))
    roofs = [box(-76.15, 38.84, -76.1499, 38.8401), box(-76.1498, 38.84, -76.1497, 38.8401)]
    truth = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": mapping(g), "properties": {}} for g in roofs],
    }
    (tmp_path / "truth.geojson").write_text(json.dumps(truth), encoding="utf-8")
    info = {
        "classes": ["not building", "building"],
        "scored": ["building"],
        "groups": [{"name": "tile", "imagery": ["tile.tif"], "truth": "truth.geojson"}],
    }
    rows = label_rows([(-76.15, 38.84), (-76.1498, 38.84)], [1, 0], info["classes"])
    rows["geometry"] = roofs
    assert outline_f1(info, tmp_path, {"tile": rows}) == {
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "f1_iou50": 0.667,
    }
