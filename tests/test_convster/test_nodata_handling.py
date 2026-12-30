# SPDX-FileCopyrightText: 2026 Junhao Chen <yisuanwang@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Tests for mask-aware no-data handling in filtering and Source/Band.apply_filter."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import rasterio as rio
from rasterio.transform import from_origin
from skimage.filters import gaussian

from convster import parallel as cspara
from convster import processing as csproc
from convster.filters.gaussian import bpgaussian
from riogrande.io import Band, Source


def _write_geotiff(
    path,
    arrays: list[np.ndarray],
    dtype: str,
    mask: np.ndarray | None = None,
    nodata=None,
) -> Source:
    """Create a synthetic GeoTIFF (optionally with an internal GDAL mask)."""
    height, width = arrays[0].shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(arrays),
        "dtype": dtype,
        "crs": "EPSG:3035",
        "transform": from_origin(0.0, float(height * 100), 100.0, 100.0),
        "nodata": nodata,
    }
    with rio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rio.open(path, "w", **profile) as dst:
            for bidx, arr in enumerate(arrays, start=1):
                dst.write(arr.astype(dtype), bidx)
            if mask is not None:
                dst.write_mask(mask.astype(np.uint8))
    return Source(path=path)


def test_filter_data_four_modes_constant_field():
    """Compare all four no-data strategies on a constant field with a central hole."""
    shape = (41, 41)
    value = 0.8
    data = np.full(shape, value, dtype=np.float64)
    hole = np.zeros(shape, dtype=bool)
    hole[18:23, 18:23] = True
    data[hole] = np.nan

    sigma = 1.5
    truncate = 3.0
    filter_params = {"sigma": sigma, "truncate": truncate}
    half_width = int(truncate * sigma + 0.5)

    # 1. infection: hole expands by Gaussian kernel radius; far valid cells stay exact
    inf_out, inf_mask = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        nodata_handling="infection",
        return_mask=True,
    )
    expected_inf = np.zeros(shape, dtype=bool)
    expected_inf[
        18 - half_width : 23 + half_width, 18 - half_width : 23 + half_width
    ] = True
    np.testing.assert_array_equal(inf_mask, expected_inf)
    assert np.all(np.isnan(inf_out[inf_mask]))
    np.testing.assert_allclose(inf_out[~inf_mask], value, atol=1e-12)

    # 2. ignore: normalized convolution preserves constant field everywhere valid
    ign_out, ign_mask = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        nodata_handling="ignore",
        return_mask=True,
    )
    np.testing.assert_array_equal(ign_mask, hole)
    assert np.all(np.isnan(ign_out[hole]))
    np.testing.assert_allclose(ign_out[~hole], value, atol=1e-12)

    # 3. fading: boundary pixels fade strictly below constant value toward 0
    fad_out, fad_mask = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        nodata_handling="fading",
        return_mask=True,
    )
    np.testing.assert_array_equal(fad_mask, hole)
    assert np.all(np.isnan(fad_out[hole]))
    assert 0.0 < fad_out[17, 20] < value - 0.1
    np.testing.assert_allclose(fad_out[0, 0], value, atol=1e-12)

    # 4. inpainting: preserves constant field everywhere valid
    inp_out, inp_mask = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        nodata_handling="inpainting",
        return_mask=True,
    )
    np.testing.assert_array_equal(inp_mask, hole)
    assert np.all(np.isnan(inp_out[hole]))
    np.testing.assert_allclose(inp_out[~hole], value, atol=1e-12)


def test_inpainting_decouples_from_ignore_and_fading_on_gradient():
    """On a sloped field adjacent to no-data, inpainting differs from ignore and fading."""
    rows = np.linspace(2.0, 10.0, 31)[:, None]
    data = np.broadcast_to(rows, (31, 31)).copy()
    hole = np.zeros((31, 31), dtype=bool)
    hole[:10, :] = True
    data[hole] = np.nan

    filter_params = {"sigma": 2.0, "truncate": 3.0}
    ign = csproc._filter_data(
        data, img_filter=gaussian, filter_params=filter_params, nodata_handling="ignore"
    )
    fad = csproc._filter_data(
        data, img_filter=gaussian, filter_params=filter_params, nodata_handling="fading"
    )
    inp = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        nodata_handling="inpainting",
    )

    # At row 10 (boundary of the missing top strip):
    # - fading pulls down toward 0 (< data[10, 15])
    # - inpainting extends row 10's value upward, so the blur averages row 10 with rows > 10
    # - ignore puts 100% weight on rows >= 10, pulling higher than inpainting
    assert fad[10, 15] < data[10, 15] < inp[10, 15] < ign[10, 15]
    # Strict maximum principle: inpainting never overshoots valid range
    assert np.nanmin(inp) >= np.nanmin(data) - 1e-12
    assert np.nanmax(inp) <= np.nanmax(data) + 1e-12


@pytest.mark.parametrize("mode", csproc.NODATA_HANDLING_MODES)
@pytest.mark.parametrize("preserve_range", [False, True])
def test_filter_data_uint8_with_mask_no_warnings(mode, preserve_range):
    """Integer arrays with external nodata_mask filter cleanly without RuntimeWarnings."""
    data = np.full((31, 31), 200, dtype=np.uint8)
    mask = np.zeros((31, 31), dtype=bool)
    mask[13:18, 13:18] = True
    # Put garbage inside masked cells to verify masked values never leak into output
    data[mask] = 17

    filter_output_range = None if preserve_range else (0.0, 1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, out_missing = csproc._filter_data(
            data,
            img_filter=gaussian,
            filter_params={"sigma": 1.5, "truncate": 3.0, "preserve_range": preserve_range},
            filter_output_range=filter_output_range,
            as_dtype=np.uint8,
            nodata_handling=mode,
            nodata_mask=mask,
            return_mask=True,
        )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert out.dtype == np.uint8
    assert np.all(out[out_missing] == 0)

    if mode == "infection":
        assert out_missing.sum() > mask.sum()
        assert np.all(np.abs(out[~out_missing].astype(int) - 200) <= 1)
    elif mode in ("ignore", "inpainting"):
        np.testing.assert_array_equal(out_missing, mask)
        assert np.all(np.abs(out[~out_missing].astype(int) - 200) <= 1)
    else:  # fading
        np.testing.assert_array_equal(out_missing, mask)
        assert out[12, 15] < 180
        assert abs(int(out[0, 0]) - 200) <= 1


@pytest.mark.parametrize("mode", csproc.NODATA_HANDLING_MODES)
@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_filter_data_all_missing_and_no_missing_edge_cases(mode, dtype):
    """Handle all-missing and zero-missing arrays cleanly without warnings."""
    shape = (15, 15)
    all_missing = np.ones(shape, dtype=bool)
    data_all = (
        np.full(shape, np.nan, dtype=dtype)
        if np.issubdtype(dtype, np.floating)
        else np.zeros(shape, dtype=dtype)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_all, mask_all = csproc._filter_data(
            data_all,
            img_filter=gaussian,
            filter_params={"sigma": 1.0, "truncate": 3.0},
            filter_output_range=(0.0, 1.0) if np.issubdtype(dtype, np.integer) else None,
            as_dtype=dtype,
            nodata_handling=mode,
            nodata_mask=all_missing,
            return_mask=True,
        )
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert out_all.dtype == dtype
    assert np.all(mask_all)
    if np.issubdtype(dtype, np.floating):
        assert np.all(np.isnan(out_all))
    else:
        assert np.all(out_all == 0)

    # Whole-block infection edge case (single center missing cell infects full 9x9 array)
    if mode == "infection":
        small = np.full((9, 9), 0.5, dtype=np.float32)
        small[4, 4] = np.nan
        with warnings.catch_warnings(record=True) as caught_inf:
            warnings.simplefilter("always")
            out_inf, mask_inf = csproc._filter_data(
                small,
                img_filter=gaussian,
                filter_params={"sigma": 2.0, "truncate": 3.0},
                as_dtype=dtype,
                filter_output_range=(0.0, 1.0) if np.issubdtype(dtype, np.integer) else None,
                nodata_handling="infection",
                return_mask=True,
            )
        assert [w for w in caught_inf if issubclass(w.category, RuntimeWarning)] == []
        assert np.all(mask_inf)

    # No-missing fast path: all four modes agree with plain gaussian
    rng = np.random.default_rng(7)
    clean = rng.uniform(0.1, 0.9, size=shape).astype(np.float64)
    expected = gaussian(clean, sigma=1.2, truncate=3.0)
    out_clean, mask_clean = csproc._filter_data(
        clean,
        img_filter=gaussian,
        filter_params={"sigma": 1.2, "truncate": 3.0},
        nodata_handling=mode,
        return_mask=True,
    )
    assert not np.any(mask_clean)
    np.testing.assert_allclose(out_clean, expected, atol=1e-12)


def test_filter_data_none_filter_and_normalization_and_validation():
    """Cover img_filter=None, case-insensitive mode names, legacy return_mask, and errors."""
    arr = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float64)
    for mode_raw in ("Infection", " IGNORE ", "fading", "INPAINTING"):
        out, out_mask = csproc._filter_data(
            arr, img_filter=None, nodata_handling=mode_raw, return_mask=True
        )
        np.testing.assert_array_equal(out_mask, np.isnan(arr))
        assert np.isnan(out[0, 1])
        np.testing.assert_allclose(out[~out_mask], arr[~out_mask])

    # Legacy path with return_mask=True
    legacy_out, legacy_mask = csproc._filter_data(
        arr, replace_nan_with=0.0, img_filter=gaussian, filter_params={"sigma": 1.0}, return_mask=True
    )
    np.testing.assert_array_equal(legacy_mask, np.isnan(legacy_out))

    with pytest.raises(ValueError, match="Unknown nodata_handling"):
        csproc._filter_data(arr, img_filter=gaussian, nodata_handling="bogus")
    with pytest.raises(ValueError, match="Invalid nodata_handling"):
        csproc._filter_data(arr, img_filter=gaussian, nodata_handling=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires `nodata_handling`"):
        csproc._filter_data(arr, img_filter=gaussian, nodata_mask=np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="Cannot specify both"):
        csproc._filter_data(
            arr, replace_nan_with=0.0, img_filter=gaussian, nodata_handling="fading"
        )
    with pytest.raises(ValueError, match="only supported with"):
        csproc._filter_data(arr, img_filter=lambda x: x, nodata_handling="ignore")
    with pytest.raises(ValueError, match="incompatible with `bpgaussian`"):
        csproc._filter_data(arr, img_filter=bpgaussian, nodata_handling="infection")
    with pytest.raises(ValueError, match="does not match"):
        csproc._filter_data(
            arr, img_filter=gaussian, nodata_handling="ignore", nodata_mask=np.zeros((3, 3), dtype=bool)
        )


@pytest.mark.parametrize("mode", csproc.NODATA_HANDLING_MODES)
def test_source_apply_filter_uint8_masked_parallel_parity(tmp_path, mode):
    """Multi-block Source.apply_filter on uint8 masked GeoTIFF matches single-block _filter_data."""
    # 48x48 raster with 24x24 blocks so the block seam cuts straight through the masked hole!
    shape = (48, 48)
    rng = np.random.default_rng(42)
    data = rng.integers(40, 220, size=shape, dtype=np.uint8)
    # Include genuine valid 0 pixels to verify valid 0 is NOT treated as nodata
    data[2:6, 2:6] = 0
    hole = np.zeros(shape, dtype=bool)
    hole[20:28, 20:28] = True
    data[hole] = 250  # arbitrary invalid-cell payload
    gdal_mask = np.where(hole, np.uint8(0), np.uint8(255))

    src = _write_geotiff(tmp_path / f"in_u8_{mode}.tif", [data], dtype="uint8", mask=gdal_mask)
    filter_params = {"sigma": 1.5, "truncate": 3.0}
    out_path = tmp_path / f"out_u8_{mode}.tif"

    out_src = src.apply_filter(
        output_file=out_path,
        block_size=(24, 24),
        filter_params=filter_params,
        nodata_handling=mode,
        n_jobs=2,
        start_method="fork",
    )
    assert isinstance(out_src, Source)
    assert out_src.exists
    assert out_src.import_profile()["dtype"] == "uint8"

    out_data = out_src.get_band(bidx=1).get_data()
    out_mask = out_src.get_mask()

    ref_data, ref_missing = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        filter_output_range=(0.0, 1.0),
        as_dtype=np.uint8,
        nodata_handling=mode,
        nodata_mask=hole,
        return_mask=True,
    )
    np.testing.assert_array_equal(out_data, ref_data)
    np.testing.assert_array_equal(out_mask == 0, ref_missing)
    # Valid zero region stays unmasked in non-infected area
    assert np.all(out_mask[2:6, 2:6] == 255)


@pytest.mark.parametrize("mode", csproc.NODATA_HANDLING_MODES)
def test_source_apply_filter_float32_nan_and_defaults(tmp_path, mode):
    """Source.apply_filter on float32 NaN GeoTIFF preserves physical scale and masks."""
    shape = (40, 40)
    grid_y, grid_x = np.mgrid[0:40, 0:40]
    data = (-5.0 + 0.5 * grid_y + 0.25 * grid_x).astype(np.float32)
    hole = np.zeros(shape, dtype=bool)
    hole[16:24, 16:24] = True
    data[hole] = np.nan

    src = _write_geotiff(
        tmp_path / f"in_f32_{mode}.tif", [data], dtype="float32", nodata=np.nan
    )
    filter_params = {"sigma": 1.2, "truncate": 3.0}
    out_src = src.apply_filter(
        output_file=tmp_path / f"out_f32_{mode}.tif",
        block_size=(20, 20),
        filter_params=filter_params,
        nodata_handling=mode,
        n_jobs=2,
        start_method="fork",
    )
    assert out_src.import_profile()["dtype"] == "float32"

    out_data = out_src.get_band(bidx=1).get_data()
    out_mask = out_src.get_mask()

    ref_data, ref_missing = csproc._filter_data(
        data,
        img_filter=gaussian,
        filter_params=filter_params,
        as_dtype=np.float32,
        nodata_handling=mode,
        return_mask=True,
    )
    np.testing.assert_allclose(out_data, ref_data, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_array_equal(np.isnan(out_data), ref_missing)
    np.testing.assert_array_equal(out_mask == 0, ref_missing)


def test_source_apply_filter_compress_and_int16_and_band_api(tmp_path):
    """Test compress=True mask retention, signed int16 auto-range, and Band.apply_filter."""
    shape = (32, 32)
    # 1. Signed int16 Source with internal mask + compress=True
    b1 = np.full(shape, 12000, dtype=np.int16)
    b2 = np.full(shape, -8000, dtype=np.int16)
    hole = np.zeros(shape, dtype=bool)
    hole[12:18, 12:18] = True
    b1[hole] = -30000
    b2[hole] = 30000
    gdal_mask = np.where(hole, np.uint8(0), np.uint8(255))

    src = _write_geotiff(
        tmp_path / "two_band_i16.tif", [b1, b2], dtype="int16", mask=gdal_mask
    )

    out_compressed = src.apply_filter(
        output_file=tmp_path / "out_i16_compressed.tif",
        filter_params={"sigma": 1.0, "truncate": 3.0},
        nodata_handling="infection",
        compress=True,
        n_jobs=2,
        start_method="fork",
    )
    assert out_compressed.import_profile()["compress"] == "lzw"
    comp_mask = out_compressed.get_mask()
    assert (comp_mask == 0).sum() > hole.sum()
    valid = comp_mask == 255
    assert np.all(np.abs(out_compressed.get_band(1).get_data()[valid].astype(int) - 12000) <= 2)
    assert np.all(np.abs(out_compressed.get_band(2).get_data()[valid].astype(int) - (-8000)) <= 2)

    # 2. Band.apply_filter on band 2 with default mask vs mask_none
    band2 = src.get_band(bidx=2)
    out_band2 = band2.apply_filter(
        output_file=tmp_path / "out_band2.tif",
        filter_params={"sigma": 1.0, "truncate": 3.0},
        nodata_handling="ignore",
        n_jobs=2,
        start_method="fork",
    )
    assert isinstance(out_band2, Band)
    b2_out_data = out_band2.get_data()
    b2_out_mask = out_band2.source.get_mask()
    np.testing.assert_array_equal(b2_out_mask == 0, hole)
    assert np.all(np.abs(b2_out_data[~hole].astype(int) - (-8000)) <= 2)

    band2.set_mask_reader("mask_none")
    out_band2_unmasked = band2.apply_filter(
        output_file=tmp_path / "out_band2_unmasked.tif",
        filter_params={"sigma": 1.0, "truncate": 3.0},
        nodata_handling="ignore",
        n_jobs=2,
        start_method="fork",
    )
    # With mask_none, the +30000 values inside the former hole are treated as valid
    assert np.all(out_band2_unmasked.source.get_mask() == 255)
    assert out_band2_unmasked.get_data()[15, 15] > 0


def test_selector_band_with_nodata_handling_and_parallel_validation(tmp_path):
    """Test selector_band region isolation + early validation in parallel.apply_filter."""
    shape = (30, 30)
    data = np.zeros(shape, dtype=np.float32)
    data[:, :15] = 10.0
    data[:, 15:] = 100.0
    data[12:18, 5:10] = np.nan

    selector = np.ones(shape, dtype=np.uint8)
    selector[:, 15:] = 2

    src = _write_geotiff(tmp_path / "sel_data.tif", [data], dtype="float32", nodata=np.nan)
    sel_src = _write_geotiff(tmp_path / "sel_mask.tif", [selector], dtype="uint8")

    out_src = src.apply_filter(
        output_file=tmp_path / "sel_out.tif",
        block_size=(30, 30),
        filter_params={"sigma": 1.5, "truncate": 3.0},
        nodata_handling="ignore",
        selector_band=sel_src.get_band(bidx=1),
        n_jobs=2,
        start_method="fork",
    )
    out_data = out_src.get_band(1).get_data()
    # Regions 1 (10.0) and 2 (100.0) must not bleed into each other across col 14/15
    left_valid = (~np.isnan(data)) & (selector == 1)
    right_valid = selector == 2
    np.testing.assert_allclose(out_data[left_valid], 10.0, atol=1e-5)
    np.testing.assert_allclose(out_data[right_valid], 100.0, atol=1e-5)
    assert np.all(np.isnan(out_data[12:18, 5:10]))

    # All-NaN selector_band edge case in _view_filtered
    nan_sel_src = _write_geotiff(
        tmp_path / "nan_sel.tif",
        [np.full(shape, np.nan, dtype=np.float32)],
        dtype="float32",
        nodata=np.nan,
    )
    view = (0, 0, 30, 30)
    empty_sel_res = csproc._view_filtered(
        source=src,
        view=view,
        inner_view=view,
        img_filter=gaussian,
        filter_params={"sigma": 1.0},
        as_dtype=np.float32,
        selector_band=nan_sel_src.get_band(1),
        nodata_handling="ignore",
    )
    assert np.all(np.isnan(empty_sel_res["data"][1]))
    assert np.all(empty_sel_res["mask"] == 0)

    # Direct parallel.apply_filter early validation (before multiprocessing pool)
    with pytest.raises(ValueError, match="Unknown nodata_handling"):
        cspara.apply_filter(
            source=src,
            output_file=str(tmp_path / "bad.tif"),
            block_size=(30, 30),
            img_filter=gaussian,
            filter_params={"sigma": 1.0},
            nodata_handling="invalid",
        )
    with pytest.raises(ValueError, match="Cannot specify both"):
        cspara.apply_filter(
            source=src,
            output_file=str(tmp_path / "bad2.tif"),
            block_size=(30, 30),
            replace_nan_with=0.0,
            img_filter=gaussian,
            filter_params={"sigma": 1.0},
            nodata_handling="fading",
        )
    with pytest.raises(ValueError, match="only supported with"):
        cspara.apply_filter(
            source=src,
            output_file=str(tmp_path / "bad3.tif"),
            block_size=(30, 30),
            img_filter=lambda x: x,
            filter_params={"sigma": 1.0},
            nodata_handling="ignore",
        )
    with pytest.raises(ValueError, match="incompatible with `bpgaussian`"):
        cspara.apply_filter(
            source=src,
            output_file=str(tmp_path / "bad4.tif"),
            block_size=(30, 30),
            img_filter=bpgaussian,
            filter_params={"sigma": 1.0},
            nodata_handling="infection",
        )

    # img_filter=None with nodata_handling in parallel.apply_filter
    none_out = cspara.apply_filter(
        source=src,
        output_file=str(tmp_path / "none_filter.tif"),
        block_size=(30, 30),
        data_as_dtype=None,
        img_filter=None,
        filter_output_range=None,
        output_dtype=np.float32,
        nodata_handling="ignore",
        n_jobs=2,
        start_method="fork",
    )
    none_src = Source(none_out)
    np.testing.assert_allclose(none_src.get_band(1).get_data(), data, equal_nan=True)
    np.testing.assert_array_equal(none_src.get_mask() == 0, np.isnan(data))


def test_source_apply_filter_profile_nodata_u8_to_f32_and_empty_block(tmp_path):
    """Cover profile-nodata uint8 (no internal mask), uint8->float32, default sigma, and all-masked block."""
    # 1. uint8 with profile nodata=255 (no internal GDAL mask) -> float32 via output_params
    shape = (48, 48)
    data = np.full(shape, 128, dtype=np.uint8)
    # Entire bottom-right quadrant + margin is nodata so one parallel block is 100% missing
    hole = np.zeros(shape, dtype=bool)
    hole[20:, 20:] = True
    data[hole] = 255

    src = _write_geotiff(
        tmp_path / "u8_profile_nodata.tif", [data], dtype="uint8", mask=None, nodata=255
    )
    out_f32 = src.apply_filter(
        output_file=tmp_path / "u8_to_f32.tif",
        block_size=(24, 24),
        filter_params=None,  # defaults to sigma=1
        nodata_handling="ignore",
        output_params={"as_dtype": np.float32},
        n_jobs=2,
        start_method="fork",
    )
    assert out_f32.import_profile()["dtype"] == "float32"
    out_arr = out_f32.get_band(1).get_data()
    out_mask = out_f32.get_mask()
    np.testing.assert_array_equal(out_mask == 0, hole)
    np.testing.assert_array_equal(np.isnan(out_arr), hole)
    # uint8 value 128 maps to 128/255 ~= 0.50196 in [0, 1] without float32 full-range blowup
    np.testing.assert_allclose(out_arr[~hole], 128.0 / 255.0, atol=1e-5)

    # 2. Explicit nodata_handling=None (legacy path) + explicit img_filter/output_dtype + uint8 no-missing
    plain = np.full((24, 24), 100, dtype=np.uint8)
    plain_u8_out, plain_u8_mask = csproc._filter_data(
        plain,
        img_filter=gaussian,
        filter_params={"sigma": 1.0, "preserve_range": False},
        filter_output_range=(0.0, 1.0),
        as_dtype=np.uint8,
        nodata_handling="ignore",
        return_mask=True,
    )
    assert not np.any(plain_u8_mask)
    assert np.all(np.abs(plain_u8_out.astype(int) - 100) <= 1)

    plain_src = _write_geotiff(tmp_path / "plain_u8.tif", [plain], dtype="uint8")
    legacy_src = plain_src.apply_filter(
        output_file=tmp_path / "legacy_u8.tif",
        img_filter=gaussian,
        filter_params={"sigma": 1.0, "preserve_range": False},
        output_dtype=np.uint8,
        nodata_handling=None,
        n_jobs=2,
        start_method="fork",
    )
    assert legacy_src.exists
    assert np.all(np.abs(legacy_src.get_band(1).get_data().astype(int) - 100) <= 1)

    # 3. Direct in-process _view_filtered check (no selector + selector with valid regions)
    view_res = csproc._view_filtered(
        source=src,
        view=(0, 0, 48, 48),
        inner_view=(0, 0, 48, 48),
        img_filter=gaussian,
        filter_params={"sigma": 1.0},
        filter_output_range=(0.0, 1.0),
        as_dtype=np.uint8,
        nodata_handling="ignore",
    )
    np.testing.assert_array_equal(view_res["mask"] == 0, hole)
    assert np.all(np.abs(view_res["data"][1][~hole].astype(int) - 128) <= 1)


def test_source_and_band_apply_filter_integer_with_output_range(tmp_path):
    """Integer Source/Band.apply_filter with explicit output_range must infer
    Gaussian's img_as_float [0, 1] / [-1, 1] range rather than float64 dtype bounds."""
    # 1. Unsigned integer (uint8) -> uint8 with output_range=(0, 100)
    u8_data = np.full((24, 24), 200, dtype=np.uint8)
    hole = np.zeros((24, 24), dtype=bool)
    hole[10:14, 10:14] = True
    gdal_mask = np.where(hole, 0, 255).astype(np.uint8)
    u8_src = _write_geotiff(tmp_path / "u8_range.tif", [u8_data], dtype="uint8", mask=gdal_mask)

    out_u8 = u8_src.apply_filter(
        output_file=tmp_path / "u8_range_out_u8.tif",
        block_size=(24, 24),
        filter_params={"sigma": 1.0},
        nodata_handling="ignore",
        output_dtype=np.uint8,
        output_range=(0, 100),
        n_jobs=2,
        start_method="fork",
    )
    arr_u8 = out_u8.get_band(1).get_data()
    np.testing.assert_array_equal(out_u8.get_mask() == 0, hole)
    # 200/255 * 100 ~= 78.43 -> 78 (not midpoint 50)
    assert np.all(np.abs(arr_u8[~hole].astype(int) - 78) <= 1)

    # 2. Unsigned integer (uint8) -> float32 with output_range=(0.0, 10.0) via Band.apply_filter
    band = u8_src.get_band(1)
    band.set_mask_reader("source")
    out_f32_band = band.apply_filter(
        output_file=tmp_path / "u8_range_out_f32.tif",
        block_size=(24, 24),
        filter_params={"sigma": 1.0},
        nodata_handling="ignore",
        output_dtype=np.float32,
        output_range=(0.0, 10.0),
        n_jobs=2,
        start_method="fork",
    )
    arr_f32 = out_f32_band.get_data()
    np.testing.assert_array_equal(out_f32_band.source.get_mask() == 0, hole)
    np.testing.assert_allclose(arr_f32[~hole], 200.0 / 255.0 * 10.0, atol=1e-4)

    # 3. Signed integer (int16) -> float32 with output_range=(-10.0, 10.0)
    i16_data = np.full((24, 24), 16384, dtype=np.int16)
    i16_src = _write_geotiff(
        tmp_path / "i16_range.tif", [i16_data], dtype="int16", mask=gdal_mask
    )
    out_i16_f32 = i16_src.apply_filter(
        output_file=tmp_path / "i16_range_out_f32.tif",
        block_size=(24, 24),
        filter_params={"sigma": 1.0},
        nodata_handling="ignore",
        output_dtype=np.float32,
        output_range=(-10.0, 10.0),
        n_jobs=2,
        start_method="fork",
    )
    arr_i16_f32 = out_i16_f32.get_band(1).get_data()
    np.testing.assert_array_equal(out_i16_f32.get_mask() == 0, hole)
    np.testing.assert_allclose(arr_i16_f32[~hole], (16384.0 / 32767.0) * 10.0, atol=1e-3)


def test_inpainting_leftover_blocks_no_spatial_shift(tmp_path):
    """Inpainting border inflation must respect create_views' in-bounds cap
    when n_full == 1 with leftover blocks (preventing negative window starts)."""
    yy, xx = np.mgrid[0:30, 0:30].astype(np.float32)
    data = 2.0 * xx + 3.0 * yy
    hole = np.zeros((30, 30), dtype=bool)
    hole[12:18, 12:18] = True
    data[hole] = np.nan

    gdal_mask = np.where(hole, 0, 255).astype(np.uint8)
    src = _write_geotiff(tmp_path / "grad30.tif", [data], dtype="float32", mask=gdal_mask)
    ref = src.apply_filter(
        output_file=tmp_path / "grad30_single.tif",
        block_size=(30, 30),
        filter_params={"sigma": 2.0, "truncate": 3.0},
        nodata_handling="inpainting",
        n_jobs=2,
        start_method="fork",
    )
    tiled = src.apply_filter(
        output_file=tmp_path / "grad30_tiled.tif",
        block_size=(20, 20),
        filter_params={"sigma": 2.0, "truncate": 3.0},
        nodata_handling="inpainting",
        n_jobs=2,
        start_method="fork",
    )

    ref_arr = ref.get_band(1).get_data()
    tiled_arr = tiled.get_band(1).get_data()
    np.testing.assert_array_equal(tiled.get_mask(), ref.get_mask())
    np.testing.assert_array_equal(np.isnan(tiled_arr), np.isnan(ref_arr))
    np.testing.assert_allclose(tiled_arr[~hole], ref_arr[~hole], atol=1e-5)


def test_inpainting_euclidean_diagonal_border_exact_parity(tmp_path):
    """Inpainting border must account for Euclidean sqrt(2)*r diagonal reach
    from square kernel corners so multi-block matches single-block bit-for-bit."""
    data = np.full((48, 48), np.nan, dtype=np.float32)
    # Valid seam pixel at (10, 23) has kernel corner (15, 28) at Euclidean
    # distance sqrt(50) ~= 7.071; valid pixel at (15, 35) is distance 7 < 7.071
    # from (15, 28) and at horizontal offset 12 > 2*r + 1 = 11 from (10, 23).
    data[10, 23] = 10.0
    data[15, 35] = 200.0
    hole = np.isnan(data)

    gdal_mask = np.where(hole, 0, 255).astype(np.uint8)
    src = _write_geotiff(tmp_path / "diag48.tif", [data], dtype="float32", mask=gdal_mask)
    ref = src.apply_filter(
        output_file=tmp_path / "diag48_single.tif",
        block_size=(48, 48),
        filter_params={"sigma": 1.5, "truncate": 3.0},
        nodata_handling="inpainting",
        n_jobs=2,
        start_method="fork",
    )
    tiled = src.apply_filter(
        output_file=tmp_path / "diag48_tiled.tif",
        block_size=(24, 24),
        filter_params={"sigma": 1.5, "truncate": 3.0},
        nodata_handling="inpainting",
        n_jobs=2,
        start_method="fork",
    )

    ref_arr = ref.get_band(1).get_data()
    tiled_arr = tiled.get_band(1).get_data()
    np.testing.assert_array_equal(tiled.get_mask(), ref.get_mask())
    np.testing.assert_array_equal(np.isnan(tiled_arr), np.isnan(ref_arr))
    np.testing.assert_allclose(tiled_arr[~hole], ref_arr[~hole], atol=1e-6)
    # Confirm (15, 35) actually influenced (10, 23) beyond 10.0
    assert tiled_arr[10, 23] > 10.0001
