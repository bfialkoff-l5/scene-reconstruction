import argparse
from pathlib import Path

import numpy as np
import pytest

from scene_recon.region.terrain_surface import (
    apply_native, edge_barriers, limited_add, regularize_residual, run,
)


@pytest.mark.parametrize('slopes', [(0., 0.), (.13, -.21), (4., -.7)])
def test_affine_residual_is_fixed_point_at_asymmetric_holes_and_edges(slopes):
    y, x = np.mgrid[:49, :53]
    residual = 7. + slopes[0] * x + slopes[1] * y
    valid = np.ones(residual.shape, bool)
    valid[9:17, 8:14] = False
    valid[:21, 34:] = False
    valid[30:33, 20:37] = False
    original = residual.copy()
    delta, report = regularize_residual(residual, valid, sigma_xy_m=4., taper_m=2., workers=2)
    np.testing.assert_array_equal(residual, original)
    assert report['barrier_cells'] == 0
    assert report['fitted_cells'] > 500
    np.testing.assert_allclose(delta, 0., atol=2e-8, rtol=0)


def test_nonlinear_waviness_is_regularized_without_filling_missing_cells():
    y, x = np.mgrid[:65, :67]
    residual = 2. * np.sin(x / 6.) * np.cos(y / 9.)
    residual[25:30, 30:35] = np.nan
    before = residual.copy()
    delta, report = regularize_residual(residual, sigma_xy_m=6., taper_m=3.)
    assert report['changed_cells'] > 1000
    assert np.isfinite(delta).all()
    assert np.all(delta[~np.isfinite(residual)] == 0)
    np.testing.assert_array_equal(residual, before)
    valid = np.isfinite(residual)
    assert np.std((residual + delta)[valid]) < np.std(residual[valid])


def test_step_is_a_fitting_barrier_and_does_not_drag_other_side():
    y, x = np.mgrid[:61, :81]
    residual = np.where(x < 40, 0., 12.)
    residual += 2. * np.exp(-((x-27.)**2 + (y-30.)**2) / 100.) * (x < 39)
    valid = np.ones(residual.shape, bool)
    barrier = edge_barriers(residual, valid, 3.)
    assert barrier[:, 39:41].all()
    delta, report = regularize_residual(residual, sigma_xy_m=8., taper_m=3.)
    assert report['fit_components'] == 2
    assert delta[30, 27] < -.1
    np.testing.assert_allclose(delta[:, 40:], 0., atol=1e-8)
    assert np.all(delta[barrier] == 0)


def test_cap_and_worker_determinism():
    y, x = np.mgrid[:51, :53]
    residual = 10. * np.exp(-((x-26.)**2 + (y-25.)**2) / 80.)
    options = dict(sigma_xy_m=5., sigma_residual_m=10., max_correction_m=.25,
                   edge_jump_m=20., taper_m=2.)
    a, report = regularize_residual(residual, workers=1, **options)
    b, _ = regularize_residual(residual, workers=2, **options)
    assert report['changed_cells'] > 0
    assert np.max(abs(a)) <= .25
    np.testing.assert_array_equal(a, b)
    base = np.array([300., 10000., -900., 1.], dtype=np.float32)
    changed = limited_add(base, np.array([100., .1, -100., -.1]), .1)
    assert np.max(abs(changed.astype(float) - base)) <= .1


def test_invalid_or_rank_deficient_support_does_not_invent_surface():
    a = np.full((21, 22), np.nan)
    a[10, 2:20] = np.sin(np.arange(18))
    delta, report = regularize_residual(a, sigma_xy_m=3.)
    assert report['fitted_cells'] == 0
    assert not delta.any()
    with pytest.raises(ValueError, match='positive'):
        regularize_residual(np.ones((3, 3)), sigma_residual_m=0)


def make_dsm(path, array, transform):
    gdal = pytest.importorskip('osgeo.gdal')
    ds = gdal.GetDriverByName('GTiff').Create(str(path), array.shape[1], array.shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform(transform)
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(-9999.)
    band.WriteRaster(0, 0, array.shape[1], array.shape[0], array.astype('<f4').tobytes(), buf_type=gdal.GDT_Float32)
    ds.FlushCache()
    return ds


def test_native_grid_holes_mask_extent_and_cap_are_preserved(tmp_path):
    gdal = pytest.importorskip('osgeo.gdal')
    y, x = np.mgrid[:72, :68]
    array = (300. + .02*x - .01*y).astype(np.float32)
    array[22:30, 31:36] = -9999.
    array[:3] = -9999.
    g = (-13., .25, 0., 17., 0., -.25)
    source = make_dsm(tmp_path/'source.tif', array, g)
    before_mask = source.GetRasterBand(1).GetMaskBand().ReadRaster()
    delta = np.full((18, 17), 10.)
    receipt = apply_native(source, tmp_path/'out.tif', delta, (-13., 1., 0., 17., 0., -1.), taper_m=1., cap_m=3.)
    result = gdal.Open(str(tmp_path/'out.tif'))
    out = np.frombuffer(result.GetRasterBand(1).ReadRaster(buf_type=gdal.GDT_Float32), '<f4').reshape(array.shape)
    valid = array != -9999.
    assert result.GetGeoTransform() == g
    assert result.RasterXSize == source.RasterXSize and result.RasterYSize == source.RasterYSize
    assert result.GetRasterBand(1).GetMaskBand().ReadRaster() == before_mask
    np.testing.assert_array_equal(out[~valid], array[~valid])
    assert np.max(abs(out[valid].astype(float) - array[valid])) <= 3.
    assert receipt['native_changed_pixels'] > 0
    assert out[30, 34] - array[30, 34] < out[40, 34] - array[40, 34]


@pytest.mark.parametrize('explicit_mask', [False, True])
def test_cli_receipt_identity_idempotence_and_output_tamper(tmp_path, monkeypatch, explicit_mask):
    from scene_recon.region.terrain_height_prior import TerrainHeightPrior
    pytest.importorskip('osgeo.gdal')
    y, x = np.mgrid[:80, :84]
    array = (10. + .01*x - .02*y).astype(np.float32)
    array[21:25, 30:35] = -9999.
    source = make_dsm(tmp_path/'source.tif', array, (0., .5, 0., 40., 0., -.5))
    if explicit_mask:
        from osgeo import gdal
        source.CreateMaskBand(gdal.GMF_PER_DATASET)
        mask = np.full(array.shape, 255, np.uint8)
        mask[10:15, 15:20] = 0
        source.GetRasterBand(1).GetMaskBand().WriteRaster(0, 0, array.shape[1], array.shape[0], mask.tobytes())
        source.FlushCache()
    expected_mask = source.GetRasterBand(1).GetMaskBand().ReadRaster()
    source = None
    terrain_path = tmp_path/'terrain.gpkg';terrain_path.write_bytes(b'bound synthetic terrain fixture')
    transform = tmp_path/'transform.json';transform.write_text('{"mesh_to_global_utm_translation":[1000,2000,100]}')
    terrain = TerrainHeightPrior(np.full((100, 100), 100., np.float32), (950., 1., 0., 2090., 0., -1.), -9999., 10., 0., {})
    monkeypatch.setattr(TerrainHeightPrior, 'from_gpkg', classmethod(lambda cls, *a, **k: terrain))
    args = argparse.Namespace(dsm=tmp_path/'source.tif', terrain_gpkg=terrain_path,
        transform_json=transform, output=tmp_path/'output.tif', receipt=tmp_path/'output.json',
        crs='EPSG:32636', spacing_m=1., sigma_xy_m=4., sigma_residual_m=3.,
        max_correction_m=3., edge_jump_m=3., taper_m=2., workers=1, dtm_height_offset_m=0.)
    first = run(args)
    assert first['complete'] and first['native']['native_missing_values_preserved']
    assert run(args) == first
    from osgeo import gdal
    result = gdal.Open(str(args.output))
    assert result.GetRasterBand(1).GetMaskBand().ReadRaster() == expected_mask
    result = None
    assert not Path(str(args.output) + '.msk').exists()
    assert first['identity']['runtime']['gdal']
    args.sigma_xy_m = 5.
    with pytest.raises(ValueError, match='identity changed'):
        run(args)
    args.sigma_xy_m = 4.
    with args.output.open('ab') as stream:
        stream.write(b'tampering')
    with pytest.raises(ValueError, match='missing or modified'):
        run(args)


def test_cli_refuses_to_overwrite_input_before_opening_gdal(tmp_path):
    pytest.importorskip('osgeo.gdal')
    args = argparse.Namespace(dsm=tmp_path/'source', terrain_gpkg=tmp_path/'terrain',
        transform_json=tmp_path/'origin', output=tmp_path/'source', receipt=tmp_path/'receipt')
    with pytest.raises(ValueError, match='separate'):
        run(args)
    args.output = args.receipt
    with pytest.raises(ValueError, match='separate'):
        run(args)
