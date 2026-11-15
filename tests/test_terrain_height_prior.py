import numpy as np
import pytest
from scene_recon.region.terrain_height_prior import TerrainHeightPrior


def model(array=None, **kw):
    return TerrainHeightPrior(np.array([[0., 10.], [20., 30.]]) if array is None else array,
                              (100., 2., 0., 200., 0., -4.), -9999.,
                              kw.get('sigma',10.), kw.get('offset',3.), {})


def test_pixel_centers_and_interpolation():
    t=model()
    assert t.height([101.,198.])==3.
    assert t.height([102.,196.])==18.


def test_independent_xy_and_z_prior_with_global_origin():
    target,sigma,use_z=model().prior([102.,196.],np.array([100.,190.,5.]),1.25)
    np.testing.assert_allclose(target,[2.,6.,13.])
    np.testing.assert_allclose(sigma,[1.25,1.25,10.])
    assert use_z


def test_bad_uncertainty_nodata_and_coverage_fail_closed():
    with pytest.raises(ValueError):model(sigma=0)
    with pytest.raises(ValueError):model().height([1000.,196.])
    with pytest.raises(ValueError):model(np.array([[0.,-9999.],[20.,30.]])).height([102.,196.])
