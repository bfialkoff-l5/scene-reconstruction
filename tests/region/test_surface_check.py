import numpy as np
from scene_recon.region.surface_check import Surface


def test_nearest_forward_surface_hit_and_misses():
    triangle=np.array([[-2.,-2.,0.],[2.,-2.,0.],[0.,2.,0.]])
    surface=Surface(np.array([triangle,triangle+[0,0,1]]),leaf_size=1)
    np.testing.assert_allclose(surface.intersect([0,0,3],[0,0,-2]),[0,0,1])
    assert surface.intersect([0,0,3],[0,0,1]) is None
    assert surface.intersect([10,0,3],[0,0,-1]) is None
    assert surface.intersect([0,0,3],[1,0,0]) is None


def test_oblique_ray_measures_along_view_xy_displacement():
    triangle=np.array([[-20.,-20.,0.],[20.,-20.,0.],[0.,20.,0.]])
    surface=Surface([triangle])
    np.testing.assert_allclose(surface.intersect([0,0,10],[.5,0,-1]),[5,0,0])
