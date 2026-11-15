import numpy as np
from scene_recon.region.surface_check import Surface
from scene_recon.region.scan_surface_audit import intersections


def test_all_intersections_distinguish_occluding_and_far_surfaces_and_merge_shared_edge():
    triangles=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],
                        [[1.,1.,0.],[0.,1.,0.],[1.,0.,0.]],
                        [[0.,0.,-10.],[1.,0.,-10.],[0.,1.,-10.]]])
    surface=Surface(triangles,leaf_size=1)
    hits=intersections(surface,np.array([.5,.5,20.]),np.array([0.,0.,-1.]))
    assert len(hits)==2
    np.testing.assert_allclose([h[0] for h in hits],[20.,30.])
    np.testing.assert_allclose(surface.intersect([.5,.5,20.],[0.,0.,-1.]),[.5,.5,0.])
    assert intersections(surface,np.array([2.,2.,20.]),np.array([0.,0.,-1.]))==[]
    assert intersections(surface,np.array([.2,.2,20.]),np.array([0.,0.,1.]))==[]
