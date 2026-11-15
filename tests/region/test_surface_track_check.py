import numpy as np
from scene_recon.region.surface_track_check import select_tracks, residuals


def test_sample_is_deterministic_and_preserves_multiview_observations():
    graph=[(name,['p','q'],np.array([[0.,0.],[.1,0.]])) for name in ('a','b','c')]
    windows=[dict(name='one',bounds_utm=[0,0,10,10])]
    xyz={'p':[1.,2.,3.],'q':[50.,50.,3.]}
    a=select_tracks(graph,xyz,np.zeros(3),windows)
    b=select_tracks(list(reversed(graph)),xyz,np.zeros(3),windows)
    assert a==b and len(a)==1 and a[0]['point']=='p' and len(a[0]['views'])==3
    assert select_tracks(graph[:2],xyz,np.zeros(3),windows)==[]


def test_cross_view_residual_detects_surface_depth_error():
    from opensfm import types,pygeometry
    rec=types.Reconstruction();camera=pygeometry.Camera.create_perspective(1.,0.,0.)
    camera.id='cam';camera.width=1920;camera.height=1080;rec.add_camera(camera)
    shot=rec.create_shot('other','cam');shot.pose.set_origin(np.array([1.,0.,0.]))
    xyz=np.array([0.,0.,10.]);observed=shot.project(xyz)
    exact=residuals(shot,xyz,xyz,observed)
    assert exact['surface_error_px']==exact['track_error_px']==0.
    wrong=residuals(shot,xyz,np.array([0.,0.,5.]),observed)
    assert abs(wrong['surface_error_px']-192.)<1e-8
    assert wrong['surface_to_track_shift_px']==wrong['surface_error_px']
    assert residuals(shot,xyz,np.array([0.,0.,-1.]),observed) is None
