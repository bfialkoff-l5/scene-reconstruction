import numpy as np
import pytest
from scene_recon.region.scan_bundle import horizontal_seed, verify_xy_only


def test_native_feature_uncertainty_preserves_frozen_membership_and_alignment():
    from types import SimpleNamespace
    from scene_recon.region.scan_bundle import photographic_uncertainties
    observations={'a':SimpleNamespace(scale=.002), 'b':SimpleNamespace(scale=.008),
                  'excluded':SimpleNamespace(scale=0.)}
    tracks=SimpleNamespace(get_shot_observations=lambda name:observations)
    graph=[('shot', ['b', 'a'], np.zeros((2,2)))]
    values, report=photographic_uncertainties(graph,tracks,'native-feature',.004)
    np.testing.assert_array_equal(values[0],[.008,.002])
    uniform, legacy=photographic_uncertainties(graph,tracks,'uniform',.004)
    np.testing.assert_array_equal(uniform[0],[.004,.004])
    assert report['observations']==legacy['observations']==2
    assert report['ordered_sha256']!=legacy['ordered_sha256']
    assert report==photographic_uncertainties(graph,tracks,'native-feature',.004)[1]
    for invalid in (0.,-1.,float('nan'),float('inf')):
        observations['a'].scale=invalid
        with pytest.raises(ValueError,match='positive and finite'):
            photographic_uncertainties(graph,tracks,'native-feature',.004)


def test_image_metrics_handle_a_registered_shot_without_retained_observations():
    from opensfm import types,pygeometry
    from scene_recon.region.scan_bundle import image_errors
    rec=types.Reconstruction()
    camera=pygeometry.Camera.create_perspective(1.,0.,0.)
    camera.id='cam';camera.width=1920;camera.height=1080
    rec.add_camera(camera)
    rec.create_shot('valid','cam');rec.create_shot('empty','cam')
    rec.create_point('p',np.array([0.,0.,1.]))
    graph=[('empty',[],np.empty((0,2))),('valid',['p'],np.array([[0.,0.]]))]
    result=image_errors(rec,graph)
    assert result['n']==1 and result['mean_px']==0.
    with pytest.raises(ValueError,match='No retained photographic observations'):
        image_errors(rec,graph[:1])


def test_native_scan_prior_omits_altitude():
    verify_xy_only()


def test_local_utm_seed_matches_global_transform_without_height_or_scale_change():
    origin = np.array([664000., 3492000., 0.])
    pivot = np.array([664591., 3492693.])
    audit = {'horizontal_transform': dict(yaw_deg=.25, translation_east_m=-2.,
              translation_north_m=3., pivot_utm_xy=pivot.tolist())}
    q, offset = horizontal_seed(audit, origin)
    points = np.array([[10., 20., 150.], [100., 200., 170.]])
    transformed = points @ q.T + offset
    expected_global = (points[:, :2] + origin[:2] - pivot) @ q[:2, :2].T + pivot + [-2., 3.]
    np.testing.assert_allclose(transformed[:, :2] + origin[:2], expected_global)
    np.testing.assert_array_equal(transformed[:, 2], points[:, 2])
    np.testing.assert_allclose(np.linalg.norm(transformed[1]-transformed[0]),
                               np.linalg.norm(points[1]-points[0]))


def test_candidate_coordinate_snapshot_preserves_pose_center_on_roundtrip():
    from opensfm import types, pygeometry
    from scene_recon.region.scan_fast import apply_affine
    rec = types.Reconstruction()
    camera = pygeometry.Camera.create_perspective(1.,0.,0.); camera.id='cam'
    rec.add_camera(camera)
    shot = rec.create_shot('shot','cam')
    shot.pose.rotation = np.array([.2,-.1,.3])
    shot.pose.set_origin(np.array([10.,-20.,150.]))
    rec.create_point('p',np.array([15.,20.,50.]))
    original_center = np.array(shot.pose.get_origin())
    original_rotation = np.array(shot.pose.get_rotation_matrix())
    affine = np.eye(4)
    theta=.015
    q=np.array([[np.cos(theta),-np.sin(theta),0.], [np.sin(theta),np.cos(theta),0.], [0.,0.,1.]])
    affine[:3,:3]=q@np.diag([.9996,.9996,1.])
    affine[:3,3]=[12.,5.,0.]
    apply_affine(rec,affine)
    np.testing.assert_allclose(shot.pose.get_origin(),affine[:3,:3]@original_center+affine[:3,3])
    apply_affine(rec,np.linalg.inv(affine))
    np.testing.assert_allclose(shot.pose.get_origin(),original_center,atol=1e-10)
    np.testing.assert_allclose(shot.pose.get_rotation_matrix(),original_rotation,atol=1e-10)
    np.testing.assert_allclose(rec.points['p'].coordinates,[15.,20.,50.],atol=1e-10)
