import numpy as np
from scene_recon.region.fitted_export import maximum_ray_angle_deg


def test_far_parallel_rays_fail_native_one_degree_requirement():
    assert maximum_ray_angle_deg([0,0,100], [[-5,0,0],[5,0,0]])>5.
    assert maximum_ray_angle_deg([0,0,1e8], [[-5,0,0],[5,0,0]])<1.
    assert maximum_ray_angle_deg([0,0,100], [[0,0,0]])==0.


def test_parallax_is_invariant_to_world_rotation_and_translation():
    point=np.array([1.,2.,100.]);centers=np.array([[-10.,1.,0.],[10.,-1.,2.]])
    q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    np.testing.assert_allclose(maximum_ray_angle_deg(point,centers),
        maximum_ray_angle_deg(q@point+[100,200,300],centers@q.T+[100,200,300]),atol=1e-10)
