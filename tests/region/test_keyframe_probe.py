import cv2
import numpy as np
from scene_recon.region.keyframe_probe import camera_matrix,visibility,novel_gain,holdout_track
from scene_recon.region.refinement import project_pixels,trajectory_prediction


def test_brown_pixel_projection_matches_native_camera():
    from opensfm import pygeometry,features
    cam=pygeometry.Camera.create_brown(.9,1.01,np.array([.01,-.03]),np.array([-.1,.2,-.12,.001,-.002]));cam.width=1920;cam.height=1080
    d=dict(width=1920,height=1080,focal_x=.9,focal_y=.909,c_x=.01,c_y=-.03,k1=-.1,k2=.2,p1=.001,p2=-.002,k3=-.12)
    K,D=camera_matrix(d);xyz=np.random.default_rng(3).normal(size=(50,3));xyz[:,2]=abs(xyz[:,2])+2
    expected=features.denormalized_image_coordinates(np.array([cam.project(x) for x in xyz]),1920,1080)
    np.testing.assert_allclose(project_pixels(xyz,K,D),expected,atol=1e-9)


def test_view_visibility_uses_world_to_camera_and_front_facing_gate():
    C=np.array([[0.,0.,100.]]);R=np.array([np.diag([1.,-1.,-1.])]);K=np.array([[100.,0,50],[0,100,50],[0,0,1.]])
    visible,rays,distance=visibility(C,R,np.array([[0.,0.,0.],[1000,0,0],[0,0,200.]]),K,np.zeros(5),101,101)
    assert visible.tolist()==[[True,False,False]]
    np.testing.assert_allclose(rays[0,0],[0,0,1])


def test_adjacent_duplicate_rays_do_not_gain_support():
    assert novel_gain(np.array([0.,1.,2.,6.,12.]),np.zeros(5,bool)).tolist()==[0.,0.,0.,.5,1.]
    assert novel_gain(np.array([0.]),np.ones(1,bool))[0]==2.


def test_corrected_retrieval_interpolates_solved_global_positions():
    frames=np.arange(5);C=np.c_[frames,np.zeros((5,2))].astype(float);R=np.tile(np.eye(3),(5,1,1));shift=np.array([100.,-50.,3.])
    registered=[dict(frame=i,center_utm=(C[i]+shift).tolist(),rotation_cam_to_utm=np.eye(3).tolist()) for i in [0,4]]
    predicted,_,_=trajectory_prediction(frames,C,R,registered,60.)
    np.testing.assert_allclose(predicted,C+shift)
    np.testing.assert_allclose(C,np.c_[frames,np.zeros((5,2))])


def test_landmark_holdout_is_deterministic_and_disjoint():
    train={i for i in range(100) if not holdout_track(i)};held={i for i in range(100) if holdout_track(i)}
    assert not train&held and len(train|held)==100 and 20<len(held)<50
