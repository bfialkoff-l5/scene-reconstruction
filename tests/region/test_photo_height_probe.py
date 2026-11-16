import numpy as np
from scene_recon.region.photo_height_probe import plane_sweep,project_perspective,correlation,choose_height,evaluate_fold


def test_plane_sweep_preserves_reference_pixels_and_intersects_sloping_planes():
    C=np.array([0.,0.,100.]);R=np.diag([1.,-1.,-1.]);uv=np.array([[40.,45.],[50.,50.],[60.,55.]])
    directions=np.c_[(uv[:,0]-50)/100.,-(uv[:,1]-50)/100.,-np.ones(3)]
    normal=np.array([-.1,.2,1.]);anchor=np.array([0.,0.,3.]);offsets=np.array([-3.,0.,5.])
    world=plane_sweep(C,directions,anchor,normal,offsets)
    np.testing.assert_allclose((world-anchor)@normal,np.broadcast_to(offsets[:,None],(3,3)),atol=1e-12)
    np.testing.assert_allclose(project_perspective(world,C,R,101,101,100/101),np.broadcast_to(uv,(3,3,2)),atol=1e-12)


def test_native_projection_convention_matches_opensfm():
    from opensfm import pygeometry,features
    cam=pygeometry.Camera.create_perspective(1.12,0.,0.);cam.width=1920;cam.height=1080
    xyz=np.random.default_rng(5).normal(size=(100,3));xyz[:,2]=abs(xyz[:,2])+2
    expected=features.denormalized_image_coordinates(np.array([cam.project(p) for p in xyz]),cam.width,cam.height)
    actual=project_perspective(xyz,np.zeros(3),np.eye(3),cam.width,cam.height,cam.focal)
    np.testing.assert_allclose(actual,expected,atol=1e-10)


def test_synthetic_textured_ground_recovers_height_in_another_view():
    C=np.array([0.,0.,100.]);R=np.diag([1.,-1.,-1.]);u,v=np.meshgrid(np.arange(-8,9),np.arange(-8,9));rays=np.c_[u.ravel()/100.,-v.ravel()/100.,-np.ones(289)]
    offsets=np.arange(-10.,10.1,.5);world=plane_sweep(C,rays,np.array([0.,0.,3.]),[0,0,1],offsets)
    true=plane_sweep(C,rays,[0,0,0],[0,0,1],[0])[0]
    def texture(p):return 100+30*np.sin(3*p[...,0]+.17*p[...,1])+30*np.cos(1.1*p[...,0]-2.3*p[...,1])+30*np.sin(.7*p[...,0]+4.7*p[...,1])
    source=texture(true);curves=[]
    for target in [np.array([35.,15.,100.]),np.array([-30.,20.,100.])]:
        pixels=project_perspective(world,target,R,101,101,100/101)
        target_rays=np.concatenate([(pixels[...,:1]-50)/100.,-(pixels[...,1:]-50)/100.,-np.ones((*pixels.shape[:-1],1))],-1)
        on_ground=target+target_rays*100
        curves.append(np.array([correlation(source,texture(p)) for p in on_ground]))
    for curve in curves:
        assert offsets[np.nanargmax(curve)]==-3.
        assert curve[np.argmin(abs(offsets+3))]>.999999
    assert choose_height(offsets,curves[:1])['accepted']
    fold=evaluate_fold(offsets,{'a':curves[0],'b':curves[1]},'b')
    assert fold['accepted'] and fold['height_agreement'] and fold['heldout_gain']>.1


def test_withheld_conflicting_view_is_not_used_to_choose_height():
    x=np.arange(-20.,20.1,.5);train=.1+.8*np.exp(-.5*((x+3)/1.)**2);good=.1+.8*np.exp(-.5*((x+3)/1.5)**2);bad=.1+.8*np.exp(-.5*((x-5)/3.)**2)
    a=evaluate_fold(x,{'train':train,'heldout':good},'heldout');b=evaluate_fold(x,{'train':train,'heldout':bad},'heldout')
    assert a['accepted'] and b['accepted'] and a['best_offset_m']==b['best_offset_m']==-3
    assert a['height_agreement'] and not b['height_agreement']
    assert b['heldout_gain']<0 and b['height_disagreement_m']==8.


def test_repeated_texture_and_uninformative_curves_fail_closed():
    x=np.arange(-20.,20.1,.5)
    for y in [.5+.4*np.cos(np.pi*x),np.full(len(x),.8)]:assert not choose_height(x,[y])['accepted']
    assert choose_height(x,[np.exp(-.5*((x-20)/2)**2)])['reason']=='search_boundary'
    assert np.isnan(correlation(np.ones(17),np.ones(17)))


def test_missing_withheld_patch_retains_accepted_training_case():
    x=np.arange(-20.,20.1,.5);train=.1+.8*np.exp(-.5*((x+3)/1.)**2)
    fold=evaluate_fold(x,{'train':train,'heldout':np.full(len(x),np.nan)},'heldout')
    assert fold['accepted'] and fold['validation_missing']=='heldout_patch_missing'
