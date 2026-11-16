from scene_recon.region.keyframe_expansion import AnchoredUnion


def test_distinct_old_landmarks_never_merge_through_new_observations():
    u=AnchoredUnion();u.add('old-a',{'image-a':1},'11');u.add('old-b',{'image-b':2},'22');u.add('new',{'new-image':3})
    assert u.union('old-a','new')
    assert not u.union('new','old-b')
    assert u.find('old-a')!=u.find('old-b')


def test_track_cannot_gain_two_features_from_one_image():
    u=AnchoredUnion();u.add('a',{'image':1});u.add('b',{'image':2});assert not u.union('a','b')


def test_new_tracklets_can_connect_and_acquire_one_stable_landmark_id():
    u=AnchoredUnion();u.add('a',{'first':1});u.add('b',{'second':2});u.add('c',{'third':3});u.add('old',{'fourth':4},'stable-id')
    assert u.union('a','b') and u.union('b','c') and u.union('c','old')
    root=u.find('old');assert u.anchor[root]=='stable-id';assert u.owners[root]=={'first':1,'second':2,'third':3,'fourth':4}


def test_repeated_edges_are_idempotent_and_no_owner_is_lost():
    u=AnchoredUnion();u.add('a',{'one':1},'old');u.add('b',{'two':2});assert u.union('a','b') and u.union('a','b');assert len(u.owners[u.find('a')])==2


def test_native_growth_recovers_hidden_landmarks_and_then_a_bridge_camera(tmp_path):
    """Second candidate cannot localize until the first triangulates new terrain."""
    import json
    import numpy as np
    from opensfm import dataset,types,pygeometry,pymap,io
    from scene_recon.region.keyframe_expansion import grow
    root=tmp_path/'experiment';root.mkdir();seed=root/'seed';seed.mkdir();probe=root/'probe';probe.mkdir()
    for folder in [seed,probe]:
        (folder/'config.yaml').write_text('optimize_camera_parameters: false\nbundle_use_gps: false\nbundle_use_gcp: false\nbundle_use_rotation_prior: false\ntriangulation_type: ROBUST\nprocesses: 1\n')
        (folder/'reference_lla.json').write_text(json.dumps(dict(latitude=31.,longitude=35.,altitude=0.)))
    camera=pygeometry.Camera.create_brown(.9,1.,np.zeros(2),np.zeros(5));camera.id='synthetic';camera.width=1000;camera.height=600
    rec=types.Reconstruction();rec.add_camera(camera);rotation=np.diag([1.,-1.,-1.]);centers={'orphan':np.array([30.,30.,60.]),'old-a':np.array([0.,0.,60.]),'old-b':np.array([15.,0.,65.]),'new-a':np.array([0.,10.,63.]),'new-b':np.array([12.,10.,66.])}
    for folder in [seed,probe]:(folder/'image_list.txt').write_text(''.join(str(folder/name)+'\n' for name in centers))
    for name in ['old-a','old-b']:rec.create_shot(name,camera.id,pygeometry.Pose(rotation,-rotation@centers[name]))
    rng=np.random.default_rng(7);points=np.c_[rng.uniform(-15,15,88),rng.uniform(-12,12,88),rng.uniform(0,3,88)];tracks=pymap.TracksManager()
    for i,point in enumerate(points):
        tid=str(i)
        if i<64:rec.create_point(tid,point)
        names=['old-a','old-b','new-a']+(['new-b'] if i<20 else []) if i<64 else ['old-a','new-a','new-b']
        for name in names:
            uv=camera.project(rotation@(point-centers[name]));tracks.add_observation(name,tid,pymap.Observation(*map(float,uv),.005,100,100,100,i,pymap.Observation.NO_SEMANTIC_VALUE,pymap.Observation.NO_SEMANTIC_VALUE))
    raw=io.reconstructions_to_json([rec]);(seed/'reconstruction.json').write_text(json.dumps(raw));(probe/'camera_models.json').write_text(json.dumps(raw[0]['cameras']));(probe/'exif').mkdir()
    for name in centers:(probe/'exif'/(name+'.exif')).write_text(json.dumps(dict(camera='synthetic',orientation=1,capture_time=0.,gps=dict(latitude=31.,longitude=35.,altitude=60.,dop=10.))))
    tracks.write_to_file(str(probe/'tracks.csv'));(root/'plan.json').write_text(json.dumps(dict(origin_utm=[0,0,0])));(root/'candidate-rows.json').write_text(json.dumps([dict(name=name,retrieval_center_utm=centers[name].tolist()) for name in ['new-a','new-b','orphan']]));spec=root/'spec.json';spec.write_text(json.dumps(dict(fitted_dataset=str(seed),plan=str(root/'plan.json'))))
    grow(spec,root)
    result=json.loads((root/'growth.json').read_text());grown=json.loads((probe/'grown-reconstruction.json').read_text())[0]
    assert result['localized_candidates']==2 and result['new_points']==24 and result['unlocalized_candidates']==1
    assert set(grown['shots'])==set(centers)-{'orphan'}
    for name in set(centers)-{'orphan'}:
        pose=io.reconstructions_from_json([grown])[0].shots[name].pose
        np.testing.assert_allclose(pose.get_origin(),centers[name],atol=1e-5)
