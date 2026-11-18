import json
import pytest
import numpy as np
from scene_recon.region.scan_recovery import pending_frames
from scene_recon.region.depth_neighbors import complement
from scene_recon.region.colmap_fixed import colmap_pixel,rectified_observation,ensure_stereo_output_dirs


def test_colmap_dense_output_layout_is_writable_and_idempotent(tmp_path):
    ensure_stereo_output_dirs(tmp_path)
    output=tmp_path/'stereo/depth_maps/completed.photometric.bin'
    output.write_bytes(b'preserved')
    ensure_stereo_output_dirs(tmp_path)
    assert output.read_bytes()==b'preserved'
    assert (tmp_path/'stereo/normal_maps').is_dir()
    assert (tmp_path/'stereo/consistency_graphs').is_dir()


def test_colmap_dense_output_layout_rejects_file_collision(tmp_path):
    (tmp_path/'stereo').mkdir()
    (tmp_path/'stereo/depth_maps').write_bytes(b'wrong layout')
    with pytest.raises(FileExistsError):
        ensure_stereo_output_dirs(tmp_path)
from scene_recon.region.depth_contradictions import veto


def test_recovery_selects_failed_and_absent_registered_frames_only(tmp_path):
    flight=tmp_path/'flights'/'flight';flight.mkdir(parents=True)
    (flight/'results.json').write_text(json.dumps({'1':{'status':'verified_candidate'},'2':{'status':'unresolved'},'99':{'status':'unresolved'}}))
    names=['flight__camera__000001.png.tif','flight__camera__000002.png.tif','flight__camera__000003.png.tif']
    result=pending_frames(names,tmp_path)
    assert [r['frame'] for r in result]==[2,3]
    assert [r['previous_status'] for r in result]==['unresolved','absent']


def test_complementary_views_enter_native_first_eight_without_losing_originals():
    centers=np.array([[np.sin(a),0,np.cos(a)] for a in np.linspace(0,1.5,12)])*100
    candidates=[dict(id=i,score=1.) for i in range(8,12)]
    selected,added=complement(candidates,list(range(8)),centers,np.zeros(3))
    assert len(selected)==len(set(selected))==12
    assert [i for i in selected if i<8]==list(range(8))
    assert len(set(selected[:8])&set(range(8,12)))==4
    assert {a['id'] for a in added}==set(range(8,12))


def test_no_unsupported_view_is_added():
    selected,added=complement([],list(range(3)),np.array([[0.,0,1],[1.,0,1],[2.,0,1]]),np.zeros(3))
    assert selected==[0,1,2] and added==[]


def test_colmap_pixel_center_convention():
    assert np.allclose(colmap_pixel([-.45,-.25],10,6),[.5,.5])
    assert np.allclose(colmap_pixel([0.,0.],10,6),[5.,3.])


def test_raw_brown_tracks_need_lens_mapping_before_rectified_export():
    from opensfm import pygeometry
    raw=pygeometry.Camera.create_brown(1.1,1.,[-.002,-.044],[-.1,.2,-.007,-.002,-.12])
    rect=pygeometry.Camera.create_perspective(1.1,0.,0.)
    xyz=np.array([.1,.05,1.])
    original=raw.project(xyz);expected=rect.project(xyz)
    actual=rectified_observation(raw,rect,original)
    assert np.linalg.norm((original-expected)*1920)>50
    np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)


def test_only_independent_repeated_free_space_evidence_can_veto():
    free=np.array([[100,0,0,0],[2,2,2,0],[2,2,2,0],[2,2,2,0]],dtype=int)
    agree=np.array([[0,0,0,0],[0,0,0,0],[2,2,2,0],[0,0,0,0]],dtype=int)
    assert veto(free,agree,np.array([False,False,False,True])).tolist()==[False,True,False,False]


def test_unknown_and_mixed_direction_evidence_retains_surface():
    free=np.array([[0,0,0],[2,2,2],[1,1,1]])
    agree=np.array([[0,0,0],[1,1,1],[0,0,0]])
    assert not veto(free,agree,np.zeros(3,bool)).any()


def test_custom_neighbors_require_valid_initial_depths():
    import pytest
    from scene_recon.region.dense_resolution import validate_initialization
    with pytest.raises(ValueError,match='baseline depth'):
        validate_initialization(dict(neighbors='neighbors.txt'))
    validate_initialization(dict(neighbors='neighbors.txt',initial_depths='depths'))
    validate_initialization(dict(max_resolution=960))


def test_shared_writable_pixel_cache_requires_isolation(tmp_path,monkeypatch):
    import pytest
    from scene_recon.region.scan_fast import require_safe_pixel_cache
    folder=tmp_path/'opensfm/undistorted/images';folder.mkdir(parents=True)
    with pytest.raises(ValueError,match='read-only'):
        require_safe_pixel_cache(tmp_path,False)
    require_safe_pixel_cache(tmp_path,True)
    monkeypatch.setattr('scene_recon.region.scan_fast.os.access',lambda *a:False)
    require_safe_pixel_cache(tmp_path,False)
