"""Contracts most likely to silently regress the accepted recipe."""
import json
from pathlib import Path
import pytest
from scene_recon.region.schema import load_mission
from scene_recon.region.odm import camera_seed, command, clone_dataset, FROZEN
from scene_recon.region.odm_delivery import clean_obj
from scene_recon.region.preflight import sha256

PROFILE=Path(__file__).parents[2]/'docs/profiles/eitan-odm-v1.json'


def test_mission_is_same_recipe_for_one_or_many_flights(tmp_path):
    many=load_mission(PROFILE)
    raw=json.loads(PROFILE.read_text());raw['flight_ids']=raw['flight_ids'][:1]
    p=tmp_path/'mission.json';p.write_text(json.dumps(raw));one=load_mission(p)
    assert one['recipe']==many['recipe']
    assert one['selection']==many['selection']
    assert one['execution']['max_initial_images'] is None
    assert load_mission(p,smoke=True)['execution']['max_initial_images']==30
    raw['refinement']={'max_outer_rounds':2};p.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='Unsupported ODM'):
        load_mission(p)


def test_recipe_refuses_per_flight_calibration_and_uncapped_dense(tmp_path):
    for changed in ({'camera_sharing':'per_flight'},{'depth_max_dimension':1920},{'automatic_growth':True},{'depth_max_dimension':640}):
        raw=json.loads(PROFILE.read_text());raw['recipe']=changed
        p=tmp_path/'mission.json';p.write_text(json.dumps(raw))
        with pytest.raises(ValueError,match='accepted ODM recipe'):
            load_mission(p)


def test_seed_uses_lab_intrinsics_in_opensfm_normalized_convention():
    seed=camera_seed(dict(width=1920,height=1080,
                         K=[[2274.31688,0,945.863866],[0,2276.21216,493.567277],[0,0,1]],
                         D=[-.01915783,.12972421,-.01080202,-.00100774,.59895634]))
    assert list(seed)==['v2   1920 1080 brown 0.85']
    c=next(iter(seed.values()))
    assert c['focal_x']==pytest.approx(1.1845400416666665)
    # OpenSfM principal point is relative to ((w-1)/2, (h-1)/2), not (w/2, h/2).
    assert c['c_x']==pytest.approx((945.863866 - (1920 - 1) / 2) / 1920)
    assert c['c_y']==pytest.approx((493.567277 - (1080 - 1) / 2) / 1920)
    assert c['p1']==-.01080202 and c['k3']==.59895634


def test_native_commands_keep_shared_self_calibration_and_separate_depth():
    mission=load_mission(PROFILE)
    for mode in ('sparse','fast','depth','dense-products'):
        cmd=command(Path('/scratch/run/odm_input'),mission,mode)
        assert '--use-fixed-camera-params' not in cmd
        assert cmd[cmd.index('--matcher-neighbors')+1]=='64'
        assert cmd[cmd.index('--feature-quality')+1]=='high'
        assert ('--fast-orthophoto' in cmd)==(mode in ('sparse','fast'))
    assert command(Path('/scratch/input'),mission,'depth')[-4:]==['--rerun-from','openmvs','--end-with','openmvs']
    # Depth-cap monkey-patch retired with region-odm-v2 / stock ODM.
    import scene_recon.region.odm_native as odm_native
    assert not hasattr(odm_native, 'capped_source')
    assert not hasattr(odm_native, 'OPENMVS_SHA256')


def test_dataset_clone_never_shares_mutable_camera_files(tmp_path):
    source=tmp_path/'sparse/odm_input';source.mkdir(parents=True)
    for name in ('cameras.json','geo.txt','images.json','img_list.txt'):
        (source/name).write_text('{}')
    (source/'images').mkdir()
    for name in FROZEN:
        p=source/'opensfm'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
    (source/'opensfm/features').mkdir();(source/'opensfm/features/f').write_text('features')
    (source/'odm_georeferencing').mkdir();(source/'odm_georeferencing/coords.txt').write_text('CRS')
    hashes={name:sha256(source/'opensfm'/name) for name in FROZEN}
    target=tmp_path/'dense/odm_input'
    clone_dataset(source,target,hashes)
    assert (target/'opensfm/features').is_symlink()
    assert not (target/'opensfm/reconstruction.json').is_symlink()
    (target/'opensfm/reconstruction.json').write_text('changed')
    assert sha256(source/'opensfm/reconstruction.json')==hashes['reconstruction.json']
    with pytest.raises(RuntimeError,match='changed'):
        clone_dataset(source,target,hashes)


def test_mesh_cleanup_keeps_uv_normal_material_and_face_order(tmp_path):
    source=tmp_path/'model.obj';target=tmp_path/'delivered.obj'
    source.write_text('mtllib model.mtl\nv 99 99 99\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nusemtl mat\nf 2/1/1 3/1/1 4/1/1\n')
    report=clean_obj(source,target)
    assert report['removed_unreferenced_vertices']==1 and report['faces_preserved']==1
    assert 'f 1/1/1 2/1/1 3/1/1' in target.read_text()
    assert 'vt 0 0\nvn 0 0 1\nusemtl mat\n' in target.read_text()


def test_proven_launcher_caps_memory_omits_overlay_and_reuses_immutable_source(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scene_recon.region import runtime
    root=tmp_path/'source'
    for prefix in ('src','scripts','docs/profiles'):
        (root/prefix).mkdir(parents=True)
    (root/'src/a.py').write_text('version=1')
    config=tmp_path/'config';config.mkdir()
    raw=json.loads(PROFILE.read_text())
    raw['raw_root']=str(tmp_path/'raw')
    raw['runtime_reference']['bulk_output_root']=str(tmp_path/'bulk/region-runs')
    p=config/'mission.json';p.write_text(json.dumps(raw))
    monkeypatch.setattr(runtime,'ensure_runtime',lambda *_:pytest.fail('Experimental runtime must not be built'))
    calls=[]
    def native(args,**kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1 if args[1]=='inspect' else 0,stdout='')
    monkeypatch.setattr(runtime.subprocess,'run',native)
    runtime.launch(root,p,tmp_path/'bulk/region-runs/test')
    cmd=calls[-1]
    assert cmd[cmd.index('--memory')+1]=='40g'
    assert cmd[cmd.index('--memory-swap')+1]=='40g'
    assert not any('LD_PRELOAD=' in arg or 'native-mask-overlay' in arg for arg in cmd)
    assert not any(arg.startswith('HOME=') for arg in cmd)
    assert not any('/region-runtime/site' in arg for arg in cmd)
    assert any('source-snapshots/' in arg and arg.endswith(',readonly') for arg in cmd)
    # Stock ODM image pin (3.6.1-gpu supersedes never-published 3.6.0-gpu).
    assert any('opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1' in arg for arg in cmd)


def test_odm_stop_after_prepare_runs_prepare_and_skips_solve(tmp_path, monkeypatch):
    from scene_recon.region import cli, odm, selection
    from scene_recon.region.odm_schema import IMAGE

    raw = json.loads(PROFILE.read_text())
    raw['raw_root'] = str(tmp_path / 'raw')
    raw['runtime_reference']['bulk_output_root'] = str(tmp_path / 'bulk/region-runs')
    mission_path = tmp_path / 'mission.json'
    mission_path.write_text(json.dumps(raw))
    run_dir = tmp_path / 'run'

    monkeypatch.setenv('REGION_IMAGE_DIGEST', IMAGE)
    monkeypatch.setenv('REGION_SOURCE_DIGEST', 'test-source-sha')
    monkeypatch.delenv('LD_PRELOAD', raising=False)
    monkeypatch.setattr(odm, 'inventory', lambda m: {'flights': []})
    monkeypatch.setattr(odm, 'check_resources', lambda r, m: {'ok': True})

    events: list[str] = []
    monkeypatch.setattr(selection, 'prepare_selection', lambda r, m: (events.append('selection'), {'rows': [{'name': 'f0.png'}]})[1])
    monkeypatch.setattr(odm, 'prepare', lambda r, rows, m: (events.append('prepare'), {'dataset': str(r / 'sparse/odm_input')})[1])
    monkeypatch.setattr(odm, 'solve', lambda *a, **kw: pytest.fail('solve must not run with stop_after=prepare'))

    odm.execute(mission_path, run_dir, stop_after='prepare')
    assert events == ['selection', 'prepare']
    status = json.loads((run_dir / 'status.json').read_text())
    assert status['stage'] == 'prepare' and status['status'] == 'checkpoint'

    # CLI parser also accepts --stop-after prepare
    launched: dict = {}
    from scene_recon.region import runtime
    monkeypatch.setattr(runtime, 'launch', lambda root, m, r, **kw: launched.update(kw))
    monkeypatch.setattr('sys.argv', ['scene-recon-region', 'run', '--mission', str(mission_path), '--run', str(run_dir), '--stop-after', 'prepare'])
    cli.main()
    assert launched['stop_after'] == 'prepare'

