import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scene_recon.region import cache
from scene_recon.region.selection import digest_file


def make_runs(tmp_path,monkeypatch):
    donor=tmp_path/'donor';run=tmp_path/'consumer';source=donor/'sparse/initial/dataset';target=run/'dataset'
    for p in [source/'features',source/'matches',donor/'selection',donor/'stages',target,run/'images']:p.mkdir(parents=True,exist_ok=True)
    def write(path,value):path.write_text(json.dumps(value))
    provenance=dict(image_digest='image',python='3.12',packages={'cv2':'4'},native_manifest={'module_sha256':'module'},raw_inventory={'video':'same'})
    for p,identity in [(donor,'producer'),(run,'consumer')]:write(p/'mission.json',dict(identity=identity,provenance=provenance))
    rows=[];hashes={}
    for name in ['a.png','b.png']:
        image=run/'images'/name;image.write_bytes(name.encode());oldimage=donor/name;oldimage.write_bytes(name.encode());row=dict(name=name,image_path=str(image),image_sha256=digest_file(image),camera={'K':[1]});rows.append(row);hashes[str(oldimage)]=row['image_sha256']
        (source/'features'/(name+'.features.npz')).write_bytes(b'raw descriptors');(source/'matches'/(name+'_matches.pkl.gz')).write_bytes(b'raw verified matches')
    oldrows=[dict(r,image_path=str(donor/r['name'])) for r in rows];write(donor/'selection/selection.json',dict(rows=oldrows));write(donor/'pairs.json',[['a.png','b.png']]);write(donor/'stages/sparse-initial.json',dict(status='complete',identity='stage',result={'dataset_path':str(source)}));write(donor/'stages/selection.json',dict(status='complete',output_sha256=hashes))
    for folder in [source,target]:write(folder/'extractor.json',{'hash':'extractor'});write(folder/'camera_models.json',{'brown':'raw'})
    (source/'reconstruction.json').write_text('NEVER IMPORT');(source/'tracks.csv').write_text('NEVER IMPORT');config={'feature_type':'DSPSIFT','lowes_ratio':.8};monkeypatch.setattr(cache,'_effective_config',lambda _:config)
    return donor,run,SimpleNamespace(data_path=str(target),config=config),rows,[['a.png','b.png']]


def test_cache_copies_only_raw_artifacts_and_hashes(tmp_path,monkeypatch):
    donor,run,data,rows,pairs=make_runs(tmp_path,monkeypatch);result=cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor);target=Path(data.data_path)
    assert result['enabled'] and result['artifacts']==4;assert not (target/'reconstruction.json').exists();assert not (target/'tracks.csv').exists()
    manifest=json.loads(Path(result['manifest_path']).read_text());assert manifest['producer']['identity']=='producer';assert manifest['geometry_imported'] is False;assert len(manifest['artifacts'])==4;assert manifest['required_outputs']==result['required_outputs'];assert all(Path(p).is_file() for p in manifest['required_outputs'])
    src=donor/'sparse/initial/dataset/features/a.png.features.npz';(target/'features/a.png.features.npz').write_bytes(b'changed consumer');assert src.read_bytes()==b'raw descriptors'
    assert cache.reuse_raw_matches(run,data,rows,pairs)['enabled'] is False


@pytest.mark.parametrize('change',['image','camera','pairs','config','runtime','artifact'])
def test_cache_fails_closed(tmp_path,monkeypatch,change):
    donor,run,data,rows,pairs=make_runs(tmp_path,monkeypatch)
    if change=='image':Path(rows[0]['image_path']).write_bytes(b'changed')
    if change=='camera':rows[0]['camera']={'K':[2]}
    if change=='pairs':pairs=[]
    if change=='config':data.config={'feature_type':'OTHER'}
    if change=='runtime':
        p=run/'mission.json';v=json.loads(p.read_text());v['provenance']['image_digest']='other';p.write_text(json.dumps(v))
    if change=='artifact':(donor/'sparse/initial/dataset/features/a.png.features.npz').unlink()
    with pytest.raises(ValueError):cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
    assert not (Path(data.data_path)/'features').exists()


def test_completed_import_is_idempotent_and_tamper_fails(tmp_path,monkeypatch):
    donor,run,data,rows,pairs=make_runs(tmp_path,monkeypatch)
    first=cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
    def no_copy(*args,**kwargs):raise AssertionError('Completed resume must not recopy artifacts')
    monkeypatch.setattr(cache.shutil,'copyfile',no_copy)
    second=cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
    assert first==second
    Path(first['required_outputs'][1]).write_bytes(b'tampered descriptor')
    with pytest.raises(ValueError,match='hash changed'):cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)


def test_interrupted_partial_import_recovers_only_owned_temporaries(tmp_path,monkeypatch):
    donor,run,data,rows,pairs=make_runs(tmp_path,monkeypatch);original=cache.shutil.copyfile;calls=[]
    def interrupted(src,dst):
        calls.append(str(dst))
        if len(calls)==2:
            Path(dst).write_bytes(b'interrupted partial bytes');raise OSError('simulated interrupted transfer')
        return original(src,dst)
    monkeypatch.setattr(cache.shutil,'copyfile',interrupted)
    with pytest.raises(OSError):cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
    feature=Path(data.data_path)/'features/a.png.features.npz';assert feature.exists();before=feature.stat().st_mtime_ns
    assert list(feature.parent.glob('*.region-cache.tmp'))
    monkeypatch.setattr(cache.shutil,'copyfile',original)
    result=cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
    assert result['artifacts']==4;assert feature.stat().st_mtime_ns==before;assert not list(feature.parent.glob('*.tmp'))


def test_partial_import_unknown_file_and_manifest_tamper_fail(tmp_path,monkeypatch):
    donor,run,data,rows,pairs=make_runs(tmp_path,monkeypatch);folder=Path(data.data_path)/'features';folder.mkdir();unknown=folder/'unrelated.tmp';unknown.write_bytes(b'preserve')
    with pytest.raises(ValueError,match='Unknown'):cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
    assert unknown.read_bytes()==b'preserve';unknown.unlink()
    result=cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor);manifest=Path(result['manifest_path']);record=json.loads(manifest.read_text());record['producer']['identity']='changed';manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='manifest differs'):cache.reuse_raw_matches(run,data,rows,pairs,donor_run=donor)
