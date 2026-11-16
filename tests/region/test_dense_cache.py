import json,struct
import pytest
from pathlib import Path
from scene_recon.region import dense_cache
from scene_recon.region.dense_cache import pack,restore,sha

def fixture(tmp_path):
 (tmp_path/'result.json').write_text(json.dumps(dict(geometry_unchanged=True,identity={'arm_sha256':'matched'})))
 directory=tmp_path/'dense/odm_input/opensfm/undistorted/openmvs/depthmaps';directory.mkdir(parents=True)
 payload=struct.pack('<2sBBIIIIff',b'DR',1,0,10,10,10,10,1.,100.)+b'lossless data'*1000
 p=directory/'depth0000.dmap';p.write_bytes(payload)
 return p,payload

def test_pack_restore_is_lossless_and_repeatable(tmp_path):
 p,payload=fixture(tmp_path);first=pack(tmp_path);assert not p.exists()
 assert first['depth_bounds']['maximum_far_m']==100
 assert pack(tmp_path)['files']==first['files']
 assert restore(tmp_path)==1 and p.read_bytes()==payload
 assert restore(tmp_path)==1
 assert pack(tmp_path)['files']==first['files'] and not p.exists()

def test_changed_archive_never_replaces_working_data(tmp_path):
 p,payload=fixture(tmp_path);pack(tmp_path);restore(tmp_path)
 archive=tmp_path/'cache/depthmaps/depth0000.dmap.gz';archive.write_bytes(b'corrupt')
 with pytest.raises(ValueError,match='cache changed'):restore(tmp_path)
 assert p.read_bytes()==payload

def test_unfinished_run_is_not_pruned(tmp_path):
 p,payload=fixture(tmp_path);(tmp_path/'result.json').write_text('{}')
 with pytest.raises(ValueError,match='completed matched'):pack(tmp_path)
 assert p.read_bytes()==payload

def test_verified_cache_and_receipt_are_synced_before_working_copy_removal(tmp_path,monkeypatch):
 p,payload=fixture(tmp_path);syncs=[];original=Path.unlink
 def fsync(fd):syncs.append(fd)
 def unlink(path,*args,**kwargs):
  if path==p:
   assert len(syncs)>=4
   assert (tmp_path/'cache/depth-cache.json').exists()
   assert (tmp_path/'cache/depthmaps/depth0000.dmap.gz').exists()
  return original(path,*args,**kwargs)
 monkeypatch.setattr(dense_cache.os,'fsync',fsync);monkeypatch.setattr(Path,'unlink',unlink)
 pack(tmp_path)
