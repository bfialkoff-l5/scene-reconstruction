"""Reject corrupted cloud policy outputs before staging native reconstruction."""
import json
from types import SimpleNamespace
import pytest
from scene_recon.region.dense_cloud_derivative import run
from scene_recon.region.odm import FROZEN

def test_corrupted_policy_does_not_clone_or_change_geometry(tmp_path):
 source=tmp_path/'source';parent=tmp_path/'parent'
 for root in [source,parent/'dense/odm_input']:
  for name in FROZEN:
   p=root/'opensfm'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('immutable geometry')
 consensus=tmp_path/'consensus';consensus.mkdir();(consensus/'rescue.ply').write_text('corrupted cloud')
 (consensus/'export.json').write_text(json.dumps(dict(outputs={'rescue.ply':'wrong hash'})))
 output=tmp_path/'output'
 with pytest.raises(ValueError,match='receipt mismatch'):
  run(SimpleNamespace(output=output,checkpoint=source,parent_dense=parent,consensus=consensus,policy='rescue'))
 assert not (output/'dense').exists()
 assert (source/'opensfm/reconstruction.json').read_text()=='immutable geometry'
