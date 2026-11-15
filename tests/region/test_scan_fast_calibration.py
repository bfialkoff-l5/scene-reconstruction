import hashlib
import json
from types import SimpleNamespace
import pytest
from scene_recon.region.scan_fast import run


def test_calibration_change_cannot_reuse_baseline_rectified_pixels(tmp_path):
    candidate=tmp_path/'candidate';candidate.mkdir()
    content=b'[]';(candidate/'reconstruction.json').write_bytes(content)
    (candidate/'result.json').write_text(json.dumps(dict(candidate_sha256=hashlib.sha256(content).hexdigest(),shared_camera_unchanged=False)))
    output=tmp_path/'output'
    with pytest.raises(ValueError,match='fresh rectified images'):
        run(SimpleNamespace(run=tmp_path/'baseline',candidate=candidate,output=output))
    assert not output.exists()
