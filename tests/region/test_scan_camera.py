import json
import numpy as np
import pytest
from opensfm import io,pybundle,pygeometry
from scene_recon.region.scan_camera import prepare_camera,validate_camera


def test_common_prior_initializes_locked_terms_and_rejects_unknown_parameters(tmp_path):
    prior=pygeometry.Camera.create_brown(.72,1.02,[.012,-.008],[-.035,.006,.0005,.001,-.0007])
    prior.id='shared';prior.width=1920;prior.height=1080
    policy=dict(schema='scan-shared-camera-v1',prior=io.camera_to_json(prior),
        active_parameters=['focal','cx','cy','k1','k2'],
        prior_sd={k:.01 for k in ('focal','principal_point','k1','k2','p1','p2','k3','k4')})
    path=tmp_path/'policy.json';path.write_text(json.dumps(policy))
    camera=pygeometry.Camera.create_brown(.69,1.,[0.,0.],[0.]*5)
    camera.id='shared';camera.width=1920;camera.height=1080
    _,locked=prepare_camera(pybundle.BundleAdjuster(),camera,path)
    assert camera.get_parameters_map()==prior.get_parameters_map()
    assert set(locked)=={k.name for k in prior.get_parameters_map()}-set(policy['active_parameters'])
    assert validate_camera(camera)['maximum_roundtrip_raw_px']<.01
    policy['active_parameters']=['not-a-parameter'];path.write_text(json.dumps(policy))
    with pytest.raises(ValueError,match='Invalid active'):
        prepare_camera(pybundle.BundleAdjuster(),camera,path)
