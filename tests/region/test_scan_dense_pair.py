import hashlib,json
import pytest
from scene_recon.region.scan_dense_pair import verify_pair
from scene_recon.region.solver_report import solver_status


def pair(tmp_path):
    paths=[]
    for name in ('control','candidate'):
        p=tmp_path/name;p.mkdir();paths.append(p)
        geometry=json.dumps([{'cameras':{'one':{'focal':1.1}}}]);(p/'reconstruction.json').write_text(geometry)
        report='Termination: CONVERGENCE';(p/'ceres-report.txt').write_text(report)
        r=dict(solver=solver_status(report),candidate_sha256=hashlib.sha256(geometry.encode()).hexdigest(),
            shared_camera_unchanged=True,baseline_unchanged=True,shared_camera_count=1,
            settings={'scan_altitude_prior':False},graph={'same':True},
            inputs={k:'same' for k in ('baseline_sha256','controls_sha256','audit_sha256','landmark_anchors_sha256','native_image')})
        (p/'result.json').write_text(json.dumps(r))
    return paths


def test_pair_gate_rejects_changed_graph_or_uncertified_height(tmp_path):
    a,b=pair(tmp_path);assert verify_pair(a,b)['shared_camera_count']==1
    r=json.loads((b/'result.json').read_text());r['graph']={'different':True};(b/'result.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='graph or camera'):verify_pair(a,b)
    r['graph']={'same':True};r['settings']['scan_altitude_prior']=True;(b/'result.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='height datum'):verify_pair(a,b)


def test_pair_gate_rejects_iteration_limit_and_mutated_geometry(tmp_path):
    a,b=pair(tmp_path);(b/'ceres-report.txt').write_text('Termination: NO_CONVERGENCE (Iteration limit)')
    with pytest.raises(ValueError,match='convergence'):verify_pair(a,b)
    (b/'ceres-report.txt').write_text('Termination: CONVERGENCE');(b/'reconstruction.json').write_text('[]')
    with pytest.raises(ValueError,match='Geometry receipt'):verify_pair(a,b)


def test_unanchored_pair_is_valid_but_one_sided_anchor_is_rejected(tmp_path):
    a,b=pair(tmp_path)
    for p in (a,b):
        r=json.loads((p/'result.json').read_text());r['inputs'].pop('landmark_anchors_sha256');(p/'result.json').write_text(json.dumps(r))
    assert verify_pair(a,b)['shared_camera_unchanged']
    r=json.loads((b/'result.json').read_text());r['inputs']['landmark_anchors_sha256']='unmatched';(b/'result.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='landmark_anchors'):verify_pair(a,b)
