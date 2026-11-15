from types import SimpleNamespace
import numpy as np
from scene_recon.region.scan_landmark_join import verified_group


def fixture():
    centers={'a':np.array([-10.,0.,20.]),'b':np.array([10.,0.,20.]),'near':np.array([-9.9,0.,20.])}
    rec=SimpleNamespace(points={'p':SimpleNamespace(coordinates=np.zeros(3))},
        shots={k:SimpleNamespace(pose=SimpleNamespace(get_origin=lambda v=v:v)) for k,v in centers.items()})
    group=[dict(point_id='p',shot=k,xy=[100.+i*.1,200.],distance_raw_px=.5,
        source='x',match_id=str(i)) for i,k in enumerate(('a','b'))]
    return rec,group


def test_independent_views_accept_and_duplicate_shot_does_not_count():
    rec,g=fixture();out,why=verified_group(g,rec)
    assert why is None and len(out)==2
    assert verified_group([g[0],dict(g[0],match_id='other')],rec)[1]=='single_scan_image'


def test_reject_disagreeing_xy_or_insufficient_camera_baseline():
    rec,g=fixture();g[1]['xy']=[104.,200.]
    assert verified_group(g,rec)[1]=='independent_scan_xy_disagreement'
    g[1]['xy']=[100.,200.];g[1]['shot']='near'
    assert verified_group(g,rec)[1]=='insufficient_independent_baseline'
