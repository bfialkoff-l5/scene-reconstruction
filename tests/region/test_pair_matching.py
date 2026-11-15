import numpy as np
from scene_recon.region.pair_matching import TrackUnion,filter_bridges


def test_conflicting_new_link_cannot_invalidate_old_track():
    owners={'left':{'a':1,'b':2},'right':{'a':9,'c':3},'third':{'d':4,'e':5}}
    union=TrackUnion(owners)
    assert not union.union('left','right')
    assert union.union('left','third')
    union.rollback()
    assert union.find('left')!=union.find('third')
    assert union.owners['left']==owners['left']


def test_rejected_pair_rolls_back_and_existing_identity_is_not_new_evidence():
    owners={'one':{'a':1,'c':1},'two':{'b':2,'d':2},'three':{'a':3,'e':3}}
    features={(im,f):tid for tid,nodes in owners.items() for im,f in nodes.items()}
    matches={('a','b'):np.array([[1,2]]),('c','e'):np.array([[1,3]])}
    filtered,report=filter_bridges(matches,features,owners,minimum=2)
    assert not len(filtered['a','b'])
    assert not len(filtered['c','e'])
    assert report['track_conflict']==1
    # A geometric match already on the same track adds no new 3D constraint.
    _,r=filter_bridges({('a','c'):np.array([[1,1]])},features,owners,minimum=1)
    assert r['already_same_original_track']==1
