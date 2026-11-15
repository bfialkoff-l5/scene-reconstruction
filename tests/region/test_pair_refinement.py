from scene_recon.region.pair_refinement import canonical,select_pairs


def test_pair_budget_determinism_and_original_edges_are_preserved():
    flights={'a':'one','b':'two','c':'three','d':'two','e':'three'}
    candidates={canonical(a,b):dict(score=1.,support='measured_overlap')
                for a in flights for b in flights if a<b and flights[a]!=flights[b]}
    original={('a','b')};snapshot=set(original)
    selected,degrees=select_pairs(candidates,flights,original,maximum=2)
    reverse,_=select_pairs(dict(reversed(list(candidates.items()))),flights,original,maximum=2)
    assert selected==reverse
    assert original==snapshot
    assert not original.intersection(selected)
    assert max(degrees.values())<=2
    assert len(selected)>0


def test_single_flight_is_noop_and_unsupported_pairs_have_separate_cap():
    candidates={('a','b'):dict(score=.001,support='selection_only'),('a','c'):dict(score=.001,support='selection_only')}
    assert select_pairs(candidates,{'a':'one','b':'one','c':'one'},set())[0]=={}
    selected,degrees=select_pairs(candidates,{'a':'one','b':'two','c':'three'},set(),maximum=8,fallback_maximum=1)
    assert len(selected)==1
    assert degrees['a']==1
