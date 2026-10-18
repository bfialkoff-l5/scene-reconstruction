"""Regional selection invariants, with independent geometric preservation checks."""
import copy
import math

import numpy as np
import pytest

from scene_recon.region.consolidation import consolidate, _connected_without


PARAMS=dict(coverage_grid_m=5.,direct_view_max_off_vertical_deg=70.,
            direct_view_interior_margin_fraction=.06,target_independent_views=3,
            minimum_triangulation_angle_deg=2.,desired_convergence_angle_deg=10.)
AOI=dict(bounds_utm=[-20.,-15.,20.,15.])


def frame(flight, number, x, quality=.8, altitude=50.):
    return dict(name=f'{flight}__stream__{number:06d}.png',flight=flight,stream='stream',
                frame=number,center_utm=[x,0.,altitude],rotation_prior=[math.pi,0.,0.],
                camera=dict(K=[[500.,0.,599.5],[0.,500.,399.5],[0.,0.,1.]],D=[0.]*5,width=1200,height=800),
                footprint_bounds_utm=[x-60.,-40.,x+60.,40.],quality=dict(score=quality))


def names(rows):return [r['name'] for r in rows]


def test_multi_flight_redundancy_and_single_flight_same_rules():
    one=[frame('A',i,x,.9) for i,x in enumerate(np.arange(-16.,17.,4.))]
    two=one+[frame('B',i,x,.5) for i,x in enumerate(np.arange(-16.,17.,4.))]
    before=copy.deepcopy(two)
    selected,report=consolidate(two,AOI,[0.],PARAMS)
    assert len(selected)<len(two)
    assert two==before
    assert all(r['flight']=='A' for r in selected), 'No quota forces redundant flight B into selection'
    single,_=consolidate(one,AOI,[0.],PARAMS)
    assert names(single)==names(selected)
    # Independent center-ray check: culling must preserve triangulation and >=3 views.
    rays=np.array([r['center_utm'] for r in selected]);rays/=np.linalg.norm(rays,axis=1)[:,None]
    assert len(rays)>=3
    maximum=np.degrees(np.arccos(np.clip(rays@rays.T,-1,1))).max()
    assert maximum>=10.-1e-5
    assert report['potential_components_before']==report['potential_components_after']==1


def test_order_invariance_and_fixed_point_idempotence():
    rows=[frame(f,i,x,.7+(i%3)*.1) for f in ['A','B','C'] for i,x in enumerate(np.arange(-20.,21.,4.))]
    first,report=consolidate(rows,AOI,[-5.,0.,5.],PARAMS)
    rng=np.random.default_rng(7);rng.shuffle(rows)
    shuffled,other=consolidate(rows,AOI,[5.,0.,-5.],PARAMS)
    assert names(first)==names(shuffled)
    assert report==other
    second,again=consolidate(first,AOI,[-5.,0.,5.],PARAMS)
    assert names(first)==names(second)
    assert again['removed_count']==0


def test_unique_coverage_and_unknown_context_survive():
    rows=[frame('A',i,x) for i,x in enumerate([-55.,-50.,-45.])]
    rows += [frame('B',i,x) for i,x in enumerate([45.,50.,55.])]
    for r in rows:
        if r['flight']=='A':r['footprint_bounds_utm']=[-100.,-40.,-1.,40.]
        else:r['footprint_bounds_utm']=[1.,-40.,100.,40.]
    context=frame('context',0,0);context['footprint_bounds_utm']=[None]*4
    rows.append(context)
    selected,report=consolidate(rows,dict(bounds_utm=[-80.,-10.,80.,10.]),[0.],PARAMS)
    assert names(selected)==sorted(names(rows))
    assert any(d['reason']=='unqualified_context' for d in report['decisions'])


def test_strong_sampling_view_not_replaced_by_sharper_distant_views():
    rows=[frame('near',0,0,quality=.1,altitude=40.)]
    rows += [frame('far',i,x,quality=.99,altitude=100.) for i,x in enumerate([-30.,-15.,0.,15.,30.])]
    selected,_=consolidate(rows,AOI,[0.],PARAMS)
    assert rows[0]['name'] in names(selected)


def test_potential_bridge_and_disconnected_components():
    # A-B-C-D chain: the interior cameras are necessary connectors.
    neighbors=[1<<1,(1<<0)|(1<<2),(1<<1)|(1<<3),1<<2]
    assert not _connected_without(1,15,neighbors)
    assert _connected_without(0,15,neighbors)
    assert _connected_without(1,14,neighbors)
    assert not _connected_without(0,1,neighbors)


def test_disabled_explicit_and_invalid_inputs():
    rows=[frame('A',0,0),frame('A',1,4)]
    chosen,report=consolidate(rows,AOI,[0.],{**PARAMS,'regional_consolidation':{'enabled':False}})
    assert names(chosen)==names(rows) and report['reason']=='disabled'
    with pytest.raises(ValueError,match='Duplicate'):consolidate(rows+rows,AOI,[0.],PARAMS)
    with pytest.raises(ValueError,match='Unknown'):consolidate(rows,AOI,[0.],{**PARAMS,'regional_consolidation':{'typo':1}})
    with pytest.raises(ValueError,match='observation budget'):
        consolidate(rows,AOI,[0.],{**PARAMS,'regional_consolidation':{'max_cell_observations':1}})
    with pytest.raises(ValueError,match='height scenarios'):consolidate(rows,AOI,[float('nan')],PARAMS)


def test_angular_witnesses_match_exhaustive_geometry():
    from itertools import combinations
    from scene_recon.region.consolidation import _independent_views, _pair_exists
    rng=np.random.default_rng(46)
    for trial in range(40):
        rays=rng.normal(size=(8,3))
        if trial%2:rays=np.c_[rays[:,:2]*.02,np.ones(8)]
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        for angle in [2.,5.,10.]:
            cosine=math.cos(math.radians(angle))
            expected_pair=any(rays[i]@rays[j]<=cosine+1e-10 for i,j in combinations(range(8),2))
            assert _pair_exists(rays,cosine)==expected_pair
            for count in [2,3,4]:
                expected=any(all(rays[i]@rays[j]<=cosine+1e-10 for i,j in combinations(group,2))
                             for group in combinations(range(8),count))
                assert _independent_views(rays,count,cosine)==expected


def test_cached_state_preserves_exact_reference_removal_decisions(monkeypatch):
    from scene_recon.region.consolidation import Cell, _independent_views, _pair_exists
    rows=[frame(f,i,x,.4+(i%5)*.1) for f in ['A','B','C'] for i,x in enumerate(np.arange(-20.,21.,4.))]
    cached,report=consolidate(rows,AOI,[-5.,0.,5.],PARAMS)
    def uncached(self,active,removing):
        keep=active[self.views] & (self.views!=removing)
        if np.count_nonzero(keep)<self.minimum_views:return 'coverage_count'
        if len(np.unique(self.groups[keep],axis=0))<self.minimum_groups:return 'view_directions'
        if np.min(self.sampling[keep])!=self.best_sampling:return 'source_sampling'
        if not _independent_views(self.rays[keep],self.independent_count,self.independent_cosine):return 'independent_viewpoints'
        if self.pair_cosine is not None and not _pair_exists(self.rays[keep],self.pair_cosine):return 'triangulation_angle'
        return None
    monkeypatch.setattr(Cell,'allows',uncached)
    plain,reference=consolidate(rows,AOI,[-5.,0.,5.],PARAMS)
    assert names(cached)==names(plain)
    assert report==reference


def test_angular_memory_guard_precedes_quadratic_allocation():
    from scene_recon.region.consolidation import _independent_views
    with pytest.raises(ValueError,match='angular budget'):
        _independent_views(np.zeros((4097,3)),3,.99)
