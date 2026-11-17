import numpy as np
from scene_recon.region.component_visibility import decision,scan_xy_range

def good():
    return dict(all_vertices_and_centroids_have_lower_surface=True,contradicting_tracks=40,endorsing_tracks=0,contradicting_camera_groups=3,witness_hull_fraction=.6)

def test_broad_redundant_surface_with_contradictions_is_eligible():
    assert decision(good())

def test_real_supported_structure_and_unique_coverage_are_retained():
    r=good();r['endorsing_tracks']=3;assert not decision(r)
    r=good();r['all_vertices_and_centroids_have_lower_surface']=False;assert not decision(r)

def test_unknown_and_localized_or_correlated_evidence_are_retained():
    for field,value in [('contradicting_tracks',0),('contradicting_camera_groups',1),('witness_hull_fraction',.1)]:
        r=good();r[field]=value;assert not decision(r)

def test_scan_range_uses_equal_xy_uncertainty_without_altitude():
    C=np.array([0.,0.,100.]);d=np.array([.8,0.,-.6]);r=scan_xy_range(C,d,[800.,0.],1.)
    assert r is not None and np.isclose(r[0],1000.)
    # Rotate horizontal axes; inferred range and uncertainty must not change.
    s=scan_xy_range(C,[0.,.8,-.6],[0.,800.],1.)
    assert np.allclose(r,s)
    assert scan_xy_range(C,[0.,0.,-1.],[0.,0.],1.) is None

def test_scan_ray_incompatible_xy_is_unknown():
    assert scan_xy_range([0.,0.,100.],[.8,0.,-.6],[800.,200.],1.) is None
