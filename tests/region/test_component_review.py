import numpy as np
import pytest

from scene_recon.region.component_review import assess_component, needs_review


def candidate():
    counts = np.full((40, 2, 2), 4)
    agrees = np.zeros_like(counts)
    agrees[:, 0, 0] = 4
    agrees[:, :, 1] = 4
    return dict(detached=True, height_above_terrain=np.full(40, 55),
                paired_gaps=np.full(40, 50), valid_views=counts,
                agreeing_views=agrees, median_convergence_deg=5)


def test_high_sheet_requires_competing_surface_support():
    args = candidate()
    assert needs_review(assess_component(**args))
    args['agreeing_views'][:, :, 1] = 0
    assert not needs_review(assess_component(**args))


def test_retain_detached_ground_even_with_one_flight():
    args = candidate()
    args['height_above_terrain'] = np.zeros(40)
    assert not needs_review(assess_component(**args))


def test_retain_elevated_object_with_independent_upper_evidence():
    args = candidate()
    args['agreeing_views'][0, :, 0] = 4
    assert not needs_review(assess_component(**args))


def test_reject_inconsistent_evidence():
    args = candidate()
    args['agreeing_views'][1, 0, 0] = 5
    with pytest.raises(ValueError):
        assess_component(**args)
