"""Guard against accepting a pooled gain that hides a weak-flight regression."""
import copy
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('scan_validation',Path(__file__).parents[2]/'scripts/validate-scan-pipeline.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def result():
    metric=dict(median_m=2.,p90_m=5.)
    return dict(inputs={key:key for key in ('baseline_sha256','controls_sha256','audit_sha256','mode','native_image')},graph={'retained_observations':100},
        solver=dict(converged=True),baseline_unchanged=True,shared_camera_unchanged=True,
        after_image=dict(mean_px=1.,p90_px=2.),
        after_scan=dict(splits={'both_holdout':metric},heldout_by_flight={'weak':metric}))


def test_weak_flight_regression_fails_despite_better_pooled_result():
    old=result();new=copy.deepcopy(old)
    new['after_scan']['splits']['both_holdout']=dict(median_m=1.,p90_m=3.)
    new['after_scan']['heldout_by_flight']['weak']=dict(median_m=2.,p90_m=6.)
    policy=dict(maximum_image_mean_or_p90_regression_fraction=.05,maximum_heldout_median_or_p90_regression_fraction=.05)
    comparison=module.compare(old,new,'Termination: CONVERGENCE',policy)
    assert not comparison['no_regression_screen_passed']
    assert not comparison['checks']['flight:weak:p90_m']


def test_changed_evidence_is_not_a_convergence_ablation():
    old=result();new=copy.deepcopy(old)
    new['inputs']['controls_sha256']='different'
    with pytest.raises(ValueError,match='changed'):
        module.compare(old,new,'Termination: CONVERGENCE',{})
