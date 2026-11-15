import json
import pytest
from scene_recon.region.scan_promotion import require_converged_pair


def test_legacy_screen_pass_cannot_bypass_native_iteration_cap(tmp_path):
    for mode in ('image-only','scan-xy'):
        d=tmp_path/mode;d.mkdir()
        (d/'result.json').write_text(json.dumps({'numerical_screen_passed':True}))
        (d/'ceres-report.txt').write_text('Termination: CONVERGENCE')
    assert all(s['converged'] for s in require_converged_pair(tmp_path).values())
    (tmp_path/'image-only/ceres-report.txt').write_text('Termination: NO_CONVERGENCE (Iteration limit)')
    with pytest.raises(ValueError,match='requires converged image-only'):
        require_converged_pair(tmp_path)


def test_missing_report_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        require_converged_pair(tmp_path)
