"""New sites must identify their own baseline and SCAN trial explicitly."""
import json
from pathlib import Path

import pytest

from scene_recon.region import scan_dense


def test_new_site_routes_explicit_inputs_without_using_historical_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(scan_dense, 'run_site', lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr('sys.argv', ['scan_dense', '--output', str(tmp_path),
        '--sites', 'dvira', '--baseline-run', '/persistent/dvira/baseline',
        '--trial-root', '/persistent/dvira/trial',
        '--fast-checkpoint', '/persistent/dvira/fast'])
    scan_dense.main()
    assert calls == [(('dvira', tmp_path), dict(
        baseline=Path('/persistent/dvira/baseline'),
        previous=Path('/persistent/dvira/trial'),
        source=Path('/persistent/dvira/fast/odm_input')))]
    assert json.loads((tmp_path/'status.json').read_text())['stage'] == 'complete'


@pytest.mark.parametrize('extra', [
    ['--sites', 'dvira'],
    ['--sites', 'dvira', '--baseline-run', '/dvira'],
    ['--sites', 'dvira', 'eitan', '--baseline-run', '/dvira', '--trial-root', '/trial'],
    ['--sites', '../dvira', '--baseline-run', '/dvira', '--trial-root', '/trial'],
])
def test_ambiguous_or_unsafe_new_site_paths_fail_before_work(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(scan_dense, 'run_site', lambda *a, **kw: pytest.fail('must not run'))
    monkeypatch.setattr('sys.argv', ['scan_dense', '--output', str(tmp_path), *extra])
    with pytest.raises(SystemExit) as error:
        scan_dense.main()
    assert error.value.code == 2
