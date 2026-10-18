import json
from pathlib import Path
import pytest
from scene_recon.region.schema import atomic_json, fingerprint, load_mission


def test_fingerprint_is_stable_and_rejects_nan():
    assert fingerprint({'a': 1, 'b': 2}) == fingerprint({'b': 2, 'a': 1})
    with pytest.raises(ValueError):
        fingerprint({'x': float('nan')})


def test_smoke_is_explicit_and_does_not_mutate_full_profile():
    profile = Path(__file__).parents[2] / 'docs/profiles/eitan-region-v1.json'
    full = load_mission(profile)
    smoke = load_mission(profile, smoke=True)
    assert not full['execution']['smoke']
    assert full['execution']['max_initial_images'] is None
    assert smoke['execution']['max_initial_images'] == 30
    assert fingerprint(full) != fingerprint(smoke)


def test_atomic_json_leaves_only_complete_document(tmp_path):
    path = tmp_path / 'nested/state.json'
    atomic_json(path, {'step': 1})
    atomic_json(path, {'step': 2})
    assert json.loads(path.read_text()) == {'step': 2}
    assert list(path.parent.iterdir()) == [path]

from scene_recon.region.state import RunState


def test_resume_requires_exact_source_runtime_and_mission(tmp_path):
    state = RunState(tmp_path, {'a': 1}, {'source': 'a'})
    assert state.stage('one', {}, lambda: {'value': 3}) == {'value': 3}
    resumed = RunState(tmp_path, {'a': 1}, {'source': 'a'}, resume=True)
    assert resumed.stage('one', {}, lambda: 1 / 0) == {'value': 3}
    with pytest.raises(ValueError, match='Resume refused'):
        RunState(tmp_path, {'a': 2}, {'source': 'a'}, resume=True)
    with pytest.raises(ValueError, match='Resume refused'):
        RunState(tmp_path, {'a': 1}, {'source': 'b'}, resume=True)


def test_failed_stage_can_retry_and_missing_complete_output_is_refused(tmp_path):
    state = RunState(tmp_path, {}, {})
    with pytest.raises(ZeroDivisionError):
        state.stage('one', {}, lambda: 1 / 0)
    output = tmp_path / 'product'
    output.write_text('yes')
    state.stage('one', {}, lambda: {'required_outputs': [str(output)]})
    output.unlink()
    with pytest.raises(ValueError, match='missing outputs'):
        state.stage('one', {}, lambda: {})

from scene_recon.region.runner import growth_decision


def test_growth_cannot_trade_supported_region_for_new_cells():
    mission = {'validation': {'maximum_supported_coverage_loss_percentage_points': .5,
                             'minimum_new_qualified_cells_per_round': 20,
                             'minimum_bridge_high_confidence_points': 25}}
    before = {'metrics': {'supported_coverage_percentage': 90, 'qualified_cells': 100}}
    after = {'metrics': {'supported_coverage_percentage': 89, 'qualified_cells': 200}}
    assert not growth_decision(before, after, {}, mission)['accepted']
    after['metrics']['supported_coverage_percentage'] = 90
    assert growth_decision(before, after, {}, mission)['accepted']


def test_resume_rejects_modified_outputs(tmp_path):
    state = RunState(tmp_path, {}, {})
    output = tmp_path / 'reconstruction.json'
    output.write_text('original')
    state.stage('sparse', {}, lambda: {'required_outputs': [str(output)]})
    output.write_text('changed!')
    with pytest.raises(ValueError, match='changed outputs'):
        state.stage('sparse', {}, lambda: {})


def test_unknown_settings_are_not_silently_ignored(tmp_path):
    profile = Path(__file__).parents[2] / 'docs/profiles/eitan-region-v1.json'
    data = json.loads(profile.read_text())
    data['selection']['misspelled_spacing'] = 1
    custom = tmp_path / 'mission.json'
    custom.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Unknown selection'):
        load_mission(custom)


def test_holdout_policy_cannot_be_relabelled_by_config(tmp_path):
    data = json.loads((Path(__file__).parents[2] / 'docs/profiles/eitan-region-v1.json').read_text())
    data['validation']['observation_split']['audit'] = .2
    path = tmp_path / 'mission.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='80/10/10'):
        load_mission(path)


def test_profile_load_keeps_launcher_stdlib_only():
    import os
    import subprocess
    import sys
    root=Path(__file__).parents[2]
    code="from scene_recon.region.schema import load_mission; import sys; m=load_mission(sys.argv[1]); assert m['selection']['regional_consolidation']['enabled']; assert 'cv2' not in sys.modules; assert 'numpy' not in sys.modules"
    subprocess.run([sys.executable,'-S','-c',code,str(root/'docs/profiles/eitan-region-v1.json')],
                   env=dict(os.environ,PYTHONPATH=str(root/'src')),check=True,capture_output=True)
