"""One executable cold procedure, with immutable stage evidence and safe resume."""
from __future__ import annotations
import json
import logging
from pathlib import Path
import time
from .preflight import check_resources, inventory, native_provenance
from .schema import atomic_json, load_mission
from .state import RunState


def _value(result, key, default=0):
    return result.get('metrics', {}).get(key, result.get(key, default))


def growth_decision(before, after, checkpoint, mission):
    """Require measured gain without hiding previously supported area."""
    v = mission['validation']
    previous = float(_value(before, 'supported_coverage_percentage'))
    current = float(_value(after, 'supported_coverage_percentage'))
    loss = previous - current
    new_cells = int(_value(after, 'qualified_cells')) - int(_value(before, 'qualified_cells'))
    bridge = int(_value(checkpoint, 'new_bridge_high_confidence_points'))
    max_loss = float(v['maximum_supported_coverage_loss_percentage_points'])
    accepted = (loss <= max_loss and
                (new_cells >= v['minimum_new_qualified_cells_per_round'] or
                 bridge >= v['minimum_bridge_high_confidence_points']))
    return {'accepted': accepted, 'new_qualified_cells': new_cells,
            'supported_coverage_loss_percentage_points': loss,
            'new_bridge_high_confidence_points': bridge,
            'reason': ('measured_gain_with_coverage_guard' if accepted else
                       'supported_coverage_loss' if loss > max_loss else 'measured_gain_saturation')}


def execute(mission_path, run, *, resume=False, smoke=False, stop_after=None, match_cache_run=None):
    if json.loads(Path(mission_path).read_text()).get('schema') == 'region-odm-v1':
        from .odm import execute as execute_odm
        return execute_odm(mission_path, run, resume=resume, smoke=smoke,
                           stop_after=stop_after, match_cache_run=match_cache_run)
    from .selection import prepare_selection
    from .sfm import run_sparse, run_growth, final_refit
    from .products import probe, finalize
    run = Path(run).resolve()
    mission = load_mission(mission_path, smoke=smoke)
    # Content hashes are deliberately checked even when resuming a late stage.
    raw = inventory(mission)
    provenance = native_provenance()
    provenance['raw_inventory'] = raw
    if match_cache_run is not None:
        from .schema import fingerprint
        donor = Path(match_cache_run).resolve()
        donor_identity = json.loads((donor / 'mission.json').read_text())
        provenance['matching_cache_request'] = {
            'donor_run': str(donor), 'donor_mission_sha256': fingerprint(donor_identity),
            'scope': 'raw feature and verified match artifacts only; no imported geometry',
        }
    state = RunState(run, mission, provenance, resume=resume)
    handler = logging.FileHandler(run / 'pipeline.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logging.getLogger().addHandler(handler)
    with state.locked():
        state.stage('preflight', {}, lambda: dict(check_resources(run, mission), inventory=raw))
        if stop_after == 'preflight':
            return _paused(run, 'preflight')
        selection = state.stage('selection', {}, lambda: prepare_selection(run, mission))
        rows = selection['rows']
        atomic_json(run / 'rows.json', rows)
        atomic_json(run / 'pairs.json', selection['pairs'])
        atomic_json(run / 'selection.json', selection)
        if stop_after == 'selection':
            return _paused(run, 'selection')
        checkpoint = state.stage('sparse-initial', {'selection': selection},
                                 lambda: run_sparse(run, rows, mission, 'initial',
                                                    matching_cache_run=match_cache_run))
        if stop_after == 'sparse':
            return _paused(run, 'sparse')
        assessment = state.stage('probe-initial', {'checkpoint': checkpoint},
                                 lambda: probe(run, checkpoint, rows, mission))
        if stop_after == 'probe':
            return _paused(run, 'probe')
        from .refinement import propose_refinement
        history = []
        for index in range(1, mission['refinement']['max_outer_rounds'] + 1):
            prior_checkpoint, prior_assessment, prior_rows = checkpoint, assessment, rows
            batch = state.stage(f'proposal-{index}', {'checkpoint': checkpoint, 'assessment': assessment},
                                lambda: propose_refinement(run, mission, checkpoint, assessment, index))
            proposed = batch.get('rows', batch.get('proposed_rows', []))
            if not proposed:
                history.append({'round': index, 'accepted': False, 'reason': 'no_qualified_proposals'})
                break
            candidate = state.stage(f'growth-{index}', {'checkpoint': checkpoint, 'batch': batch},
                                    lambda: run_growth(run, checkpoint, rows, batch, mission, index))
            accepted_rows = candidate.get('accepted_rows', [])
            prior_registered = {r['name'] for r in checkpoint.get('accepted_rows', [])}
            newly_registered = set(candidate.get('newly_registered_images', [])) or ({r['name'] for r in accepted_rows} - prior_registered)
            if not newly_registered:
                history.append({'round': index, 'accepted': False, 'reason': 'no_accepted_growth'})
                break
            next_rows = rows + [row for row in accepted_rows if row['name'] not in {r['name'] for r in rows}]
            next_assessment = state.stage(f'probe-{index}', {'checkpoint': candidate},
                                         lambda: probe(run, candidate, next_rows, mission))
            decision = growth_decision(assessment, next_assessment, candidate, mission)
            atomic_json(run / f'growth-decision-{index}.json', decision)
            history.append(dict(round=index, **decision))
            if not decision['accepted']:
                checkpoint, assessment, rows = prior_checkpoint, prior_assessment, prior_rows
                break
            checkpoint, assessment, rows = candidate, next_assessment, next_rows
        atomic_json(run / 'refinement-history.json', history)
        atomic_json(run / 'accepted-checkpoint.json', checkpoint)
        atomic_json(run / 'accepted-rows.json', rows)
        if stop_after == 'refinement':
            return _paused(run, 'refinement')
        if mission['validation']['final_all_observation_refit']:
            checkpoint = state.stage('final-refit', {'checkpoint': checkpoint, 'rows': rows},
                                     lambda: final_refit(run, checkpoint, rows, mission))
        products_checkpoint = {**checkpoint, 'probe_assessment': assessment}
        products = state.stage('final-products', {'checkpoint': products_checkpoint, 'rows': rows},
                               lambda: finalize(run, products_checkpoint, rows, mission))
        report = {'status': 'complete', 'run': str(run), 'smoke': smoke,
                  'flight_ids': mission['flight_ids'], 'selected_images': len(selection['rows']),
                  'final_images': len(rows), 'checkpoint': checkpoint, 'probe': assessment,
                  'refinement': history, 'products': products,
                  'absolute_height_datum': 'unverified',
                  'quality_acceptance': 'pending_user_review_of_full_products',
                  'completed_unix': time.time()}
        atomic_json(run / 'report.json', report)
        atomic_json(run / 'status.json', {'status': 'complete', 'report': str(run / 'report.json'),
                                        'updated_unix': time.time()})
        print(f'Region products complete: {run / "report.json"}', flush=True)
        return report


def _paused(run, stage):
    atomic_json(run / 'status.json', {'status': 'stopped_at_requested_checkpoint', 'stage': stage,
                                    'resume_with_same_mission': True, 'updated_unix': time.time()})
    print(f'Stopped after {stage}; resume with the same command plus --resume', flush=True)
