"""Versioned mission contract and atomic provenance helpers (stdlib only)."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA = 'region-mission-v1'

TOP_LEVEL = set("schema status region_id projected_crs local_origin raw_root flight_ids cold_certification_run historical_geometry_and_selection_inputs_allowed physical_camera_group calibration telemetry terrain_retrieval_only aoi selection features refinement probe_depth final_depth rectification final_products validation optional_modules runtime_reference execution".split())
SECTION_KEYS = {
 'calibration': 'model sharing seed per_flight_models joint_adjustment parameter_release focal_ratio_bounds_from_seed principal_point_max_shift_fraction_of_max_image_dimension require_whole_image_invertibility bound_hit_action',
 'telemetry': 'role covariance_floor_required horizontal_sigma_floor_m vertical_sigma_floor_m_when_usable attitude_sigma_floor_deg robust_prior_loss datum_policy unresolved_absolute_height',
 'aoi': 'mode freeze_after_preflight',
 'selection': 'regional_consolidation initial_backbone_spacing_m coverage_grid_m candidate_time_step_s initial_nominal_pixel_search_padding initial_nominal_ground_height_bracket_m nominal_retrieval_expansion_is_not_verified_coverage expand_to_native_frame_rate_near_deficits direct_view_max_off_vertical_deg direct_view_interior_margin_fraction target_independent_views minimum_triangulation_angle_deg desired_convergence_angle_deg pure_view_count_culling context_and_bridge_views_have_separate_role over_budget_action',
 'features': 'backend matcher quality_profile geometric_verification',
 'refinement': 'deficits search_all_flights max_outer_rounds max_growth_iterations_per_batch max_proposals_per_round max_new_images_per_round discover_temporal_bridges secondary_pose_verification after_batch stop remaining_deficits_must_be_reported',
 'probe_depth': 'resolution_level min_resolution max_resolution',
 'final_depth': 'resolution_level max_resolution min_resolution neighbor_views minimum_fusion_views geometric_iterations allowed_max_resolutions memory_fraction',
 'rectification': 'canvas focal explicit_validity_masks',
 'final_products': 'extent cloud mesh orthos ortho_target_cm_per_pixel ortho_actual_grid_and_source_GSD_must_be_recorded support_and_confidence_layers fast_orthophoto_for_final collapse_primary_cloud_to_XY_medians mesh_projected_separation_px mesh_max_projected_separation_px mesh_memory_fraction',
 'validation': 'grid_m observation_split final_all_observation_refit final_all_observation_refit_has_untouched_audit_claim pose_min_fit_inliers pose_inlier_threshold_raw_px pose_fit_median_max_raw_px pose_fit_hull_min_fraction pose_min_screen_inliers pose_screen_median_max_raw_px secondary_pose_gate new_high_confidence_point_min_views new_high_confidence_point_max_reprojection_raw_px qualified_cell_min_measured_points depth_agreement_tolerance_m minimum_new_qualified_cells_per_round minimum_bridge_high_confidence_points maximum_supported_coverage_loss_percentage_points minimum_observations_per_tile_quality_guard calibration_release_min_screen_median_gain_fraction calibration_release_min_screen_p90_gain_fraction dense_audit_sample_points_per_cell dense_audit_max_eligible_views_per_sample dense_audit_max_projections_per_block historical_Eitan_windows reference_ortho bounded_preview_max_side_px final_acceptance',
 'optional_modules': 'SCAN DA3 learned_matcher',
 'runtime_reference': 'image_digest_verified_available cpu_threads_total bulk_output_root require_free_space_preflight write_full_bundle_on_root_disk',
 'execution': 'smoke max_initial_images threads min_free_gb max_images max_pairs native_max_bootstrap_attempts native_max_grown_candidates',
}


REGIONAL_SELECTION_DEFAULTS = dict(enabled=True, direction_bin_deg=10., sampling_bin_stops=.5,
                                   max_cell_observations=10_000_000)


def regional_selection_settings(selection):
    """Normalize on the launcher host without importing native/image libraries."""
    supplied=selection.get('regional_consolidation',{})
    if not isinstance(supplied,dict) or set(supplied)-set(REGIONAL_SELECTION_DEFAULTS):
        raise ValueError('Unknown regional_consolidation settings')
    config={**REGIONAL_SELECTION_DEFAULTS,**supplied}
    if type(config['enabled']) is not bool:
        raise ValueError('regional_consolidation.enabled must be boolean')
    for name,low,high in [('direction_bin_deg',1.,30.),('sampling_bin_stops',.1,2.)]:
        value=config[name]
        if type(value) not in (float,int) or not math.isfinite(value) or not low<=value<=high:
            raise ValueError(f'Invalid regional_consolidation.{name}')
    if type(config['max_cell_observations']) is not int or config['max_cell_observations']<1:
        raise ValueError('regional_consolidation.max_cell_observations must be positive')
    return config


def validate_keys(mission):
    unknown = set(mission) - TOP_LEVEL
    if unknown:
        raise ValueError(f'Unknown mission keys: {sorted(unknown)}')
    for section, keys in SECTION_KEYS.items():
        unknown = set(mission.get(section, {})) - set(keys.split())
        if unknown:
            raise ValueError(f'Unknown {section} settings: {sorted(unknown)}')
    canonical(mission)  # Reject nonfinite values before any native work.



def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_mission(path, *, smoke=False):
    mission = json.loads(Path(path).read_text())
    if mission.get('schema') == 'region-odm-v1':
        from .odm_schema import load
        return load(path, smoke=smoke)
    validate_keys(mission)
    if mission.get('schema') not in (SCHEMA, 'region-procedure-design-v1'):
        raise ValueError('Unsupported region mission schema')
    mission['schema'] = SCHEMA
    mission['flight_ids'] = sorted(mission.get('flight_ids', []))
    mission.pop('status', None)
    if not mission.get('flight_ids') or len(set(mission['flight_ids'])) != len(mission['flight_ids']):
        raise ValueError('flight_ids must be nonempty and unique')
    if any(Path(flight).name != flight or flight in ('.', '..') for flight in mission['flight_ids']):
        raise ValueError('Flight identifiers must be directory names')
    if not Path(mission['raw_root']).is_absolute():
        raise ValueError('raw_root must be absolute')
    if mission.get('historical_geometry_and_selection_inputs_allowed') is not False:
        raise ValueError('Region v1 requires a cold selection and reconstruction')
    if mission['calibration']['per_flight_models']:
        raise ValueError('Region v1 requires one physical shared camera')
    if any(mission.get('optional_modules', {}).values()):
        raise ValueError('SCAN, DA3 and learned matching are outside this region workflow')
    if mission['features'] != {'backend': 'native_DSPSIFT', 'matcher': 'FLANN', 'quality_profile': 'high', 'geometric_verification': True}:
        raise ValueError('Region v1 supports native DSPSIFT/FLANN/high with geometric verification')
    if mission['calibration']['model'] != 'brown' or mission['calibration']['sharing'] != 'one_model_across_all_flights':
        raise ValueError('Region v1 requires one shared Brown camera')
    if mission['final_products']['fast_orthophoto_for_final'] or mission['final_products']['collapse_primary_cloud_to_XY_medians']:
        raise ValueError('Final region products require full dense geometry without XY collapse')
    fixed_validation = {'grid_m': 1.0, 'dense_audit_sample_points_per_cell': 3,
                        'dense_audit_max_eligible_views_per_sample': 12,
                        'bounded_preview_max_side_px': 600,
                        'final_all_observation_refit_has_untouched_audit_claim': False}
    for key, value in fixed_validation.items():
        if mission['validation'].get(key) != value:
            raise ValueError(f'Region v1 fixes validation.{key}={value!r}')
    split = mission['validation']['observation_split']
    if [split.get(k) for k in ('fit', 'screen', 'audit')] != [.8, .1, .1]:
        raise ValueError('Region v1 fixes observation split at 80/10/10')
    for key in ('max_outer_rounds', 'max_growth_iterations_per_batch', 'max_proposals_per_round', 'max_new_images_per_round'):
        if not isinstance(mission['refinement'][key], int) or mission['refinement'][key] < 1:
            raise ValueError(f'refinement.{key} must be a positive integer')
    mission['selection']['regional_consolidation'] = regional_selection_settings(mission['selection'])
    execution = dict(mission.get('execution', {}))
    execution.setdefault('threads', mission['runtime_reference'].get('cpu_threads_total', 16))
    execution.setdefault('min_free_gb', 30)
    execution.setdefault('max_initial_images', None)
    execution.setdefault('max_images', 3000)
    execution.setdefault('max_pairs', 200000)
    execution.setdefault('native_max_bootstrap_attempts', 64)
    execution.setdefault('native_max_grown_candidates', 8)
    execution['smoke'] = bool(smoke)
    if smoke:
        execution['max_initial_images'] = 30
        execution['min_free_gb'] = 3
        mission['probe_depth'].update(resolution_level=3, min_resolution=160, max_resolution=320)
        mission['final_depth'].update(resolution_level=2, max_resolution=640, min_resolution=640, neighbor_views=4)
        mission['final_products']['ortho_target_cm_per_pixel'] = 25
        mission['refinement'].update(max_outer_rounds=1, max_proposals_per_round=12, max_new_images_per_round=8)
    if any(not isinstance(execution[key], int) or execution[key] < 1 for key in ('max_images', 'max_pairs', 'native_max_bootstrap_attempts', 'native_max_grown_candidates')):
        raise ValueError('execution image and pair budgets must be positive integers')
    if not smoke and execution['max_initial_images'] is not None:
        raise ValueError('Full runs cannot silently cap initial selection; use declared resource budgets')
    if not 1 <= execution['threads'] <= 64:
        raise ValueError('execution.threads must be in 1..64')
    mission['execution'] = execution
    return mission
