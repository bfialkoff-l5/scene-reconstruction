"""Small, explicit contract for the accepted native ODM procedure.

The older region-mission-v1 contract describes a different experimental engine.
No settings from that contract are silently interpreted here.
"""
from pathlib import Path
import json
import re
from .schema import canonical, regional_selection_settings
from .runtime import IMAGE

SCHEMA = 'region-odm-v1'
RECIPE = dict(feature_type='dspsift', feature_quality='high', matcher_type='flann',
              matcher_neighbors=64, gps_accuracy=.5, sfm_algorithm='incremental',
              camera_model='brown', camera_sharing='one_physical_camera',
              calibration='lab_seeded_self_calibration', automatic_growth=False,
              depth_max_dimension=640, depth_min_dimension=320,
              mesh_octree_depth=11, mesh_size=1000000, ortho_resolution_cm=5)
SELECTION = dict(initial_backbone_spacing_m=4., coverage_grid_m=5., candidate_time_step_s=.1,
                 initial_nominal_ground_height_bracket_m=[-20., 0., 20.],
                 direct_view_max_off_vertical_deg=70., direct_view_interior_margin_fraction=.06,
                 target_independent_views=3, minimum_triangulation_angle_deg=2.,
                 desired_convergence_angle_deg=10.)
EXECUTION = dict(threads=16, dense_threads=12, memory_gib=40, min_free_gb=30,
                 max_images=3000, max_pairs=200000, estimated_fixed_storage_gib=20,
                 estimated_storage_mib_per_image=40)
VALIDATION = dict(minimum_registered_fraction=.95, minimum_main_component_fraction=.95,
                  maximum_mean_reprojection_px=3.)


def load(path, *, smoke=False):
    m = json.loads(Path(path).read_text())
    canonical(m)
    allowed = set('schema region_id raw_root flight_ids projected_crs physical_camera_group terrain_retrieval_only selection recipe execution validation runtime_reference'.split())
    if set(m) - allowed:
        raise ValueError(f'Unsupported ODM mission keys: {sorted(set(m)-allowed)}')
    if m.get('schema') != SCHEMA:
        raise ValueError('Expected region-odm-v1')
    ids = m.get('flight_ids', [])
    if not ids or len(ids) != len(set(ids)) or any(not isinstance(f, str) or Path(f).name != f or f in ('.', '..') for f in ids):
        raise ValueError('flight_ids must be unique directory names')
    m['flight_ids'] = sorted(ids)
    for key in ('raw_root', 'terrain_retrieval_only'):
        if not Path(m[key]).is_absolute():
            raise ValueError(f'{key} must be absolute')
    if not re.fullmatch(r'EPSG:(326|327)\d\d', m['projected_crs']):
        raise ValueError('Telemetry must use a UTM EPSG CRS')
    if not m.get('physical_camera_group'):
        raise ValueError('Declare the shared physical camera')
    supplied = m.get('recipe', {})
    if set(supplied) - set(RECIPE) or any(v != RECIPE[k] for k, v in supplied.items()):
        raise ValueError('This version supports only the accepted ODM recipe; changing it requires a new recipe version')
    m['recipe'] = dict(RECIPE)
    for section, defaults in [('selection', SELECTION), ('execution', EXECUTION), ('validation', VALIDATION)]:
        supplied = m.get(section, {})
        allowed_keys = set(defaults) | ({'regional_consolidation'} if section == 'selection' else set())
        if set(supplied) - allowed_keys:
            raise ValueError(f'Unsupported {section} settings')
        m[section] = {**defaults, **supplied}
    s = m['selection']
    s['regional_consolidation'] = regional_selection_settings(s)
    if not s['regional_consolidation']['enabled']:
        raise ValueError('Accepted recipe requires regional consolidation for one or N flights')
    for key, value in s.items():
        if key in ('regional_consolidation', 'initial_nominal_ground_height_bracket_m'):
            continue
        if type(value) not in (int, float) or value <= 0:
            raise ValueError(f'Invalid selection.{key}')
    if not s['initial_nominal_ground_height_bracket_m'] or not all(type(v) in (float, int) for v in s['initial_nominal_ground_height_bracket_m']):
        raise ValueError('Invalid ground height bracket')
    e = m['execution']
    for key, value in e.items():
        if type(value) not in (int, float) or value <= 0:
            raise ValueError(f'Invalid execution.{key}')
    if not 1 <= e['threads'] <= 16 or not 1 <= e['dense_threads'] <= e['threads'] or not 32 <= e['memory_gib'] <= 40:
        raise ValueError('Accepted resource envelope: <=16 threads, dense <=threads, 32..40 GiB RAM')
    for k in ('threads', 'dense_threads', 'memory_gib', 'max_images', 'max_pairs'):
        if type(e[k]) is not int:
            raise ValueError(f'execution.{k} must be an integer')
    v = m['validation']
    if not all(0 < v[k] <= 1 for k in ('minimum_registered_fraction', 'minimum_main_component_fraction')) or v['maximum_mean_reprojection_px'] <= 0:
        raise ValueError('Invalid sparse validation thresholds')
    runtime = m['runtime_reference']
    if set(runtime) != {'image_digest_verified_available', 'bulk_output_root'} or runtime['image_digest_verified_available'] != IMAGE:
        raise ValueError('Use the pinned accepted ODM image and an explicit bulk_output_root')
    if not Path(runtime['bulk_output_root']).is_absolute():
        raise ValueError('bulk_output_root must be absolute')
    e.update(smoke=bool(smoke), max_initial_images=30 if smoke else None)
    return m
