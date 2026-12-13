"""Idempotent viewer import; run with WebODM's manage.py shell.

REVIEW_SITE selects eitan (default), bislah or dvira. REVIEW_WAIT=1 serializes
native asset indexing to avoid simultaneous large Entwine builds.

Only display derivatives are generated. Read-only source mounts protect the
reconstruction products. No processing node is configured or used.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime, timezone

from django.contrib.auth.models import User
from django.conf import settings
from app.models import Project, Task
from app import pending_actions
from nodeodm import status_codes
from worker.tasks import process_task
from PIL import Image

DISPLAY_TEXTURE_MAX_EDGE = 1024


def copy_once(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    tmp = dst.with_name(dst.name + '.importing')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def sync_registered_image_count(task):
    shots_path = Path(task.assets_path('odm_report', 'shots.geojson'))
    images_path = Path(task.assets_path('images.json'))
    if shots_path.is_file() and images_path.is_file():
        names = {f['properties']['filename'] for f in json.loads(shots_path.read_text())['features']}
        images = json.loads(images_path.read_text())
        filtered = [im for im in images if im['filename'] in names]
        if len(filtered) != len(images):
            images_path.write_text(json.dumps(filtered))
        task.images_count = len(names)
        task.save(update_fields=['images_count'])


def prepare_display_textures(task, native):
    """Bound browser texture memory; originals are read-only and unchanged."""
    if native is None:
        return
    record_path = Path(task.assets_path('review-display-textures.json'))
    if record_path.is_file():
        record = json.loads(record_path.read_text())
        if record.get('max_edge') == DISPLAY_TEXTURE_MAX_EDGE:
            return
    textures = []
    for src in sorted((native / 'odm_texturing').glob('*.png')):
        dst = Path(task.assets_path('odm_texturing', src.name))
        with Image.open(src) as im:
            original_size = im.size
            if max(original_size) > DISPLAY_TEXTURE_MAX_EDGE:
                # Decode only one texture at a time; never load orthos here.
                im.thumbnail((DISPLAY_TEXTURE_MAX_EDGE, DISPLAY_TEXTURE_MAX_EDGE), Image.Resampling.LANCZOS)
                tmp = dst.with_name(dst.name + '.display-tmp')
                im.save(tmp, format='PNG', compress_level=3)
                tmp.replace(dst)
            textures.append({'name': src.name, 'original_size': original_size, 'display_size': im.size})
    record_path.write_text(json.dumps({'max_edge': DISPLAY_TEXTURE_MAX_EDGE,
        'geometry_unchanged': True, 'original_mesh_source': str(native / 'odm_texturing'),
        'textures': textures}, indent=2))
    print(f'Prepared {len(textures)} browser textures for {task.name}', flush=True)


def wait_until_ready(task):
    if not wait_for_import:
        return
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        task.refresh_from_db()
        if task.status == status_codes.COMPLETED:
            return
        if task.last_error:
            raise RuntimeError(task.last_error)
        time.sleep(2)
    raise TimeoutError(f'Viewer import timed out: {task.pk}')


site = os.environ.get('REVIEW_SITE', 'eitan')
if site not in ['eitan', 'bislah', 'dvira']:
    raise ValueError('Unsupported site: ' + site)
label = site.title()
baseline_root = Path('/sources/baseline') if site == 'eitan' else Path('/sources/sites') / site / 'baseline'
scan_root = Path('/sources/scan') if site == 'eitan' else Path('/sources/sites') / site / 'scan'
reference_path = Path('/sources/reference/Eitan.gpkg') if site == 'eitan' else Path('/sources/sites') / site / 'reference.gpkg'
wait_for_import = os.environ.get('REVIEW_WAIT', '0') == '1'
user = User.objects.get(username='admin')
project, _ = Project.objects.get_or_create(
    owner=user, name=f'{label} — baseline / SCAN / reference',
    defaults={'description': f'Preserved dense baseline and SCAN XY reconstruction, compared against the original {label} reference ortho. Viewer imports only; no reconstruction rerun.'},
)
media = Path(settings.MEDIA_ROOT)
manifest = {'project': project.pk, 'created_at': datetime.now(timezone.utc).isoformat(), 'tasks': {}}
shared_images = media / 'review-shared' / f'{site}-original-images'

specs = [
    ('reference', f'01 · Reference ortho — {label}.gpkg', None),
    ('baseline', '02 · Dense baseline — no SCAN', baseline_root / 'dense/odm_input'),
    ('scan', '03 · Dense reconstruction — SCAN XY', scan_root / 'dense/odm_input'),
]
for key, name, native in specs:
    task, created = Task.objects.get_or_create(project=project, name=name,
        defaults={'auto_processing_node': False, 'partial': True, 'import_url': 'file://external'})
    manifest['tasks'][key] = {'id': str(task.pk), 'name': name,
        'map': f'/map/project/{project.pk}/task/{task.pk}/',
        'model': f'/3d/project/{project.pk}/task/{task.pk}/'}
    if task.status == status_codes.COMPLETED:
        sync_registered_image_count(task)
        prepare_display_textures(task, native)
        print(f'Already imported: {key} {task.pk}', flush=True)
        continue
    if not task.partial:
        print(f'Already queued/running: {key} {task.pk}', flush=True)
        wait_until_ready(task)
        continue
    task.create_task_directories()
    ortho = Path(task.assets_path('odm_orthophoto', 'odm_orthophoto.tif'))
    ortho.parent.mkdir(parents=True, exist_ok=True)
    if native is None:
        if not ortho.exists():
            # GDAL's COG driver uses bounded blocks and builds display overviews.
            # Preserve reference coordinates/pixels; do not warp or align imagery.
            subprocess.run(['gdal_translate', '-of', 'COG', '-co', 'COMPRESS=DEFLATE',
                '-co', 'NUM_THREADS=2', '-co', 'BIGTIFF=IF_SAFER',
                str(reference_path), str(ortho)], check=True)
        source = str(reference_path)
    else:
        chosen = scan_root / 'deliverables/dense-ortho-fixed-aoi.tif' if key == 'scan' else native / 'odm_orthophoto/odm_orthophoto.tif'
        copy_once(chosen, ortho)
        for filename in ['odm_georeferenced_model.laz', 'coords.txt', 'odm_georeferencing_model_geo.txt', 'proj.txt']:
            src = native / 'odm_georeferencing' / filename
            if src.is_file():
                copy_once(src, task.assets_path('odm_georeferencing', filename))
        for src in sorted((native / 'odm_texturing').iterdir()):
            if src.is_file():
                copy_once(src, task.assets_path('odm_texturing', src.name))
        for filename in ['shots.geojson', 'report.pdf', 'stats.json']:
            src = native / 'odm_report' / filename
            if src.is_file():
                copy_once(src, task.assets_path('odm_report', filename))
        for filename in ['cameras.json', 'images.json']:
            if (native / filename).is_file():
                copy_once(native / filename, task.assets_path(filename))
        shots = json.loads((native / 'odm_report/shots.geojson').read_text())['features']
        for feat in shots:
            filename = feat['properties']['filename']
            # Identical selected source images shared between the two imports.
            cached = shared_images / filename
            copy_once(baseline_root / 'sparse/odm_input/images' / filename, cached)
            dest = Path(task.task_path(filename))
            if not dest.exists():
                os.link(cached, dest)
        task.images_count = len(shots)
        source = str(native)
    provenance = {'source': source, 'viewer_only': True, 'scan_altitude_unverified': True,
        'reference': str(reference_path),
        'notes': 'Ortho coordinates preserved. Mesh local XY offset supplied by original coords.txt; LAZ is already global. SCAN fixed-AOI ortho is used for comparison.'}
    Path(task.assets_path('review-import.json')).write_text(json.dumps(provenance, indent=2))
    sync_registered_image_count(task)
    prepare_display_textures(task, native)
    task.partial = False
    task.status = status_codes.RUNNING
    task.pending_action = pending_actions.IMPORT
    task.save()
    process_task.delay(str(task.pk))
    print(f'Queued viewer import: {key} {task.pk}', flush=True)
    wait_until_ready(task)

if site == 'eitan':
    (media / 'review-manifest.json').write_text(json.dumps(manifest, indent=2))
catalog_dir = media / 'review-sites'
catalog_dir.mkdir(exist_ok=True)
manifest.update({'site': site, 'label': label})
(catalog_dir / f'{site}.json').write_text(json.dumps(manifest, indent=2))
sites = []
for filename in ['eitan.json', 'bislah.json', 'dvira.json']:
    p = catalog_dir / filename
    if p.is_file():
        sites.append(json.loads(p.read_text()))
catalog_tmp = catalog_dir / 'sites.json.tmp'
catalog_tmp.write_text(json.dumps({'sites': sites}, indent=2))
catalog_tmp.replace(catalog_dir / 'sites.json')
print(json.dumps(manifest, indent=2), flush=True)
