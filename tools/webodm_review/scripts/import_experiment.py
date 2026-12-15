"""Import an immutable experiment into an existing review site, without replacing tasks.

Run in WebODM manage.py shell with REVIEW_IMPORT_SPEC naming a visible JSON file.
"""
import json, os, shutil, time
from pathlib import Path
from PIL import Image
from django.conf import settings
from app.models import Project, Task
from app import pending_actions
from nodeodm import status_codes
from worker.tasks import process_task

spec = json.loads(Path(os.environ['REVIEW_IMPORT_SPEC']).read_text())
native = Path(spec['source'])
provenance = json.loads((native/'provenance.json').read_text())
project = Project.objects.get(pk=spec['project'])
task, _ = Task.objects.get_or_create(project=project, name=spec['name'], defaults={
    'auto_processing_node': False, 'partial': True, 'import_url': 'file://external'})
if not task.partial:
    old = json.loads(Path(task.assets_path('review-import.json')).read_text())
    if old['mesh_sha256'] != provenance['mesh_sha256']:
        raise ValueError('Existing task has a different surface; use a new name')
if task.partial:
    task.create_task_directories()
    for folder in ['odm_orthophoto', 'odm_georeferencing', 'odm_texturing', 'odm_report']:
        for src in (native/folder).iterdir():
            if not src.is_file(): continue
            dst = Path(task.assets_path(folder, src.name)); dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists(): shutil.copyfile(src, dst)
    for name in ['images.json', 'cameras.json']:
        dst = Path(task.assets_path(name))
        if not dst.exists(): shutil.copyfile(native/name, dst)
    max_texture_size = int(spec.get('max_texture_size', 4096))
    for src in (native/'odm_texturing').glob('*.png'):
        with Image.open(src) as image:
            if max_texture_size > 0 and max(image.size) > max_texture_size:
                image.thumbnail((max_texture_size, max_texture_size), Image.Resampling.LANCZOS)
                image.save(task.assets_path('odm_texturing', src.name), compress_level=3)
    for src in (native/'images').iterdir():
        dst = Path(task.task_path(src.name))
        if not dst.exists(): dst.symlink_to(src)
    task.images_count=len(json.loads((native/'odm_report/shots.geojson').read_text())['features'])
    Path(task.assets_path('review-import.json')).write_text(json.dumps(provenance,indent=2))
    task.partial=False;task.status=status_codes.RUNNING;task.pending_action=pending_actions.IMPORT
    task.save();process_task.delay(str(task.pk))
deadline=time.monotonic()+3600
while task.status!=status_codes.COMPLETED:
    if task.last_error: raise RuntimeError(task.last_error)
    if time.monotonic()>deadline: raise TimeoutError('Viewer asset import timed out')
    time.sleep(5);task.refresh_from_db()
catalog=Path(settings.MEDIA_ROOT)/'review-sites';record=catalog/(spec['site']+'.json')
site=json.loads(record.read_text())
entry=dict(id=str(task.pk),name=task.name,label=spec['label'],experimental=True,
    cloud_role=provenance.get('cloud_role'),
    map=f'/map/project/{project.pk}/task/{task.pk}/',model=f'/3d/project/{project.pk}/task/{task.pk}/')
existing=site['tasks'].get(spec['variant'])
if existing and existing['id']!=str(task.pk): raise ValueError('Variant already belongs to another task')
site['tasks'][spec['variant']]=entry
tmp=record.with_suffix('.json.tmp');tmp.write_text(json.dumps(site,indent=2));tmp.replace(record)
records=[json.loads((catalog/(name+'.json')).read_text()) for name in ['eitan','bislah','dvira'] if (catalog/(name+'.json')).exists()]
tmp=catalog/'sites.json.tmp';tmp.write_text(json.dumps(dict(sites=records),indent=2));tmp.replace(catalog/'sites.json')
result=dict(ready=True,project=project.pk,task=str(task.pk),entry=entry,variant=spec['variant'])
(Path(settings.MEDIA_ROOT)/('experiment-'+spec['variant']+'.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
