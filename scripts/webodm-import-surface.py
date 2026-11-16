"""Import the isolated surface experiment; never replace accepted site tasks."""
import json,os,shutil,time
from pathlib import Path
from django.contrib.auth.models import User
from django.conf import settings
from app.models import Project,Task
from app import pending_actions
from nodeodm import status_codes
from worker.tasks import process_task
from PIL import Image
root=Path('/webodm/build/static/review/experiments/dvira-surface-reconstruction');native=root/'native-source'
source=json.loads((native/'provenance.json').read_text())
user=User.objects.get(username='admin');project,_=Project.objects.get_or_create(owner=user,name='Dvira — camera-aware surface experiment',defaults={'description':'Graph-cut and photographic mesh refinement. Separate experimental task; source cloud is reused input, not refined output.'})
task,_=Task.objects.get_or_create(project=project,name='Graph-cut + photographic refinement — mesh / input cloud',defaults={'auto_processing_node':False,'partial':True,'import_url':'file://external'})
if not task.partial:
 record=Path(task.assets_path('review-import.json'))
 if not record.exists() or json.loads(record.read_text()).get('mesh_sha256')!=source['mesh_sha256']:raise ValueError('Existing viewer task belongs to a different surface')
if task.partial:
 task.create_task_directories()
 def copy(src,dst):
  src=Path(src);dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
  if not dst.exists():shutil.copyfile(src,dst)
 for directory in ['odm_orthophoto','odm_georeferencing','odm_texturing','odm_report']:
  for src in (native/directory).iterdir():
   if src.is_file():copy(src,task.assets_path(directory,src.name))
 for name in ['images.json','cameras.json']:copy(native/name,task.assets_path(name))
 # Bound browser GPU texture memory; the downloadable archive stays full size.
 for src in (native/'odm_texturing').glob('*.png'):
  dst=Path(task.assets_path('odm_texturing',src.name))
  with Image.open(src) as im:
   if max(im.size)>2048:im.thumbnail((2048,2048),Image.Resampling.LANCZOS);im.save(dst,format='PNG',compress_level=3)
 for src in (native/'images').iterdir():
  dest=Path(task.task_path(src.name))
  if not dest.exists():dest.symlink_to(src)
 task.images_count=len(json.loads((native/'odm_report/shots.geojson').read_text())['features'])
 Path(task.assets_path('review-import.json')).write_text(json.dumps(dict(source,viewer_only=True,browser_texture_max_edge=2048),indent=2))
 task.partial=False;task.status=status_codes.RUNNING;task.pending_action=pending_actions.IMPORT;task.save();process_task.delay(str(task.pk))
manifest=dict(project=project.pk,task=str(task.pk),name=task.name,model=f'/3d/project/{project.pk}/task/{task.pk}/',map=f'/map/project/{project.pk}/task/{task.pk}/',source=source)
(Path(settings.MEDIA_ROOT)/'dvira-surface-experiment.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)

deadline=time.monotonic()+3600
while task.status!=status_codes.COMPLETED:
 if task.last_error:raise RuntimeError(task.last_error)
 if time.monotonic()>deadline:raise TimeoutError("Experiment viewer import timed out")
 time.sleep(5);task.refresh_from_db()
manifest["ready"]=True
(Path(settings.MEDIA_ROOT)/"dvira-surface-experiment.json").write_text(json.dumps(manifest,indent=2))
print("Surface experiment viewer ready",flush=True)
