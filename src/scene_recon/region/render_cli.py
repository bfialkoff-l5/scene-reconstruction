"""Optional, reproducible real-flight comparison; never changes the solved run."""
from __future__ import annotations
import argparse
import fcntl
import json
import hashlib
import math
import os
from pathlib import Path
import subprocess

from .preflight import sha256
from .runtime import IMAGE, NATIVE_BASE, source_digest
from .schema import atomic_json


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--flight',required=True)
    p.add_argument('--stream')
    p.add_argument('--frame',type=int,required=True)
    p.add_argument('--start',type=float,required=True,help='Source video seconds')
    p.add_argument('--duration',type=float,default=12.)
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    a.run=a.run.resolve();a.output=a.output.resolve()
    if a.frame<0 or a.start<0 or not math.isfinite(a.start) or not math.isfinite(a.duration) or not 0<a.duration<=120 or not 1<=a.fps<=60:
        p.error('Require nonnegative frame/start, duration in (0,120] and fps in [1,60]')
    if abs(a.duration*a.fps-round(a.duration*a.fps))>1e-6:
        p.error('Duration must contain a whole number of output frames')
    if a.output==a.run or a.output.is_relative_to(a.run):
        p.error('Preview output must be separate from the frozen reconstruction run')
    return a


def selected_row(a):
    rows=json.loads((a.run/'rows.json').read_text())
    matches=[r for r in rows if r['flight']==a.flight and r['frame']==a.frame and (a.stream is None or r['stream']==a.stream)]
    if len(matches)!=1:raise ValueError('Still must identify exactly one selected frame; specify --stream if ambiguous')
    return matches[0]


def identity(a):
    row=selected_row(a)
    ds=a.run/'dense/odm_input'
    paths=[a.run/'rows.json',a.run/'deliverables/transform.json',Path(row['video_path'])]
    paths += [ds/'opensfm'/n for n in ('reconstruction.json','undistorted/reconstruction.json','tracks.csv')]
    paths += sorted(p for p in (ds/'odm_texturing').iterdir() if p.is_file() and p.suffix in ('.obj','.mtl','.png','.jpg'))
    paths += [Path(row['video_path']).parent/'_derived_v2'/f"gt_{row['stream']}.csv"]
    return dict(run=str(a.run),flight=a.flight,stream=row['stream'],frame=a.frame,start=a.start,
                duration=a.duration,fps=a.fps,image=IMAGE,renderer_image=os.environ['REGION_RENDER_IMAGE'],source=os.environ['REGION_RENDER_SOURCE'],
                files={str(p):sha256(p) for p in paths})


def prepare_native(a):
    import numpy as np
    from opensfm import dataset,pygeometry
    p=a.run/'dense/odm_input/opensfm';data=dataset.DataSet(str(p))
    u=dataset.UndistortedDataSet(data,str(p/'undistorted'))
    name=selected_row(a)['name']
    raw=next(r for r in data.load_reconstruction() if name in r.shots)
    rect=next(r for r in u.load_undistorted_reconstruction() if name+'.tif' in r.shots)
    rawcam=raw.shots[name].camera;shot=rect.shots[name+'.tif']
    x,y=pygeometry.compute_camera_mapping(rawcam,shot.camera,shot.camera.width,shot.camera.height)
    np.savez(a.output/'native-rectification-maps.npz',x=x,y=y)
    observations=data.load_tracks_manager().get_shot_observations(name)
    errors=np.array([(shot.project(rect.points[k].coordinates)-shot.camera.project(rawcam.pixel_bearing(v.point)))*max(shot.camera.width,shot.camera.height)
                     for k,v in observations.items() if k in rect.points])
    if len(errors)<100:raise ValueError('Still has fewer than 100 native observations')
    report=dict(native_observations=len(errors),median_reprojection_px=float(np.median(np.linalg.norm(errors,axis=1))),
                p90_reprojection_px=float(np.percentile(np.linalg.norm(errors,axis=1),90)),
                convention='Raw Brown bearings converted to the native rectified camera; original tracks remain raw')
    if report['median_reprojection_px']>=3:raise ValueError('Still fails native projection sanity check')
    atomic_json(a.output/'native-projection-check.json',report)


def worker(a):
    if json.loads((a.run/'status.json').read_text()).get('status')!='complete':raise ValueError('Render requires a completed run')
    signature=identity(a)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.with_name(a.output.name+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.output.exists():
            manifest=json.loads((a.output/'preview.json').read_text())
            if manifest['inputs']!=signature:raise ValueError('Preview inputs changed; use a new output directory')
            for name,entry in manifest['outputs'].items():
                if sha256(a.output/name)!=entry['sha256']:raise ValueError(f'Preview output changed: {name}')
            print('Verified existing preview:',a.output,flush=True)
            return
        final=a.output;a.output=final.with_name(final.name+'.partial')
        if a.output.exists():
            if json.loads((a.output/'inputs.json').read_text())!=signature:raise ValueError('Partial preview inputs changed; choose a new output directory')
        a.output.mkdir(exist_ok=True);atomic_json(a.output/'inputs.json',signature)
        prepare_native(a)
        from .render import render
        render(a)
        target=a.output/'deliverables/flight-side-by-side.mp4'
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(target),'-f','null','-'],check=True)
        metadata=json.loads((a.output/'report.json').read_text())
        # The work directory will be atomically renamed after validation.
        metadata['video_output']['path']=str(final/'deliverables'/target.name)
        atomic_json(a.output/'report.json',metadata)
        atomic_json(a.output/'deliverables/comparison-metadata.json',metadata)
        media={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted((a.output/'deliverables').iterdir()) if p.is_file() and p.name!='manifest.json'}
        atomic_json(a.output/'deliverables/manifest.json',dict(report=metadata,assets=media))
        assets={str(p.relative_to(a.output)):dict(bytes=p.stat().st_size,sha256=sha256(p))
                for p in sorted((a.output/'deliverables').iterdir()) if p.is_file()}
        if identity(a)!=signature:raise RuntimeError('Inputs changed while rendering; refusing publication')
        atomic_json(a.output/'preview.json',dict(complete=True,inputs=signature,outputs=assets,video_fully_decoded=True))
        a.output.rename(final)
        print('Preview complete and verified:',final/'deliverables',flush=True)


def launch(a):
    root=Path(__file__).resolve().parents[3]
    mission=json.loads((a.run/'mission.json').read_text())['mission']
    base=Path(mission['runtime_reference']['bulk_output_root']).parent.resolve()
    if not a.output.is_relative_to(base):raise ValueError(f'Preview output must be on bulk volume {base}')
    mounts=['--mount',f'type=bind,source={base},target={base}',
            '--mount',f'type=bind,source={root},target={root},readonly',
            '--mount',f'type=bind,source={Path(mission["raw_root"]).resolve()},target={Path(mission["raw_root"]).resolve()},readonly']
    if not a.run.is_relative_to(base):raise ValueError('Run must be on its declared bulk volume')
    build_files=[root/'scripts/Dockerfile.region-render',root/'scripts/requirements-render.txt']
    build_key=hashlib.sha256(b''.join(p.read_bytes() for p in build_files)).hexdigest()
    render_image='scene-recon-render:'+build_key[:24]
    inspected=subprocess.run(['docker','image','inspect',render_image],capture_output=True,text=True)
    if inspected.returncode:
        # BuildKit resolves digest-only references through a registry. Give the
        # already verified local engine a deterministic build alias instead.
        base_alias='scene-recon-render-base:'+IMAGE.split(':')[1][:24]
        subprocess.run(['docker','tag',IMAGE,base_alias],check=True)
        subprocess.run(['docker','build','--pull=false','--build-arg',f'BASE_IMAGE={base_alias}','--label',f'scene_recon.render_build={build_key}',
                        '-t',render_image,'-f',str(build_files[0]),str(root/'scripts')],check=True)
    description=json.loads(subprocess.check_output(['docker','image','inspect',render_image],text=True))[0]
    if description['Config']['Labels'].get('scene_recon.render_build')!=build_key:raise ValueError('Renderer image build identity changed')
    image_id=description['Id']
    native=f'{root / "src"}:{NATIVE_BASE}:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages'
    command=['docker','run','--rm','--gpus','all','--memory','12g','--memory-swap','12g','--cpus','4',
             '--user',f'{os.getuid()}:{os.getgid()}',*mounts,'-e','NVIDIA_DRIVER_CAPABILITIES=all',
             '-e',f'PYTHONPATH={native}','-e','PYTHONDONTWRITEBYTECODE=1','-e','OPENBLAS_NUM_THREADS=1',
             '-e',f'REGION_RENDER_SOURCE={source_digest(root)}','-e',f'REGION_RENDER_IMAGE={image_id}','--entrypoint','/code/venv/bin/python',image_id,
             '-m','scene_recon.region.render_cli','--_worker','--run',str(a.run),'--output',str(a.output),
             '--flight',a.flight,'--frame',str(a.frame),'--start',str(a.start),'--duration',str(a.duration),'--fps',str(a.fps)]
    if a.stream:command+=['--stream',a.stream]
    subprocess.run(command,check=True)


def main():
    a=arguments()
    if a._worker:worker(a)
    else:launch(a)


if __name__=='__main__':main()
