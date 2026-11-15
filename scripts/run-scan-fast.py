#!/usr/bin/env python3
"""Render an isolated fast ortho from a converged fixed-camera SCAN result."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

IMAGE='sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','baseline','candidate','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--preserve-initial-boundary',action='store_true',
        help='Use the baseline automatic boundary throughout product generation')
    args=parser.parse_args()
    args.run,args.baseline,args.candidate,args.output=(p.resolve() for p in (args.run,args.baseline,args.candidate,args.output))
    result=json.loads((args.candidate/'result.json').read_text())
    boundary=args.baseline/'fast/odm_input/odm_georeferencing/odm_georeferenced_model.bounds.gpkg'
    if args.preserve_initial_boundary and not boundary.is_file():parser.error('Initial baseline boundary is missing')
    if not result['solver']['converged'] or not result['shared_camera_unchanged']:
        parser.error('Require converged SCAN geometry with unchanged calibration relative to its own freshly rectified sparse run')
    if any(args.output==p or args.output.is_relative_to(p) or p.is_relative_to(args.output)
           for p in (args.run,args.baseline,args.candidate)):
        parser.error('Output must be separate from immutable inputs')
    args.output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.output).free<50*2**30:parser.error('Need 50 GiB storage reserve')
    uid,gid=os.environ.get('SUDO_UID',str(os.getuid())),os.environ.get('SUDO_GID',str(os.getgid()))
    if os.geteuid()==0:os.chown(args.output,int(uid),int(gid))
    repo=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(repo/'src'))
    from scene_recon.region.image_cache import image_cache_aliases
    cmd=['docker','run','--rm','--init','--gpus','all','--network','none','--memory','40g','--memory-swap','40g','--cpus','8','--user',uid+':'+gid]
    for source,target,ro in ((repo,Path('/experiment'),True),(args.baseline,args.baseline,True),
                             (args.run,args.run,True),(args.candidate,args.candidate,True),(args.output,args.output,False)):
        cmd+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if ro else '')]
    for source,target in image_cache_aliases(args.baseline):
        cmd+=['--mount',f'type=bind,source={source},target={target},readonly']
    env=dict(PYTHONPATH='/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',
        SCAN_NATIVE_IMAGE=IMAGE,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
    for key,value in env.items():cmd+=['-e',key+'='+value]
    cmd+=['--entrypoint','/code/venv/bin/python',IMAGE,'-m','scene_recon.region.scan_fast',
        '--run',str(args.run),'--candidate',str(args.candidate),'--output',str(args.output)]
    if args.preserve_initial_boundary:cmd+=['--boundary-source',str(boundary)]
    (args.output/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    subprocess.run(cmd,check=True)


if __name__=='__main__':main()
