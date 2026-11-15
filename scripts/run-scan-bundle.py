#!/usr/bin/env python3
"""Site-independent pinned native SCAN BA launcher; source inputs stay read-only."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

IMAGE = 'sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'audit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--mode', choices=('image-only', 'scan-xy'), required=True)
    parser.add_argument('--iterations', type=int, default=40)
    parser.add_argument('--native-image', default=IMAGE)
    parser.add_argument('--camera-policy',type=Path)
    parser.add_argument('--warm-start',action='store_true')
    parser.add_argument('--landmark-anchors',type=Path)
    parser.add_argument('--anchor-representation',choices=('latent','linked'),default='linked')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('iterations must be positive')
    args.run, args.audit, args.output = (p.resolve() for p in (args.run,args.audit,args.output))
    for p in (args.run/'sparse/odm_input/opensfm/reconstruction.json', args.audit/'controls.json.gz',args.audit/'audit.json'):
        if not p.is_file():
            parser.error(f'Missing input: {p}')
    if any(args.output == p or args.output.is_relative_to(p) or p.is_relative_to(args.output)
           for p in (args.run,args.audit)):
        parser.error('Output must be separate from immutable inputs')
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < 50*2**30:
        parser.error('Refusing to consume 50 GiB storage reserve')
    uid,gid = os.environ.get('SUDO_UID',str(os.getuid())),os.environ.get('SUDO_GID',str(os.getgid()))
    if os.geteuid()==0:
        os.chown(args.output,int(uid),int(gid))
    repo=Path(__file__).resolve().parents[1]
    cmd=['docker','run','--rm','--network','none','--memory','12g','--memory-swap','12g','--cpus','8','--user',uid+':'+gid]
    for source,target,readonly in ((repo,Path('/experiment'),True),(args.run,args.run,True),(args.audit,args.audit,True),(args.output,args.output,False)):
        cmd += ['--mount',f'type=bind,source={source},target={target}'+(',readonly' if readonly else '')]
    if not args.native_image.startswith('sha256:') or len(args.native_image)!=71:
        parser.error('Native image must be an immutable content ID')
    if args.camera_policy:
        args.camera_policy=args.camera_policy.resolve()
        cmd += ['--mount',f'type=bind,source={args.camera_policy},target=/camera-policy.json,readonly']
    if args.landmark_anchors:
        args.landmark_anchors=args.landmark_anchors.resolve()
        cmd += ['--mount',f'type=bind,source={args.landmark_anchors},target=/landmark-anchors.json,readonly']
    for name,value in dict(PYTHONPATH='/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',SCAN_NATIVE_IMAGE=args.native_image,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8').items():
        cmd += ['-e',name+'='+value]
    cmd += ['--entrypoint','/code/venv/bin/python',args.native_image,'-m','scene_recon.region.scan_bundle']
    for name in ('run','audit','output','mode','iterations'):
        cmd += ['--'+name,str(getattr(args,name))]
    if args.camera_policy:
        cmd += ['--camera-policy','/camera-policy.json']
    if args.warm_start: cmd+=['--warm-start']
    if args.landmark_anchors: cmd+=['--landmark-anchors','/landmark-anchors.json','--anchor-representation',args.anchor_representation]
    subprocess.run(cmd,check=True)


if __name__=='__main__':
    main()
