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
    parser.add_argument('--iterations', type=int, default=200)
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
    for name,value in dict(PYTHONPATH='/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',SCAN_NATIVE_IMAGE=IMAGE,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8').items():
        cmd += ['-e',name+'='+value]
    cmd += ['--entrypoint','/code/venv/bin/python',IMAGE,'-m','scene_recon.region.scan_bundle']
    for name in ('run','audit','output','mode','iterations'):
        cmd += ['--'+name,str(getattr(args,name))]
    subprocess.run(cmd,check=True)


if __name__=='__main__':
    main()
