#!/usr/bin/env python3
"""Run a common cross-flight refinement stage on a manifest of regional runs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_recon.region.schema import atomic_json

IMAGE='sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text());root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free<50*2**30:parser.error('Need50GiB storage reserve')
    saved=root/'manifest.json'
    if saved.exists() and json.loads(saved.read_text())!=manifest:raise ValueError('Suite inputs changed')
    atomic_json(saved,manifest)
    uid,gid=os.environ.get('SUDO_UID',str(os.getuid())),os.environ.get('SUDO_GID',str(os.getgid()))
    repo=Path(__file__).resolve().parents[1]
    for site in manifest['sites']:
        label=site['site']
        if Path(label).name!=label or label in ('.','..'):raise ValueError('Invalid site label')
        run,geometry=Path(site['run']).resolve(),Path(site['geometry']).resolve()
        out=root/label;out.mkdir(exist_ok=True)
        if out.is_relative_to(run) or run.is_relative_to(out):raise ValueError('Inputs/outputs overlap')
        if os.geteuid()==0:os.chown(out,int(uid),int(gid))
        atomic_json(root/'status.json',dict(status='running',site=label,stage='plan'))
        cmd=['docker','run','--rm','--network','none','--memory','12g','--memory-swap','12g','--cpus','8','--user',uid+':'+gid]
        for source,target,ro in ((repo,Path('/experiment'),True),(run,run,True),(geometry,geometry,True),(out,out,False)):
            cmd+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if ro else '')]
        for name,value in dict(PYTHONPATH='/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8').items():
            cmd+=['-e',name+'='+value]
        cmd+=['--entrypoint','/code/venv/bin/python',IMAGE,'-m','scene_recon.region.pair_refinement','--run',str(run),'--geometry',str(geometry),'--output',str(out),'--maximum-new-neighbors',str(manifest.get('maximum_new_neighbors',8))]
        try:
            with (out/'plan.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        except Exception as exc:
            atomic_json(root/'status.json',dict(status='failed',site=label,error=str(exc)));raise
        print(label,json.loads((out/'plan.json').read_text())['counts'],flush=True)
    atomic_json(root/'status.json',dict(status='complete',stage='plan'))


if __name__=='__main__':main()
