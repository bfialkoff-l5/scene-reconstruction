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


def image_cache_aliases(run):
    """Expose relocated archived pixels at their immutable cached index paths."""
    source=run/'sparse/odm_input/images'
    index=run/'sparse/odm_input/opensfm/image_list.txt'
    paths=[Path(line) for line in index.read_text().splitlines() if line]
    expected=(run/'sparse/odm_input/img_list.txt').read_text().splitlines()
    if [p.name for p in paths]!=expected or len(set(expected))!=len(expected):
        raise ValueError('Cached image identities/order do not match the original input list')
    aliases=[]
    for parent in sorted({p.parent for p in paths}):
        if not parent.is_absolute() or parent.parts[-3:]!=('sparse','odm_input','images'):
            raise ValueError('Unexpected absolute cached image directory')
        if parent!=source and not parent.is_relative_to(run):aliases.append((source,parent))
    if aliases and any(not (source/name).is_file() for name in expected):
        raise ValueError('Relocated source images are missing')
    return aliases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=('plan','match','sparse-control','sparse-candidate','audit','quality-native','quality-scan'),default='plan')
    parser.add_argument('--site',help='Optional manifest site label for a staged checkpoint')
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text());root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.site and args.site not in {site['site'] for site in manifest['sites']}:
        parser.error('Requested site is absent from manifest')
    if shutil.disk_usage(root).free<50*2**30:parser.error('Need50GiB storage reserve')
    saved=root/'manifest.json'
    if saved.exists() and json.loads(saved.read_text())!=manifest:raise ValueError('Suite inputs changed')
    atomic_json(saved,manifest)
    uid,gid=os.environ.get('SUDO_UID',str(os.getuid())),os.environ.get('SUDO_GID',str(os.getgid()))
    repo=Path(__file__).resolve().parents[1]
    for site in manifest['sites']:
        label=site['site']
        if args.site and label!=args.site:continue
        if Path(label).name!=label or label in ('.','..'):raise ValueError('Invalid site label')
        run,geometry=Path(site['run']).resolve(),Path(site['geometry']).resolve()
        out=root/label;out.mkdir(exist_ok=True)
        if out.is_relative_to(run) or run.is_relative_to(out):raise ValueError('Inputs/outputs overlap')
        if os.geteuid()==0:os.chown(out,int(uid),int(gid))
        if args.stage.startswith(('sparse-','quality-')) or args.stage=='audit':
            matching=json.loads((out/'matching.json').read_text())
            if matching.get('no_op'):
                print(label,'No matching changes; retaining original sparse solution',flush=True)
                continue
        atomic_json(root/'status.json',dict(status='running',site=label,stage=args.stage))
        memory='12g' if args.stage=='plan' else '40g' if args.stage.startswith('sparse-') else '24g'
        cmd=['docker','run','--rm','--network','none','--memory',memory,'--memory-swap',memory,'--cpus','8','--user',uid+':'+gid]
        for source,target,ro in ((repo,Path('/experiment'),True),(run,run,True),(geometry,geometry,True),(out,out,False)):
            cmd+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if ro else '')]
        if args.stage.startswith('sparse-'):
            for source,target in image_cache_aliases(run):
                cmd+=['--mount',f'type=bind,source={source},target={target},readonly']
        if args.stage=='audit':
            audit=Path(site['audit']).resolve()
            cmd+=['--mount',f'type=bind,source={audit},target={audit},readonly']
        for name,value in dict(PYTHONPATH='/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8').items():
            cmd+=['-e',name+'='+value]
        module='pair_refinement' if args.stage=='plan' else 'pair_sparse' if args.stage.startswith('sparse-') else 'pair_scan_audit' if args.stage=='audit' else 'pair_quality' if args.stage.startswith('quality-') else 'pair_matching'
        cmd+=['--entrypoint','/code/venv/bin/python',IMAGE,'-m','scene_recon.region.'+module,'--output',str(out)]
        if args.stage=='audit':cmd+=['--audit',str(audit)]
        elif args.stage.startswith('quality-'):cmd+=['--geometry-mode',args.stage.split('-')[1]]
        else:cmd+=['--run',str(run)]
        if args.stage=='plan':cmd+=['--geometry',str(geometry),'--maximum-new-neighbors',str(manifest.get('maximum_new_neighbors',8))]
        if args.stage.startswith('sparse-'):cmd+=['--arm',args.stage.split('-')[1]]
        try:
            with (out/(args.stage+'.log')).open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        except Exception as exc:
            atomic_json(root/'status.json',dict(status='failed',site=label,error=str(exc)));raise
        report=json.loads((out/('plan.json' if args.stage=='plan' else 'common-scan-audit.json' if args.stage=='audit' else args.stage+'.json' if args.stage.startswith(('sparse-','quality-')) else 'matching.json')).read_text())
        print(label,report.get('counts',dict(retained_new_pairs=report.get('retained_new_pairs'),old_tracks_merged=report.get('old_tracks_merged'))),flush=True)
    atomic_json(root/'status.json',dict(status='complete',stage=args.stage))


if __name__=='__main__':main()
