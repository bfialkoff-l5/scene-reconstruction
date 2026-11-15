#!/usr/bin/env python3
"""Run bounded, sequential matching A/B validation; never promote production."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_recon.region.schema import atomic_json


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=200)
    args=parser.parse_args()
    if args.iterations<1:parser.error('Iterations must be positive')
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    repo=Path(__file__).resolve().parents[1]
    sources={str(p.relative_to(repo)):sha(p) for folder in ('src','scripts')
             for p in (repo/folder).rglob('*.py')}
    identity=dict(manifest_sha256=sha(args.manifest),sources=sources,iterations=args.iterations)
    receipt=root/'suite-inputs.json'
    if receipt.exists() and json.loads(receipt.read_text())!=identity:
        raise ValueError('Suite source/inputs changed; inspect before resuming')
    atomic_json(receipt,identity)
    manifest=json.loads(args.manifest.read_text())
    site=None;stage=None
    def execute(cmd):
        for name,digest in sources.items():
            if sha(repo/name)!=digest:raise ValueError('Source changed during suite: '+name)
        atomic_json(root/'suite-status.json',dict(status='running',site=site,stage=stage,updated_unix=time.time()))
        print(time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),site,stage,flush=True)
        subprocess.run(cmd,check=True)
    try:
        for spec in manifest['sites']:
            site=spec['site'];out=root/site
            # Cooperate with a manually started sparse checkpoint. Acquire and
            # release its native lock before validating/reusing the receipt.
            for arm in ('control','candidate'):
                p=out/('sparse-'+arm+'.lock')
                if p.exists():
                    with p.open('a') as pending:fcntl.flock(pending,fcntl.LOCK_EX)
            for stage in ('sparse-control','sparse-candidate','audit','quality-native'):
                execute([sys.executable,str(repo/'scripts/run-pair-refinement.py'),
                    '--manifest',str(args.manifest),'--output',str(root),'--site',site,'--stage',stage])
            if json.loads((out/'matching.json').read_text()).get('no_op'):continue
            for arm in ('control','candidate'):
                stage='scan-'+arm
                execute([sys.executable,str(repo/'scripts/run-scan-bundle.py'),
                    '--run',str(out/arm),'--audit',str(out/(arm+'-audit')),
                    '--output',str(out/(arm+'-scan')),'--mode','scan-xy','--iterations',str(args.iterations)])
            stage='quality-scan'
            execute([sys.executable,str(repo/'scripts/run-pair-refinement.py'),
                '--manifest',str(args.manifest),'--output',str(root),'--site',site,'--stage',stage])
        atomic_json(root/'suite-status.json',dict(status='complete',updated_unix=time.time(),production_promoted=False,
            next_stage='Inspect convergence, common-population residuals, coverage and uncertainty before regenerating dense products.'))
    except Exception as exc:
        atomic_json(root/'suite-status.json',dict(status='failed',site=site,stage=stage,error=str(exc),updated_unix=time.time()))
        raise


if __name__=='__main__':main()
