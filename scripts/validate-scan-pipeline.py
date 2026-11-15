#!/usr/bin/env python3
"""Run one uniform sparse policy on an explicit multi-site development suite."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_recon.region.schema import atomic_json
from scene_recon.region.solver_report import solver_status


def compare(old,new,old_report,policy):
    identity=('baseline_sha256','controls_sha256','audit_sha256','mode','native_image')
    if any(old['inputs'][k]!=new['inputs'][k] for k in identity) or old['graph']!=new['graph']:
        raise ValueError('Baseline, controls, engine or frozen graph changed')
    changes={}
    checks={'converged':new['solver']['converged'],
            'baseline_unchanged':new['baseline_unchanged'],
            'camera_unchanged':new['shared_camera_unchanged']}
    for field in ('mean_px','p90_px'):
        a,b=old['after_image'][field],new['after_image'][field]
        changes['image_'+field]=dict(before=a,after=b,fraction_change=b/a-1)
        checks['image_'+field]=b<=a*(1+policy['maximum_image_mean_or_p90_regression_fraction'])
    strata={'both_holdout':(old['after_scan']['splits']['both_holdout'],new['after_scan']['splits']['both_holdout'])}
    strata.update({f'flight:{flight}':(old['after_scan']['heldout_by_flight'][flight],value)
                   for flight,value in new['after_scan']['heldout_by_flight'].items()})
    for key,(a,b) in strata.items():
        changes[key]={}
        for field in ('median_m','p90_m'):
            changes[key][field]=dict(before=a[field],after=b[field],fraction_change=b[field]/a[field]-1)
            checks[key+':'+field]=b[field]<=a[field]*(1+policy['maximum_heldout_median_or_p90_regression_fraction'])
    return dict(previous_solver=solver_status(old_report),solver=new['solver'],changes=changes,
                checks=checks,no_regression_screen_passed=all(checks.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    root=args.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    snapshot=root/'manifest.json'
    if snapshot.exists() and json.loads(snapshot.read_text())!=manifest:
        raise ValueError('Suite manifest changed; use a new output')
    atomic_json(snapshot,manifest)
    repo=Path(__file__).resolve().parents[1]
    results={}
    for site in manifest['sites']:
        name=site['site']
        if not name or Path(name).name!=name or name in ('.','..'):
            raise ValueError('Invalid site label')
        results[name]={}
        for mode in ('image-only','scan-xy'):
            out=root/name/mode;out.mkdir(parents=True,exist_ok=True)
            if os.geteuid()==0 and os.environ.get('SUDO_UID'):
                os.chown(out,int(os.environ['SUDO_UID']),int(os.environ['SUDO_GID']))
            atomic_json(root/'status.json',dict(status='running',site=name,mode=mode))
            cmd=[sys.executable,str(repo/'scripts/run-scan-bundle.py'),'--run',site['run'],'--audit',site['audit'],'--mode',mode,'--output',str(out),'--iterations',str(manifest['iterations'])]
            with (out/'execution.log').open('a') as log:
                try:
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
                except Exception as exc:
                    atomic_json(root/'status.json',dict(status='failed',site=name,mode=mode,error=str(exc)))
                    raise
            previous=Path(site['previous'])/mode
            results[name][mode]=compare(json.loads((previous/'result.json').read_text()),json.loads((out/'result.json').read_text()),(previous/'ceres-report.txt').read_text(),manifest['policy'])
            atomic_json(root/'validation.json',dict(sites=results,complete=False,production_promoted=False))
            print('Completed',name,mode,results[name][mode]['solver'],flush=True)
    passed=all(r['no_regression_screen_passed'] for site in results.values() for r in site.values())
    atomic_json(root/'validation.json',dict(sites=results,complete=True,all_sites_no_regression_screen_passed=passed,production_promoted=False,
        limitation='Development residual checks only; no independent surface/ortho acceptance yet.'))
    atomic_json(root/'status.json',dict(status='complete',no_regression_screen_passed=passed))


if __name__=='__main__':
    main()
