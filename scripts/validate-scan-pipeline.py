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
    if policy.get('engine_equivalence_replay',False):
        if policy.get('allow_camera_change',False):
            raise ValueError('Engine replay must keep calibration fixed')
        identity=identity[:-1]
    if any(old['inputs'][k]!=new['inputs'][k] for k in identity) or old['graph']!=new['graph']:
        raise ValueError('Baseline, controls, engine or frozen graph changed')
    changes={}
    checks={'converged':new['solver']['converged'],
            'baseline_unchanged':new['baseline_unchanged'],
            'camera_unchanged':new['shared_camera_unchanged']}
    if policy.get('allow_camera_change',False):
        del checks['camera_unchanged']
        checks['one_shared_camera']=new['shared_camera_count']==1
        checks['held_parameters_unchanged']=new['held_camera_parameters_unchanged']
        checks['camera_mapping_valid']=new['camera_validation'] is not None
    for field in ('mean_px','p90_px'):
        a,b=old['after_image'][field],new['after_image'][field]
        changes['image_'+field]=dict(before=a,after=b,fraction_change=b/a-1)
        checks['image_'+field]=b<=a*(1+policy['maximum_image_mean_or_p90_regression_fraction'])
    for flight,a in old['after_image'].get('by_flight',{}).items():
        b=new['after_image']['by_flight'][flight]
        for field in ('mean_px','p90_px'):
            checks['image:'+flight+':'+field]=b[field]<=a[field]*(1+policy['maximum_image_mean_or_p90_regression_fraction'])
    strata={'both_holdout':(old['after_scan']['splits']['both_holdout'],new['after_scan']['splits']['both_holdout'])}
    strata.update({f'flight:{flight}':(old['after_scan']['heldout_by_flight'][flight],value)
                   for flight,value in new['after_scan']['heldout_by_flight'].items()})
    for key,(a,b) in strata.items():
        changes[key]={}
        for field in ('median_m','p90_m'):
            changes[key][field]=dict(before=a[field],after=b[field],fraction_change=b[field]/a[field]-1)
            checks[key+':'+field]=b[field]<=a[field]*(1+policy['maximum_heldout_median_or_p90_regression_fraction'])
    result=dict(previous_solver=solver_status(old_report),solver=new['solver'],changes=changes,
                checks=checks,no_regression_screen_passed=all(checks.values()))
    if policy.get('engine_equivalence_replay',False):
        # A capped old control can still establish replay equivalence. It is not
        # thereby eligible for dense continuation or scientific acceptance.
        result['engine_equivalence_passed']=(new['solver']['termination']==solver_status(old_report)['termination']
            and all(value for name,value in checks.items() if name!='converged')
            and all(abs(value['fraction_change'])<=1e-6 for name,value in changes.items() if name.startswith('image_'))
            and all(abs(value['fraction_change'])<=1e-6 for name,fields in changes.items() if not name.startswith('image_') for value in fields.values()))
    return result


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
        for mode in manifest.get('modes',('image-only','scan-xy')):
            out=root/name/mode;out.mkdir(parents=True,exist_ok=True)
            if os.geteuid()==0 and os.environ.get('SUDO_UID'):
                os.chown(out,int(os.environ['SUDO_UID']),int(os.environ['SUDO_GID']))
            atomic_json(root/'status.json',dict(status='running',site=name,mode=mode))
            cmd=[sys.executable,str(repo/'scripts/run-scan-bundle.py'),'--run',site['run'],'--audit',site['audit'],'--mode',mode,'--output',str(out),'--iterations',str(manifest['iterations'])]
            for key in ('native_image','camera_policy'):
                if manifest.get(key):
                    cmd += ['--'+key.replace('_','-'),manifest[key]]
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
