"""Prepare identical established SCAN populations for matching A/B geometries.

Only training controls fit the separate rigid XY seeds. Raw pixel observations,
map coordinates, split assignments and uncertainty are preserved from the audit.
Any missing capture is reported before taking the common population.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from .scan_controls import fit_horizontal, native_geometry, main_component, perpendicular_residual, sha, stats
from .schema import atomic_json


def common_controls(controls, populations):
    names=set.intersection(*map(set,populations.values()))
    kept=[r for r in controls if r['shot'] in names]
    missing={arm:dict(Counter(r['flight'] for r in controls if r['shot'] not in shots))
             for arm,shots in populations.items()}
    return kept,dict(original=len(controls),common=len(kept),
        lost_by_arm_and_flight=missing,
        original_split_counts=dict(Counter(r['split'] for r in controls)),
        common_split_counts=dict(Counter(r['split'] for r in kept)))


def run(args):
    root=args.output
    original=json.loads((args.audit/'audit.json').read_text())
    controls=json.load(gzip.open(args.audit/'controls.json.gz','rt'))
    if sha(args.audit/'controls.json.gz')!=original['controls_sha256']:
        raise ValueError('Original audited controls changed')
    for arm in ('control','candidate'):
        sparse=json.loads((root/('sparse-'+arm+'.json')).read_text())
        for name,digest in sparse['outputs'].items():
            if sha(root/name)!=digest:raise ValueError('Sparse output changed')
    geometries={arm:native_geometry(root/arm) for arm in ('control','candidate')}
    populations={arm:main_component(root/arm,set(rec.shots))
                 for arm,(rec,_,_) in geometries.items()}
    controls,coverage=common_controls(controls,populations)
    identity=dict(source_sha256=sha(Path(__file__)),
        original_controls_sha256=sha(args.audit/'controls.json.gz'),
        original_audit_sha256=sha(args.audit/'audit.json'),
        sparse_receipts={arm:sha(root/('sparse-'+arm+'.json')) for arm in geometries})
    receipt=root/'common-scan-audit.json'
    if receipt.exists():
        prior=json.loads(receipt.read_text())
        if prior['identity']!=identity:raise ValueError('Common audit inputs changed')
        for name,digest in prior['outputs'].items():
            if sha(root/name)!=digest:raise ValueError('Common audit output changed')
        print('Verified common SCAN audit',flush=True);return
    xy=np.array([r['world_xyz'][:2] for r in controls])
    train=np.array([r['split']=='train' for r in controls])
    outputs={}
    for arm,(rec,origin,projection_check) in geometries.items():
        centers=np.array([rec.shots[r['shot']].pose.get_origin()+origin for r in controls])
        directions=np.array([rec.shots[r['shot']].pose.get_rotation_matrix().T @
            rec.shots[r['shot']].camera.pixel_bearing(r['refined_normalized_uv']) for r in controls])
        fit,pivot,c,d=fit_horizontal(xy,centers,directions,train,original['policy'])
        if not fit.success:raise ValueError('Training-only horizontal fit failed: '+arm)
        out=root/(arm+'-audit');out.mkdir(exist_ok=True)
        rows=[dict(r,center_utm=c.tolist(),direction_utm=d.tolist())
              for r,c,d in zip(controls,centers,directions)]
        with (out/'controls.json.gz').open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as zipped:
                zipped.write(json.dumps(rows,sort_keys=True,separators=(',',':')).encode())
        audit=dict(schema='crossflight-common-scan-audit-v1',inputs=identity,
            policy=original['policy'],metric_definition=original['metric_definition'],
            coverage=coverage,native_projection_check=projection_check,
            horizontal_transform=dict(translation_east_m=float(fit.x[0]),
                translation_north_m=float(fit.x[1]),yaw_deg=float(np.degrees(fit.x[2])),
                pivot_utm_xy=pivot.tolist(),scale=1.,geometry_applied=False),
            controls_sha256=sha(out/'controls.json.gz'),
            caution='Reused development controls, not independent final acceptance. Heights remain unconstrained.')
        split=np.array([r['split'] for r in controls])
        residual=perpendicular_residual(xy,c,d)
        audit['seed_scan']=dict(splits={s:stats(residual[split==s]) for s in sorted(set(split))},
            heldout_by_flight={flight:stats(residual[np.array([r['flight']==flight for r in controls]) & ~train])
                              for flight in sorted({r['flight'] for r in controls})})
        atomic_json(out/'audit.json',audit)
        for name in ('audit.json','controls.json.gz'):
            p=out/name;outputs[str(p.relative_to(root))]=sha(p)
    atomic_json(receipt,dict(identity=identity,coverage=coverage,outputs=outputs))
    print(json.dumps(coverage),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())


if __name__=='__main__':main()
