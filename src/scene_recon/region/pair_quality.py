"""Common-observation development comparison for a regional matching trial."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from .scan_bundle import error_stats,freeze_graph,horizontal_seed,scan_errors
from .scan_controls import perpendicular_residual,sha
from .schema import atomic_json


def block_bootstrap(before,after,blocks,replicates=500):
    """Paired block resampling: negative differences favor the candidate."""
    groups=defaultdict(list)
    for i,key in enumerate(blocks):groups[tuple(key)].append(i)
    indices=[np.array(groups[k]) for k in sorted(groups)]
    if len(indices)<2:return dict(blocks=len(indices),interval_available=False)
    rng=np.random.default_rng(20261115);delta=[]
    for _ in range(replicates):
        ids=np.concatenate([indices[i] for i in rng.integers(0,len(indices),len(indices))])
        delta.append(np.percentile(after[ids],90)-np.percentile(before[ids],90))
    return dict(blocks=len(indices),replicates=replicates,interval_available=True,
        p90_difference_m=float(np.percentile(after,90)-np.percentile(before,90)),
        p90_difference_95pct_interval_m=np.percentile(delta,[2.5,97.5]).tolist(),
        interpretation='Development paired cluster bootstrap; no claim of surveyed accuracy.')


def ray_errors(rec,controls,origin):
    centers=np.array([rec.shots[r['shot']].pose.get_origin()+origin for r in controls])
    directions=np.array([rec.shots[r['shot']].pose.get_rotation_matrix().T @
        rec.shots[r['shot']].camera.pixel_bearing(r['refined_normalized_uv']) for r in controls])
    return np.abs(perpendicular_residual(np.array([r['world_xyz'][:2] for r in controls]),centers,directions))


def paired_validity(errors,depths):
    valid={arm:np.isfinite(values)&np.isfinite(depths[arm])&(depths[arm]>0)
           for arm,values in errors.items()}
    return np.logical_and.reduce(list(valid.values())),{arm:int((~mask).sum()) for arm,mask in valid.items()}


def active_graph(rec,data,names,flights):
    tracks=data.load_tracks_manager()
    graph,_,report=freeze_graph(rec,tracks,names,data.config)
    mapping={};owners=defaultdict(set)
    for name,ids,_ in graph:
        obs=tracks.get_shot_observations(name)
        for p in ids:
            mapping[name,int(obs[p].id)]=p
            owners[p].add(flights[name])
    total=Counter();cross=Counter()
    for (name,_),p in mapping.items():
        flight=flights[name];total[flight]+=1
        if len(owners[p])>1:cross[flight]+=1
    report['cross_flight_by_flight']={f:dict(observations=n,cross_flight_observations=cross[f],
        cross_flight_fraction=cross[f]/n) for f,n in total.items()}
    return tracks,mapping,report


def common_image_errors(recs,datas,names,flights):
    tracks,base,base_report=active_graph(recs['control'],datas['control'],names['control'],flights)
    other_tracks=datas['candidate'].load_tracks_manager()
    grouped=defaultdict(list)
    for (name,feature),p in base.items():grouped[name].append((feature,p))
    values={arm:[] for arm in recs};missing=Counter();by_flight={arm:defaultdict(list) for arm in recs}
    invalid={arm:Counter() for arm in recs};joined=0
    for name,features in grouped.items():
        if name not in recs['candidate'].shots:
            missing[flights[name]]+=len(features);continue
        candidate={int(obs.id):p for p,obs in other_tracks.get_shot_observations(name).items()
                   if p in recs['candidate'].points}
        obs=tracks.get_shot_observations(name)
        kept=[(p,candidate[f]) for f,p in features if f in candidate]
        missing[flights[name]]+=len(features)-len(kept)
        if not kept:continue
        joined+=len(kept)
        uv=np.array([obs[p].point for p,_ in kept])
        errors={};depths={}
        for arm,col in (('control',0),('candidate',1)):
            shot=recs[arm].shots[name]
            xyz=np.array([recs[arm].points[p[col]].coordinates for p in kept])
            transformed=shot.pose.transform_many(xyz)
            errors[arm]=np.linalg.norm(shot.camera.project_many(transformed)-uv,axis=1)*max(shot.camera.width,shot.camera.height)
            depths[arm]=transformed[:,2]
        valid,failures=paired_validity(errors,depths)
        for arm in recs:
            invalid[arm][flights[name]]+=failures[arm]
            values[arm].append(errors[arm][valid]);by_flight[arm][flights[name]].append(errors[arm][valid])
    _,_,candidate_report=active_graph(recs['candidate'],datas['candidate'],names['candidate'],flights)
    return dict(population='Control native AUTO multi-view observations, joined by immutable shot/feature index; candidate errors are not prefiltered.',
        original=len(base),joined=joined,common=sum(map(len,values['control'])),missing_by_flight=dict(missing),
        invalid_or_behind_camera_by_arm_and_flight={arm:dict(counts) for arm,counts in invalid.items()},
        numerical_error_scope='Conditional on valid finite front-facing projections in both arms. Missing/invalid observations remain explicit geometry failures and must be assessed alongside residuals.',
        errors={arm:dict(error_stats(np.concatenate(parts)),by_flight={f:error_stats(np.concatenate(v)) for f,v in by_flight[arm].items()}) for arm,parts in values.items()},
        own_active_graphs=dict(control=base_report,candidate=candidate_report))


def run(args):
    from opensfm import dataset,io
    from .scan_controls import main_component
    root=args.output;recs={};datas={};origins={};names={};inputs={}
    for arm in ('control','candidate'):
        run=root/arm;datas[arm]=dataset.DataSet(str(run/'sparse/odm_input/opensfm'))
        path=(root/(arm+'-scan')/'reconstruction.json' if args.geometry_mode=='scan' else run/'sparse/odm_input/opensfm/reconstruction.json')
        recs[arm]=io.reconstructions_from_json(json.loads(path.read_text()))[0]
        inputs[arm]=sha(path)
        origins[arm]=np.array(json.loads((run/'deliverables/transform.json').read_text())['mesh_to_global_utm_translation'])
        names[arm]=main_component(run,set(recs[arm].shots))
        if args.geometry_mode=='native':
            audit=json.loads((root/(arm+'-audit')/'audit.json').read_text())
            q,offset=horizontal_seed(audit,origins[arm])
            for shot in recs[arm].shots.values():
                center=q@shot.pose.get_origin()+offset
                rotation=shot.pose.get_rotation_matrix()@q.T
                shot.pose.set_rotation_matrix(rotation);shot.pose.set_origin(center)
            for point in recs[arm].points.values():point.coordinates=q@point.coordinates+offset
    controls=json.load(gzip.open(root/'control-audit/controls.json.gz','rt'))
    other=json.load(gzip.open(root/'candidate-audit/controls.json.gz','rt'))
    keys=('shot','refined_normalized_uv','world_xyz','split','sigma_xy_m','sigma_z_m')
    if [[r[k] for k in keys] for r in controls]!=[[r[k] for k in keys] for r in other]:
        raise ValueError('SCAN evaluation populations differ')
    flights={r['name']:r['flight'] for r in json.loads((root/'control/rows.json').read_text())}
    image=common_image_errors(recs,datas,names,flights)
    scan={arm:scan_errors(rec,controls,origins[arm]) for arm,rec in recs.items()}
    mask=np.array([r['split']=='both_holdout' for r in controls])
    errors={arm:ray_errors(rec,controls,origins[arm])[mask] for arm,rec in recs.items()}
    heldout=[r for r in controls if r['split']=='both_holdout']
    uncertainty=block_bootstrap(errors['control'],errors['candidate'],[r['geographic_cell'] for r in heldout])
    atomic_json(root/('quality-'+args.geometry_mode+'.json'),dict(inputs=inputs,source_sha256=sha(Path(__file__)),
        geometry_mode=args.geometry_mode,image=image,scan=scan,primary_uncertainty=uncertainty,
        production_promoted=False,limitation='Common development residuals, not full XY/height or native dense orthophoto acceptance.'))
    print(json.dumps(dict(scan=scan,primary_uncertainty=uncertainty)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--geometry-mode',choices=('native','scan'),default='native')
    run(parser.parse_args())


if __name__=='__main__':main()
