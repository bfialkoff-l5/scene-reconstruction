"""Trace added feature bridges through triangulation and native-style screening."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from .scan_bundle import freeze_graph
from .scan_controls import main_component,sha
from .schema import atomic_json


def run(args):
    from opensfm import dataset,io
    root=args.output
    data=dataset.DataSet(str(root/'candidate/sparse/odm_input/opensfm'))
    tracks=data.load_tracks_manager()
    feature_ids={}
    plan=json.loads((root/'plan.json').read_text())
    for name in sorted({n for p in plan['new_pairs'] for n in p['images']}):
        feature_ids[name]={int(o.id):p for p,o in tracks.get_shot_observations(name).items()}
    pairs=[];cached_name=None;matches=None
    for proposal in sorted(plan['new_pairs'],key=lambda p:p['images']):
        a,b=proposal['images']
        if a!=cached_name:matches=data.load_matches(a);cached_name=a
        rows=matches.get(b,[])
        if len(rows):pairs.append((a,b,np.asarray(rows)))
    report=dict(retained_pairs=len(pairs),retained_correspondences=sum(len(v) for _,_,v in pairs),stages={})
    control=dataset.DataSet(str(root/'control/sparse/odm_input/opensfm'))
    control_rec=control.load_reconstruction()[0];control_tracks=control.load_tracks_manager()
    cgraph,_,_=freeze_graph(control_rec,control_tracks,main_component(root/'control',set(control_rec.shots)),control.config)
    cactive={name:set(ids) for name,ids,_ in cgraph};agreement=[];unique={}
    for a,b,rows in pairs:
        oa,ob=control_tracks.get_shot_observations(a),control_tracks.get_shot_observations(b)
        fa={int(o.id):p for p,o in oa.items()};fb={int(o.id):p for p,o in ob.items()}
        for ia,ib in rows:
            pa,pb=fa[int(ia)],fb[int(ib)]
            if pa not in cactive.get(a,set()) or pb not in cactive.get(b,set()):continue
            xa=np.array(control_rec.points[pa].coordinates);xb=np.array(control_rec.points[pb].coordinates)
            ea=np.linalg.norm(control_rec.shots[a].project(xb)-oa[pa].point)*1920
            eb=np.linalg.norm(control_rec.shots[b].project(xa)-ob[pb].point)*1920
            row=dict(distance_xyz_m=float(np.linalg.norm(xa-xb)),distance_xy_m=float(np.linalg.norm(xa[:2]-xb[:2])),
                     symmetric_cross_projection_px=float(max(ea,eb)))
            agreement.append(row);unique[tuple(sorted((pa,pb)))]=row
    def summarize(rows):
        return dict(n=len(rows),metrics={key:dict(median=float(np.median([r[key] for r in rows])),
            p90=float(np.percentile([r[key] for r in rows],90))) for key in rows[0]} if rows else {},
            fraction_cross_projection_over_10px=float(np.mean([r['symmetric_cross_projection_px']>10 for r in rows])) if rows else None)
    report['premerge_geometry_agreement']=dict(per_correspondence=summarize(agreement),
        unique_control_landmark_pairs=summarize(list(unique.values())),
        population='Both original endpoints pass the control native-style AUTO screen. Cross-projection is a diagnostic of existing-geometry disagreement, not an automatic rejection rule: real corrections can also disagree with a warped baseline.')
    for stage,path in [('native',root/'candidate/sparse/odm_input/opensfm/reconstruction.json'),
                       ('scan',root/'candidate-scan/reconstruction.json')]:
        rec=io.reconstructions_from_json(json.loads(path.read_text()))[0]
        names=main_component(root/'candidate',set(rec.shots))
        graph,_,graph_report=freeze_graph(rec,tracks,names,data.config)
        active={name:set(ids) for name,ids,_ in graph}
        counts=Counter();by_flight_pair=defaultdict(Counter);locations={};angles=[]
        for a,b,rows in pairs:
            flight_pair=' + '.join(sorted((a.split('__')[0],b.split('__')[0])))
            for fa,fb in rows:
                pa=feature_ids[a][int(fa)];pb=feature_ids[b][int(fb)]
                if pa!=pb:raise ValueError('A retained bridge was split in the native track graph')
                status=('not_triangulated' if pa not in rec.points else
                        'both_endpoints_pass_screen' if pa in active.get(a,set()) and pa in active.get(b,set()) else
                        'one_endpoint_passes_screen' if pa in active.get(a,set()) or pa in active.get(b,set()) else
                        'neither_endpoint_passes_screen')
                counts[status]+=1;by_flight_pair[flight_pair][status]+=1
                if status=='both_endpoints_pass_screen':
                    xyz=np.array(rec.points[pa].coordinates)
                    u=xyz-rec.shots[a].pose.get_origin();v=xyz-rec.shots[b].pose.get_origin()
                    angle=float(np.degrees(np.arccos(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1))))
                    angles.append(angle);locations[pa]=xyz.tolist()
        report['stages'][stage]=dict(geometry_sha256=sha(path),counts=dict(counts),
            by_flight_pair={k:dict(v) for k,v in by_flight_pair.items()},
            unique_landmarks_with_both_screened_endpoints=len(locations),
            convergence_angle_deg=dict(median=float(np.median(angles)),p10=float(np.percentile(angles,10)),
                                       fraction_below_2deg=float(np.mean(np.array(angles)<2))) if angles else None,
            graph=graph_report,screened_bridge_landmarks_local_utm=locations)
    report['limitation']='Native AUTO formula reapplied to exported geometry. Original per-observation solver membership was not serialized. These are diagnostic screening counts, not an exact replay of native inliers or proof of surface accuracy.'
    report['inputs']=dict(source_sha256=sha(Path(__file__)),matching_sha256=sha(root/'matching.json'))
    atomic_json(root/'bridge-trace.json',report)
    print(json.dumps({k:{n:v for n,v in s.items() if n in ('counts','unique_landmarks_with_both_screened_endpoints','convergence_angle_deg')} for k,s in report['stages'].items()}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())


if __name__=='__main__':main()
