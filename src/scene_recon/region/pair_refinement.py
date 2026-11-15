"""Bounded cross-flight pair refinement after an initial regional reconstruction.

Selection proposals are retrieval evidence. Measured point overlap prioritizes
them; native descriptor/epipolar verification, not this score, accepts matches.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .schema import atomic_json
from .scan_controls import sha


def canonical(a,b):
    if a==b:
        raise ValueError('Self pair')
    return tuple(sorted((a,b)))


def select_pairs(candidates,flights,verified,maximum=8,fallback_maximum=2):
    """Weak views first; round robin across partner flights, bounded both ends."""
    degree=Counter();fallback=Counter();existing=Counter();cross=Counter()
    for a,b in verified:
        if flights[a]!=flights[b]:
            existing[a,flights[b]]+=1;existing[b,flights[a]]+=1
            cross[a]+=1;cross[b]+=1
    per_view=defaultdict(lambda:defaultdict(list))
    for pair,info in candidates.items():
        a,b=pair
        if flights[a]==flights[b] or pair in verified:
            continue
        for image,other in ((a,b),(b,a)):
            per_view[image][flights[other]].append((pair,info))
    selected={}
    for image in sorted(per_view,key=lambda n:(cross[n],n)):
        groups=per_view[image]
        order=sorted(groups,key=lambda f:(existing[image,f],f))
        for group in groups.values():
            group.sort(key=lambda item:(-item[1]['score'],item[0]))
        while degree[image]<maximum:
            added=False
            for flight in order:
                while groups[flight]:
                    pair,info=groups[flight].pop(0)
                    if pair in selected or any(degree[n]>=maximum for n in pair):
                        continue
                    if info['support']=='selection_only' and any(fallback[n]>=fallback_maximum for n in pair):
                        continue
                    selected[pair]=info
                    for n in pair:
                        degree[n]+=1
                        if info['support']=='selection_only':fallback[n]+=1
                    added=True
                    break
                if degree[image]>=maximum:break
            if not added:break
    return selected,dict(degree)


def existing_pairs(data,names):
    attempted={};verified=set()
    minimum=int(data.config['robust_matching_min_match'])
    for name in sorted(names):
        for other,matches in data.load_matches(name).items():
            if other not in names:continue
            pair=canonical(name,other)
            attempted[pair]=max(attempted.get(pair,0),len(matches))
            if len(matches)>=minimum:verified.add(pair)
    return attempted,verified


def point_samples(rec,tracks,names):
    samples={}
    for name in sorted(names):
        bins=defaultdict(list)
        for point_id,observation in tracks.get_shot_observations(name).items():
            if point_id not in rec.points:continue
            camera=rec.shots[name].camera;u,v=observation.point
            cell=(int(np.clip((u+.5)*4,0,3)),int(np.clip((v+camera.height/(2*camera.width))*4*camera.width/camera.height,0,3)))
            bins[cell].append((hashlib.sha256(point_id.encode()).digest(),point_id))
        ids=[point_id for cell,items in sorted(bins.items()) for _,point_id in sorted(items)[:2]]
        samples[name]=np.array([rec.points[p].coordinates for p in ids]).reshape(-1,3)
    return samples


def overlap_score(rec,a,b,samples):
    fractions=[];angles=[]
    for source,target in ((a,b),(b,a)):
        xyz=samples[source]
        if not len(xyz):continue
        shot=rec.shots[target];cam_xyz=shot.pose.transform_many(xyz)
        uv=shot.camera.project_many(cam_xyz)
        inside=(cam_xyz[:,2]>0)&np.isfinite(uv).all(axis=1)&(np.abs(uv[:,0])<.6)&(np.abs(uv[:,1])<.6*shot.camera.height/shot.camera.width)
        fractions.append(float(np.mean(inside)))
        if inside.sum():
            points=xyz[inside]
            va=points-rec.shots[source].pose.get_origin();vb=points-shot.pose.get_origin()
            cosine=np.sum(va*vb,axis=1)/(np.linalg.norm(va,axis=1)*np.linalg.norm(vb,axis=1))
            angles.extend(np.degrees(np.arccos(np.clip(cosine,-1,1))).tolist())
    fraction=float(np.mean(fractions)) if fractions else 0.
    angle=float(np.median(angles)) if angles else 0.
    supported=(len(samples[a])>=4 and len(samples[b])>=4 and fraction>=.125 and 2.<=angle<=60.)
    return dict(score=fraction*min(angle/15.,1.) if supported else .001,
                support='measured_overlap' if supported else 'selection_only',
                overlap_sample_fraction=fraction,median_convergence_deg=angle)


def plan(args):
    from opensfm import dataset,io
    started=time.time();root=args.output;root.mkdir(parents=True,exist_ok=True)
    identity=dict(run=str(args.run),geometry_sha256=sha(args.geometry),rows_sha256=sha(args.run/'rows.json'),
                  proposals_sha256=sha(args.run/'pairs.json'),source_sha256=sha(Path(__file__)),
                  maximum_new_neighbors=args.maximum_new_neighbors,fallback_maximum=2)
    path=root/'plan.json'
    if path.exists():
        if json.loads(path.read_text())['identity']!=identity:raise ValueError('Plan inputs changed')
        print('Verified completed plan',path,flush=True);return
    rows=json.loads((args.run/'rows.json').read_text());flights={r['name']:r['flight'] for r in rows}
    data=dataset.DataSet(str(args.run/'sparse/odm_input/opensfm'))
    rec=io.reconstruction_from_json(json.loads(args.geometry.read_text())[0])
    names=set(rec.shots)&set(flights)
    attempted,verified=existing_pairs(data,set(flights))
    proposals={canonical(a,b) for a,b in json.loads((args.run/'pairs.json').read_text())['pairs']}
    cross={pair for pair in proposals if flights[pair[0]]!=flights[pair[1]]}
    missing=sorted(pair for pair in cross if pair not in attempted and set(pair)<=names)
    print('Pair inventory',dict(proposals=len(proposals),cross_proposals=len(cross),missing_cross=len(missing)),flush=True)
    tracks=data.load_tracks_manager();samples=point_samples(rec,tracks,names);del tracks
    candidates={pair:overlap_score(rec,*pair,samples) for pair in missing}
    selected,degrees=select_pairs(candidates,flights,verified,args.maximum_new_neighbors)
    by_flight=Counter()
    for a,b in selected:by_flight[flights[a]]+=1;by_flight[flights[b]]+=1
    result=dict(schema='crossflight-pair-plan-v1',identity=identity,
        counts=dict(selected_images=len(flights),registered_images=len(names),native_attempted=len(attempted),native_verified=len(verified),
                    selection_proposals=len(proposals),selection_cross_proposals=len(cross),
                    already_attempted_cross_proposals=len(cross&attempted.keys()),missing_cross_proposals=len(missing),
                    new_pairs=len(selected),support=dict(Counter(i['support'] for i in selected.values()))),
        new_pairs=[dict(images=list(pair),**info) for pair,info in sorted(selected.items())],
        degrees=degrees,new_endpoints_by_flight=dict(by_flight),elapsed_seconds=time.time()-started,
        policy='Existing pairs never replaced/retried. Maximum8 new neighbors per image by default; at most2 selector-only edges per image. Weak verified-cross-degree first, partner-flight diversity, sampled measured overlap/parallax priority. No SCAN holdout values used for ranking.',
        limitation='Initial reconstructed points are retrieval evidence, not geometric acceptance. Descriptor/epipolar and multi-view track checks still required. Single-flight inputs yield a no-op.')
    atomic_json(path,result);print('Planned',len(selected),'new pairs',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--maximum-new-neighbors',type=int,default=8)
    args=parser.parse_args()
    if not 1<=args.maximum_new_neighbors<=16:parser.error('Neighbor budget must be1–16')
    plan(args)


if __name__=='__main__':main()
