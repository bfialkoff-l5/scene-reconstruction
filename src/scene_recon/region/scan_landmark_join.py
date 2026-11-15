"""Verify training-only SCAN/native landmark joins by independent image support.

No local terrain interpolation or Z truth. Pixel proximity alone is insufficient:
require >=2 SCAN images, matching map XY within 2m, camera baseline >=5m and
>=2 degree native landmark convergence. All thresholds are explicit pilot policy.
"""
import argparse
from collections import Counter,defaultdict
import csv,gzip,json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .scan_bundle import freeze_graph
from .scan_controls import main_component,partition,sha
from .schema import atomic_json


def verified_group(group,rec):
    by_shot={}
    for r in sorted(group,key=lambda r:(r['distance_raw_px'],r['source'],r['match_id'])):
        by_shot.setdefault(r['shot'],r)
    group=list(by_shot.values())
    if len(group)<2: return None,'single_scan_image'
    xy=np.array([r['xy'] for r in group])
    if np.max(np.linalg.norm(xy[:,None]-xy[None,:],axis=2))>2:
        return None,'independent_scan_xy_disagreement'
    point=rec.points[group[0]['point_id']].coordinates
    centers=np.array([rec.shots[r['shot']].pose.get_origin() for r in group])
    directions=point-centers;directions/=np.linalg.norm(directions,axis=1)[:,None]
    angles=np.degrees(np.arccos(np.clip(directions@directions.T,-1,1)))
    baselines=np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    if not np.any((angles>=2)&(baselines>=5)):
        return None,'insufficient_independent_baseline'
    return group,None


def build(args):
    from opensfm import dataset,features
    data=dataset.DataSet(str(args.run/'sparse/odm_input/opensfm'))
    rec=data.load_reconstruction()[0];tracks=data.load_tracks_manager()
    graph,ids,report=freeze_graph(rec,tracks,main_component(args.run,set(rec.shots)),data.config)
    active={n:(list(ps),uv) for n,ps,uv in graph}
    support=Counter(p for _,ps,_ in graph for p in ps)
    rows={r['name']:r for r in json.loads((args.run/'rows.json').read_text())}
    controls=json.load(gzip.open(args.audit/'controls.json.gz','rt'))
    policy=json.loads(args.policy.read_text())
    sources=defaultdict(dict);old_indices={}
    for i,r in enumerate(controls):
        old_indices[(r['source'],r['source_frame_index'],r['match_id'])]=i
        if r['split']=='train': sources[r['source']][r['source_frame_index']]=r
    manifest={str(args.corpus/r['path']):r for r in json.loads((args.corpus/'manifest.json').read_text())}
    grouped=defaultdict(list);counts=Counter();hashes={}
    for file_index,(source,frames) in enumerate(sorted(sources.items())):
        expected=manifest[source];digest=sha(source)
        if digest!=expected['sha256'] or Path(source).stat().st_size!=expected['bytes']:
            raise ValueError('Raw SCAN corpus changed')
        hashes[source]=digest;pool=defaultdict(list)
        with gzip.open(source,'rt') as f:
            for m in csv.DictReader(f):
                index=int(m['sourceFrameIndex'])
                if index not in frames or m['lifted_ok']!='true' or m['final_inlier']!='true':continue
                v=np.array([float(m[k]) for k in ('actual_u','actual_v','world_x','world_y')])
                if not np.isfinite(v).all():continue
                u,w,x,y=v
                if not(0<=u<960 and 0<=w<540):continue
                r=frames[index]
                split,cell=partition(policy,args.site,r['flight'],r['stream'],r['frame'],[x,y])
                if split!='train':counts['heldout_source_matches_excluded']+=1;continue
                if min(x%100,100-x%100,y%100,100-y%100)<10:continue
                pool[index].append((m,v))
        for index,matches in pool.items():
            r=frames[index];name=r['shot'];ps,uv=active[name]
            if len(ps)<2:continue
            camera=rec.shots[name].camera;size=max(camera.width,camera.height)
            tree=cKDTree(np.asarray(uv)*size)
            k=np.array(rows[name]['camera']['K']);d=np.array(rows[name]['camera']['D'])
            a=np.array([v[:2] for m,v in matches])*2
            rays=np.c_[(a[:,0]-k[0,2])/k[0,0],(a[:,1]-k[1,2])/k[1,1],np.ones(len(a))]
            raw=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
            normalized=features.normalized_image_coordinates(raw,camera.width,camera.height)
            distances,indices=tree.query(normalized*size,k=2)
            for j,(m,v) in enumerate(matches):
                dd=distances[j]
                if dd[0]>2 or dd[1]<=2*dd[0]+.5:continue
                p=str(ps[indices[j,0]])
                if support[p]<3:counts['fewer_than_three_native_views']+=1;continue
                grouped[p].append(dict(point_id=p,shot=name,flight=r['flight'],xy=v[2:].tolist(),
                    feature_normalized_uv=np.asarray(uv[indices[j,0]]).tolist(),
                    distance_raw_px=float(dd[0]),source=source,source_frame_index=index,
                    match_id=m['match_id'],control_index=old_indices.get((source,index,m['match_id']))))
        if file_index%20==0: print('SCAN files verified',file_index+1,'of',len(sources),'candidate landmarks',len(grouped),flush=True)
    anchors=[]
    for point,measurements in sorted(grouped.items()):
        group,reason=verified_group(measurements,rec)
        if reason:counts[reason]+=1;continue
        # One isotropic prior per landmark, regardless of number of SCAN images.
        reference=min(group,key=lambda r:(r['distance_raw_px'],r['shot']))
        anchors.append(dict(point_id=point,xy=np.median([r['xy'] for r in group],axis=0).tolist(),
            sigma_xy_m=1.,reference_shot=reference['shot'],feature_normalized_uv=reference['feature_normalized_uv'],
            replaced_control_indices=sorted({r['control_index'] for r in group if r['control_index'] is not None}),
            measurements=group,native_observations=support[point]))
    payload=dict(schema='scan-multiview-landmark-join-v1',anchors=anchors,inputs=dict(
        geometry_sha256=sha(args.run/'sparse/odm_input/opensfm/reconstruction.json'),
        controls_sha256=sha(args.audit/'controls.json.gz'),policy_sha256=sha(args.policy),
        source_sha256=sha(Path(__file__)),raw_scan_source_sha256=hashes),graph=report,counts=dict(counts),
        summary=dict(anchors=len(anchors),independent_scan_observations=sum(len(a['measurements']) for a in anchors),
            replaced_controls=sum(len(a['replaced_control_indices']) for a in anchors),
            by_flight=dict(Counter(m['flight'] for a in anchors for m in a['measurements']))),
        policy=dict(maximum_pixel_distance_raw=2.,minimum_scan_images=2,minimum_native_images=3,
            maximum_pairwise_scan_xy_distance_m=2.,minimum_baseline_m=5.,minimum_convergence_deg=2.,
            sigma_xy_m=1.,z_prior=False,semantic_selection=False,score_weighting=False),
        limitation='Geometric corroboration from multiple SCAN images, not independent survey truth. Native feature and SCAN keypoint differ by <=2 raw pixels. All SCAN data are training-only; development holdouts remain untouched.')
    atomic_json(args.output,payload);print(json.dumps(payload['summary']),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','audit','policy','corpus','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--site',required=True);build(p.parse_args())

if __name__=='__main__':main()
