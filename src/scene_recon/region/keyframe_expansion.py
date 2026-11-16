"""Isolated, resumable multi-flight keyframe verification and map expansion.

Existing frames/tracks are immutable inputs. Candidate-to-candidate geometry and
source-time bridges are tested explicitly; metadata coverage is never acceptance.
"""
import argparse
from collections import Counter,defaultdict
import gc,json,math,os,shutil,time
from pathlib import Path
import cv2
import numpy as np
from .schema import atomic_json
from .scan_controls import sha
from .refinement import trajectory_prediction
from .selection import extract_records,frame_name
from .keyframe_probe import camera_matrix,visibility


def load(path):return json.loads(Path(path).read_text())

def receipt(root,stage,value):
    value.update(source_sha256=sha(Path(__file__)),native_image=os.environ.get('SCAN_NATIVE_IMAGE'))
    atomic_json(root/(stage+'.json'),value)

def prepare(spec,root):
    root.mkdir(parents=True,exist_ok=True)
    if (root/'prepare.json').exists():
        if load(root/'prepare.json')['spec_sha256']!=sha(spec):raise ValueError('Changed expansion specification')
        print('Verified prepared expansion',flush=True);return
    cfg=load(spec);catalog=load(cfg['catalog']);selection=load(cfg['selection']);plan=load(cfg['plan']);origin=np.array(plan['origin_utm']);rec=max(load(plan['reconstruction']),key=lambda r:len(r['shots']));old={r['name']:r for r in selection['rows']};registered=defaultdict(list)
    for name,shot in rec['shots'].items():
        rotation=cv2.Rodrigues(np.array(shot['rotation']))[0].T;center=-rotation@np.array(shot['translation'])+origin;row=old[name];registered[row['flight']].append(dict(frame=row['frame'],center_utm=center.tolist(),rotation_cam_to_utm=rotation.tolist()))
    rows=[];alltargets=np.array([t['xyz_utm'] for t in plan['targets']]);K,D=camera_matrix(plan['camera'])
    for info in selection['inventory']:
        raw=np.load(info['index_path']);frames=raw['frame_numbers'];C=raw['values'][:,:3];R=raw['rotations_cam_to_utm'];predicted,rotations,distance=trajectory_prediction(frames,C,R,registered[info['flight']],info['fps'])
        direct={int(m['frame']) for m in catalog['frames'].values() if m['flight']==info['flight']};proposals=set(direct);bridges=set()
        # Bridge intervals to the closest established camera. Native-rate quality
        # chooses one representative around each half-second step, not a blind burst.
        for frame in sorted(direct):
            nearest=min((r['frame'] for r in registered[info['flight']]),key=lambda f:abs(f-frame));gap=abs(frame-nearest)/info['fps']
            if gap<=1:continue
            for value in np.linspace(nearest,frame,max(2,int(np.ceil(gap/.5))+1))[1:-1]:
                eligible=np.flatnonzero((abs(frames-value)<=max(1,round(.05*info['fps'])))&np.isfinite(raw['quality_score']))
                if len(eligible):bridges.add(int(frames[max(eligible,key=lambda i:(raw['quality_score'][i],-abs(frames[i]-value)))]))
        proposals.update(bridges)
        for frame in sorted(proposals):
            name=frame_name(info['flight'],info['stream'],frame)
            if name in old:continue
            i=int(np.searchsorted(frames,frame));vis,_,_=visibility(predicted[i:i+1],rotations[i:i+1],alltargets,K,D,plan['camera']['width'],plan['camera']['height'])
            rows.append(dict(name=name,flight=info['flight'],stream=info['stream'],frame=frame,timestamp=frame/info['fps'],video_path=info['video_path'],camera=info['camera'],center_utm=C[i].tolist(),rotation_prior=cv2.Rodrigues(R[i].T)[0].ravel().tolist(),retrieval_center_utm=predicted[i].tolist(),retrieval_rotation_cam_to_utm=rotations[i].tolist(),nearest_registered_seconds=float(distance[i]),source_video_sha256=info['video_sha256'],quality=dict(score=float(raw['quality_score'][i])),selection_role='direct_refinement' if frame in direct else 'temporal_bridge',target_ids=np.flatnonzero(vis[0]).tolist(),requested_targets=catalog['frames'].get(name,{}).get('targets',{})))
    # Reuse exact frame pixels from prior probes where present; all other images
    # are extracted once, then shared read-only by subsequent native stages.
    images=root/'images';images.mkdir(exist_ok=True)
    for row in rows:
        for directory in cfg.get('image_caches',[]):
            src=Path(directory)/row['name'];dst=images/row['name']
            if src.exists() and not dst.exists():dst.symlink_to(src.resolve());break
    atomic_json(root/'candidate-rows-unextracted.json',rows)
    print('Extracting',len(rows),'candidate and bridge frames',flush=True)
    extract_records(rows,images);atomic_json(root/'candidate-rows.json',rows)
    sfm=root/'probe';sfm.mkdir(exist_ok=True)
    for directory in ('features','exif','matches','reports'):(sfm/directory).mkdir(exist_ok=True)
    baseline=Path(cfg['baseline'])/'sparse/odm_input/opensfm'
    for file in ('config.yaml','reference_lla.json'):
        if (baseline/file).exists():shutil.copy2(baseline/file,sfm/file)
    atomic_json(sfm/'camera_models.json',rec['cameras'])
    atomic_json(sfm/'camera_models_overrides.json',rec['cameras'])
    import yaml
    config=yaml.safe_load((sfm/'config.yaml').read_text());config.update(processes=6,read_processes=2,optimize_camera_parameters=False,bundle_use_gps=False,bundle_use_gcp=False,bundle_use_rotation_prior=False)
    (sfm/'config.yaml').write_text(yaml.safe_dump(config))
    for name in sorted(rec['shots']):
        for directory,suffix in [('features','.features.npz'),('exif','.exif')]:
            src=baseline/directory/(name+suffix);dst=sfm/directory/(name+suffix)
            if not dst.exists():dst.symlink_to(src.resolve())
    import pyproj
    project=pyproj.Transformer.from_crs('EPSG:32636','EPSG:4326',always_xy=True)
    cameraid=next(iter(rec['cameras']));template=load(next((baseline/'exif').glob('*.exif')))
    for row in rows:
        longitude,latitude=project.transform(*row['center_utm'][:2]);exif=dict(template,camera=cameraid,capture_time=row['timestamp']);exif['gps']=dict(latitude=latitude,longitude=longitude,altitude=row['center_utm'][2],dop=.5);atomic_json(sfm/'exif'/(row['name']+'.exif'),exif)
    entries={n:old[n]['image_path'] for n in rec['shots']};entries.update({r['name']:r['image_path'] for r in rows});(sfm/'image_list.txt').write_text(''.join(str(Path(path).resolve())+'\n' for name,path in sorted(entries.items())))
    # Native source matches stay untouched; old-old links are not reselected.
    allnames=sorted(rec['shots']);centers=[];rotations=[]
    for name in allnames:
        shot=rec['shots'][name];rotation=cv2.Rodrigues(np.array(shot['rotation']))[0].T;rotations.append(rotation);centers.append(-rotation@np.array(shot['translation'])+origin)
    oldvis,_,_=visibility(np.array(centers),np.array(rotations),alltargets,K,D,plan['camera']['width'],plan['camera']['height']);oldflights=np.array([old[n]['flight'] for n in allnames]);pairs=set();targetsets={r['name']:set(r['target_ids']) for r in rows};byflight=defaultdict(list)
    for r in rows:byflight[r['flight']].append(r)
    for row in rows:
        name=row['name'];targets=row['target_ids'];overlap=oldvis[:,targets].sum(1) if targets else np.zeros(len(allnames));anchors=[]
        for flight in sorted(set(oldflights)):
            ids=np.flatnonzero((oldflights==flight)&(overlap>0));ids=sorted(ids,key=lambda j:(-int(overlap[j]),np.linalg.norm(np.array(centers[j])-row['retrieval_center_utm']),allnames[j]));anchors.extend(allnames[j] for j in ids[:4])
        temporal=sorted(np.flatnonzero(oldflights==row['flight']),key=lambda j:abs(old[allnames[j]]['frame']-row['frame']))[:4];anchors.extend(allnames[j] for j in temporal)
        for anchor in anchors:pairs.add(tuple(sorted((name,anchor))))
        for flight,candidates in byflight.items():
            if flight==row['flight']:
                candidates=sorted((r for r in candidates if r['name']!=name),key=lambda r:abs(r['frame']-row['frame']))[:8]
            else:
                candidates=sorted((r for r in candidates if targetsets[name]&targetsets[r['name']]),key=lambda r:(-len(targetsets[name]&targetsets[r['name']]),np.linalg.norm(np.array(r['retrieval_center_utm'])-row['retrieval_center_utm']),r['name']))[:4]
            for other in candidates:pairs.add(tuple(sorted((name,other['name']))))
    atomic_json(root/'pairs.json',[list(pair) for pair in sorted(pairs)])
    receipt(root,'prepare',dict(spec_sha256=sha(spec),original_registered=len(rec['shots']),candidate_frames=len(rows),roles=dict(Counter(r['selection_role'] for r in rows)),explicit_pairs=len(pairs),candidate_candidate_pairs=sum(a not in rec['shots'] and b not in rec['shots'] for a,b in pairs),rows_sha256=sha(root/'candidate-rows.json'),pairs_sha256=sha(root/'pairs.json'),camera=rec['cameras'],original_geometry_sha256=sha(Path(plan['reconstruction']))))
    print('Prepared',len(rows),'frames and',len(pairs),'explicit pairs',flush=True)


def match(spec,root):
    from opensfm import dataset,features_processing,matching
    if (root/'matching.json').exists():
        print('Verified completed matching',flush=True);return
    cfg=load(spec);rows=load(root/'candidate-rows.json');data=dataset.DataSet(str(root/'probe'));data.config.update(processes=6,read_processes=2)
    print('Detecting native DSPSIFT/high features for',len(rows),'frames',flush=True)
    features_processing.run_features_processing(data,[r['name'] for r in rows],False)
    pairs=load(root/'pairs.json');chunks=root/'match-chunks';chunks.mkdir(exist_ok=True);minimum=data.config['robust_matching_min_match'];counts=Counter()
    for start in range(0,len(pairs),256):
        path=chunks/f'{start:06d}.npz';batch=pairs[start:start+256]
        if path.exists():
            saved=np.load(path);counts.update(pairs=len(batch),native_verified_pairs=sum(len(saved[str(i)])>=minimum for i in range(len(batch))));continue
        exifs={n:data.load_exif(n) for n in {v for pair in batch for v in pair}};raw=matching.match_images_with_pairs(data,{'processes':6},exifs,[tuple(p) for p in batch]);temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**{str(i):np.asarray(raw[tuple(pair)],int).reshape(-1,2) for i,pair in enumerate(batch)});temp.replace(path);counts.update(pairs=len(batch),native_verified_pairs=sum(len(m)>=minimum for m in raw.values()));matching.clear_cache();gc.collect();print('Matched',start+len(batch),'/',len(pairs),flush=True)
    receipt(root,'matching',dict(**counts,rows_sha256=sha(root/'candidate-rows.json'),pairs_sha256=sha(root/'pairs.json'),minimum_native_robust_matches=int(minimum)))

class AnchoredUnion:
    """Merge new feature tracks without merging distinct established landmarks."""
    def __init__(self):self.parent={};self.owners={};self.anchor={}
    def add(self,node,owners,anchor=None):
        if node not in self.parent:self.parent[node]=node;self.owners[node]=dict(owners);self.anchor[node]=anchor
    def find(self,node):
        root=node
        while self.parent[root]!=root:root=self.parent[root]
        while self.parent[node]!=node:
            parent=self.parent[node];self.parent[node]=root;node=parent
        return root
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return True
        aa,ab=self.anchor[a],self.anchor[b]
        if aa is not None and ab is not None and aa!=ab:return False
        if any(n in self.owners[a] and self.owners[a][n]!=f for n,f in self.owners[b].items()):return False
        if len(self.owners[a])<len(self.owners[b]):a,b=b,a
        self.parent[b]=a;self.owners[a].update(self.owners.pop(b));self.anchor[a]=aa if aa is not None else ab
        return True


def build_tracks(spec,root):
    from opensfm import dataset,pymap
    if (root/'tracks.json').exists():print('Verified augmented tracks',flush=True);return
    cfg=load(spec);data=dataset.DataSet(str(root/'probe'));base=dataset.DataSet(cfg['fitted_dataset']);tracks=base.load_tracks_manager();oldbyshot={name:tracks.get_shot_observations(name) for name in tracks.get_shot_ids()};union=AnchoredUnion();index={};counts=Counter()
    for tid in tracks.get_track_ids():
        obs=tracks.get_track_observations(tid);owners={n:int(o.id) for n,o in obs.items()};node='O:'+tid;union.add(node,owners,tid)
        for n,f in owners.items():index[n,f]=node
    pairs=load(root/'pairs.json');minimum=load(root/'matching.json')['minimum_native_robust_matches']
    def endpoint(name,feature):
        key=(name,int(feature))
        if key not in index:
            node='N:'+name+':'+str(feature);union.add(node,{name:int(feature)});index[key]=node
        return index[key]
    # Strong pair geometries establish associations before weaker ones. Chunk
    # order is stable; no original match arrays or track IDs are overwritten.
    ranked=[]
    for start in range(0,len(pairs),256):
        with np.load(root/'match-chunks'/f'{start:06d}.npz') as raw:
            for j,pair in enumerate(pairs[start:start+256]):
                m=raw[str(j)]
                if len(m)>=minimum:ranked.append((len(m),start,j,pair))
    ranked.sort(key=lambda row:(-row[0],row[3]));chunk=None;raw=None
    for length,start,j,(a,b) in ranked:
        if chunk!=start:
            if raw is not None:raw.close()
            raw=np.load(root/'match-chunks'/f'{start:06d}.npz');chunk=start
        for fa,fb in raw[str(j)]:
            counts['verified_pair_edges']+=1
            if union.union(endpoint(a,int(fa)),endpoint(b,int(fb))):counts['compatible_edges']+=1
            else:counts['old_landmark_or_same_image_conflicts']+=1
    if raw is not None:raw.close()
    managers=pymap.TracksManager();features={};added=0
    def feature(name):
        if name not in features:features[name]=data.load_features(name)
        return features[name]
    import hashlib
    for node,owners in union.owners.items():
        if len(owners)<2:continue
        tid=union.anchor[node]
        if tid is None:tid='EXP_'+hashlib.sha256(repr(sorted(owners.items())).encode()).hexdigest()[:24];counts['new_tracklets']+=1
        for name,fid in owners.items():
            if tid in oldbyshot.get(name,{}):
                original=oldbyshot[name][tid]
                if int(original.id)!=fid:raise ValueError('Existing observation changed')
                managers.add_observation(name,tid,original)
            else:
                f=feature(name);x,y,scale=map(float,f.points[fid,:3]);r,g,b=map(int,f.colors[fid]);observation=pymap.Observation(x,y,scale,r,g,b,fid,pymap.Observation.NO_SEMANTIC_VALUE,pymap.Observation.NO_SEMANTIC_VALUE);managers.add_observation(name,tid,observation);added+=1
    # Verify the complete established observation set, not only global counts.
    for name in tracks.get_shot_ids():
        current=managers.get_shot_observations(name)
        for tid,obs in oldbyshot[name].items():
            if tid not in current or current[tid].id!=obs.id:raise ValueError('Lost an established track observation')
    data.save_tracks_manager(managers);receipt(root,'tracks',dict(**counts,established_tracks=tracks.num_tracks(),augmented_tracks=managers.num_tracks(),added_observations=added,established_observations_preserved=True,tracks_sha256=sha(root/'probe/tracks.csv')));print('Track graph',dict(counts),'added observations',added,flush=True)


def grow(spec,root):
    from opensfm import dataset,io,reconstruction as native,pygeometry
    from .keyframe_probe import holdout_track
    cfg=load(spec);sfm=root/'probe';data=dataset.DataSet(str(sfm));data.config.update(optimize_camera_parameters=False,bundle_use_gps=False,bundle_use_gcp=False,bundle_use_rotation_prior=False,processes=6)
    if (root/'growth.json').exists():print('Verified map expansion',flush=True);return
    tracks=data.load_tracks_manager();rows={r['name']:r for r in load(root/'candidate-rows.json')};origin=np.array(load(cfg['plan'])['origin_utm']);K,D=camera_matrix(next(iter(load(Path(cfg['fitted_dataset'])/'reconstruction.json')[0]['cameras'].values())));cameraid=next(iter(data.load_camera_models()))
    seed=Path(cfg['fitted_dataset'])/'reconstruction.json';checkpoint=sfm/'growth-checkpoint.json'
    rec=io.reconstructions_from_json(load(checkpoint if checkpoint.exists() else seed))[0];oldnames=set(load(seed)[0]['shots']);oldpoints=set(load(seed)[0]['points']);original_camera=load(seed)[0]['cameras'];reports=load(root/'pose-reports.json') if (root/'pose-reports.json').exists() else {};names=set(rows)-set(rec.shots)
    # Reattach map observations after reading JSON, which contains poses and
    # landmarks but not their observation membership.
    for name in list(rec.shots):
        for tid,obs in tracks.get_shot_observations(name).items():
            if tid in rec.points:rec.add_observation(name,tid,obs)
    print('Triangulating new tracklets already seen by established cameras',flush=True)
    native.triangulate_shot_features(tracks,rec,set(rec.shots),data.config)
    width,height=next(iter(original_camera.values()))['width'],next(iter(original_camera.values()))['height'];scale=max(width,height);offset=np.array([(width-1)/2,(height-1)/2]);camera_priors=data.load_camera_models();rig_priors=data.load_rig_cameras();added_total=len(set(rec.shots)-oldnames)
    while names:
        candidates=[]
        available_shots=set(tracks.get_shot_ids())
        for name in names:
            if name not in available_shots:
                reports[name]=dict(accepted=False,reason='no_surviving_verified_tracks');continue
            obs=tracks.get_shot_observations(name);ids=[tid for tid in obs if tid in rec.points]
            if len(ids)>=40:candidates.append((len(ids),name,ids,obs))
        if not candidates:break
        added_round=0
        for _,name,ids,obs in sorted(candidates,key=lambda r:(-r[0],r[1])):
            xyz=np.array([rec.points[tid].coordinates for tid in ids]);uv=np.array([obs[tid].point for tid in ids])*scale+offset;held=np.array([holdout_track(tid) for tid in ids]);train=~held
            result=dict(correspondences=len(ids),accepted=False)
            if train.sum()<30 or held.sum()<10:reports[name]=result;continue
            cv2.setRNGSeed(0);ok,r,t,inliers=cv2.solvePnPRansac(xyz[train],uv[train],K,D,iterationsCount=2000,reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers)<30:reports[name]=result;continue
            trainids=np.flatnonzero(train)[inliers.ravel()];r,t=cv2.solvePnPRefineLM(xyz[trainids],uv[trainids],K,D,r,t);rotation=cv2.Rodrigues(r)[0];error=np.linalg.norm(cv2.projectPoints(xyz,r,t,K,D)[0].reshape(-1,2)-uv,axis=1);front=(xyz@rotation.T+t.ravel())[:,2]>0;good=(error<=8)&front;held_error=error[held];held_fraction=float(np.mean(good[held]));bins={tuple(v) for v in np.floor(uv[good]/[width/4,height/4]).astype(int)};center=-rotation.T@t.ravel();retrieval_distance=float(np.linalg.norm(center+origin-rows[name]['retrieval_center_utm']))
            accepted=bool(np.median(held_error)<=4 and held_fraction>=.6 and len(bins)>=6 and retrieval_distance<=50)
            result.update(accepted=accepted,training_inliers=len(trainids),heldout_median_px=float(np.median(held_error)),heldout_inlier_fraction=held_fraction,heldout_p90_px=float(np.percentile(held_error,90)),occupied_bins=len(bins),retrieval_center_difference_m=retrieval_distance)
            reports[name]=result
            if not accepted:continue
            shot=rec.create_shot(name,cameraid,pygeometry.Pose(rotation,t.ravel()));shot.metadata=native.helpers.get_image_metadata(data,name)
            for j in np.flatnonzero(good):rec.add_observation(name,ids[j],obs[ids[j]])
            native.bundle_shot_poses(rec,{name},camera_priors,rig_priors,data.config)
            native.triangulate_shot_features(tracks,rec,{name},data.config);names.remove(name);added_round+=1;added_total+=1
            if added_total%25==0:
                data.save_reconstruction([rec],'growth-checkpoint.json');atomic_json(root/'pose-reports.json',reports);print('Expanded cameras',added_total,'points',len(rec.points),'remaining',len(names),flush=True)
        data.save_reconstruction([rec],'growth-checkpoint.json');atomic_json(root/'pose-reports.json',reports)
        print('Growth pass added',added_round,'cameras; total',added_total,flush=True)
        if added_round==0:break
    data.save_reconstruction([rec],'grown-reconstruction.json')
    after=io.reconstructions_to_json([rec])[0]
    if after['cameras']!=original_camera:raise ValueError('Shared calibration changed during verification')
    before=load(seed)[0]
    for name in oldnames:
        for key in ('rotation','translation'):
            np.testing.assert_allclose(after['shots'][name][key],before['shots'][name][key],atol=1e-10,rtol=0,err_msg='Established camera moved before joint optimization')
    receipt(root,'growth',dict(original_cameras=len(oldnames),localized_candidates=len(set(rec.shots)-oldnames),unlocalized_candidates=len(names),original_points=len(oldpoints),grown_points=len(rec.points),new_points=len(set(rec.points)-oldpoints),old_poses_preserved=True,shared_camera_preserved=True,geometry_sha256=sha(sfm/'grown-reconstruction.json')))
    print('Map expansion complete',len(set(rec.shots)-oldnames),'new cameras and',len(set(rec.points)-oldpoints),'new points',flush=True)
def select(spec,root):
    """Select verified local contributions, then close their geometric support."""
    from opensfm import dataset,io,pymap
    from scipy.spatial import cKDTree
    from .fitted_export import maximum_ray_angle_deg
    from .odm import prepare as prepare_odm
    cfg=load(spec)
    if (root/'selection.json').exists():print('Verified contribution-based selection',flush=True);return
    data=dataset.DataSet(str(root/'probe'));tracks=data.load_tracks_manager();rec=data.load_reconstruction('grown-reconstruction.json')[0];seed=load(Path(cfg['fitted_dataset'])/'reconstruction.json')[0];oldnames=set(seed['shots']);oldpoints=set(seed['points']);rows={r['name']:r for r in load(root/'candidate-rows.json')};plan=load(cfg['plan']);catalog=load(cfg['catalog']);weak=set(catalog['weak_target_ids']);targets=np.array([t['xyz_utm'] for t in plan['targets']]);origin=np.array(plan['origin_utm']);tree=cKDTree(targets[:,:2]);newnames=sorted(set(rec.shots)-oldnames);xyz={tid:np.array(point.coordinates) for tid,point in rec.points.items()};centers={n:np.array(s.pose.get_origin()) for n,s in rec.shots.items()};pose={n:s.pose.get_rotation_matrix() for n,s in rec.shots.items()};valid=defaultdict(dict);support=defaultdict(set);benefit=defaultdict(dict);trackobs={};oldraycache={};newangle={}
    camera=next(iter(rec.cameras.values()));scale=max(camera.width,camera.height)
    print('Assessing actual fitted observations for',len(newnames),'localized candidates',flush=True)
    for n in rec.shots:
        shot=rec.shots[n]
        for tid,obs in tracks.get_shot_observations(n).items():
            if tid not in xyz:continue
            q=pose[n]@(xyz[tid]-centers[n])
            if q[2]<=5:continue
            error=float(np.linalg.norm(shot.camera.project(q)-obs.point)*scale)
            if error<=4.:
                valid[n][tid]=obs;support[tid].add(n)
    for n in newnames:
        bycell=defaultdict(list);flight=rows[n]['flight']
        for tid in valid[n]:
            world=xyz[tid]+origin;distance,t=tree.query(world[:2]);t=int(t)
            if distance>30 or t not in weak:continue
            ray=centers[n]-xyz[tid];ray/=np.linalg.norm(ray)
            if tid not in oldraycache:oldraycache[tid]=[(name,(centers[name]-xyz[tid])/np.linalg.norm(centers[name]-xyz[tid])) for name in support[tid] if name in oldnames]
            prior=[r for name,r in oldraycache[tid] if name.split('__')[0]==flight]
            novel=not prior or np.max(np.array(prior)@ray)<=np.cos(np.radians(2.))
            if tid not in oldpoints:
                if tid not in newangle:newangle[tid]=maximum_ray_angle_deg(xyz[tid],[centers[name] for name in support[tid]])
                novel=newangle[tid]>=2.
            if novel:bycell[t].append(tid)
        for t,ids in bycell.items():
            # A camera's whole-frame pose was already independently screened.
            # Sparse low-texture cells retain their few verified observations;
            # scores reward distributed support without deleting scarce evidence.
            ray=centers[n]+origin-targets[t];ray/=np.linalg.norm(ray);az=int(np.floor((np.degrees(np.arctan2(ray[1],ray[0]))+180)/5));el=int(np.floor(np.degrees(np.arcsin(ray[2]))/5));family=(flight,az,el)
            benefit[n][t]=dict(family=family,tracks=ids,new_points=sum(tid not in oldpoints for tid in ids),score=float(np.sqrt(len(ids))))
    supplied=defaultdict(set)
    for n,cells in benefit.items():
        for t,value in cells.items():supplied[t].add(value['family'])
    demand={t:min(3,len(families)) for t,families in supplied.items()};chosen=defaultdict(set);selected=set();remaining=set(benefit);reason={}
    while remaining:
        best=None;bestscore=0.
        for n in sorted(remaining):
            gain=sum((1+3/(1+plan['targets'][t]['verified_three_flight_tracks_within_20m']/5))*min(3,v['score'])/(1+len(chosen[t])) for t,v in benefit[n].items() if len(chosen[t])<demand[t] and v['family'] not in chosen[t])
            if gain>bestscore:bestscore=gain;best=n
        if best is None:break
        remaining.remove(best);selected.add(best);reason[best]='verified_local_geometry'
        for t,v in benefit[best].items():
            if len(chosen[t])<demand[t]:chosen[t].add(v['family'])
    # Preserve sufficient observed landmark support after dropping verification
    # candidates; add useful connecting cameras only when the selected subset
    # otherwise loses its measured 3D support.
    kept=oldnames|selected;closure=[]
    while True:
        needed=[]
        for n in sorted(selected):
            stable=sum(len(support[tid]&kept-{n})>=2 for tid in valid[n])
            if stable<30:
                scores=Counter(other for tid in valid[n] for other in support[tid]-kept if other in rows)
                if scores:needed.append(max(scores,key=lambda name:(scores[name],name)))
        extra=set(needed)-kept
        if not extra:break
        for n in extra:selected.add(n);reason[n]='verified_support_closure';closure.append(n)
        kept.update(extra)
    if not selected:raise ValueError('No verified beneficial augmentation; no reconstruction products authorized')
    selected_tracks=pymap.TracksManager();keep_points=set();stored=set()
    for tid,names in support.items():
        names=names&kept
        if len(names)<2:continue
        if tid not in oldpoints and maximum_ray_angle_deg(xyz[tid],[centers[n] for n in names])<2:continue
        keep_points.add(tid)
        for n in names:selected_tracks.add_observation(n,tid,valid[n][tid]);stored.add((n,tid))
    # Keep old observations and points exactly for the first augmented solve.
    # New support has been filtered separately; later fitted export applies its
    # normal forward/ray-angle screen to the resulting optimized dataset.
    original=dataset.DataSet(cfg['fitted_dataset']).load_tracks_manager()
    for tid in oldpoints:
        if tid not in rec.points:continue
        keep_points.add(tid)
        for n,obs in original.get_track_observations(tid).items():
            if n in oldnames and (n,tid) not in stored:selected_tracks.add_observation(n,tid,obs);stored.add((n,tid))
    raw=io.reconstructions_to_json([rec])[0];raw['shots']={n:s for n,s in raw['shots'].items() if n in kept};raw['points']={tid:p for tid,p in raw['points'].items() if tid in keep_points};atomic_json(root/'selected-reconstruction.json',[raw])
    initial=load(cfg['selection']);allrows={r['name']:r for r in initial['rows']};allrows.update(rows);finalrows=[]
    for n in sorted(kept):
        row=dict(allrows[n]);row['refinement_reason']='preserved_registered_frame' if n in oldnames else reason[n];finalrows.append(row)
    selected_run=root/'selected-run';mission=load(Path(cfg['baseline'])/'mission.json')['mission'];mission['execution'].update(threads=8,dense_threads=12,memory_gib=40,min_free_gb=50)
    if not (selected_run/'inputs/manifest.json').exists():prepare_odm(selected_run,finalrows,mission)
    atomic_json(selected_run/'mission.json',dict(mission=mission));atomic_json(selected_run/'rows.json',finalrows);atomic_json(selected_run/'pairs.json',load(root/'pairs.json'));(selected_run/'deliverables').mkdir(exist_ok=True);shutil.copy2(cfg['transform'],selected_run/'deliverables/transform.json')
    sfm=selected_run/'sparse/odm_input/opensfm';sfm.mkdir(exist_ok=True)
    for file in ('config.yaml','reference_lla.json','camera_models.json','camera_models_overrides.json'):shutil.copy2(root/'probe'/file,sfm/file)
    atomic_json(sfm/'reconstruction.json',[raw]);(sfm/'image_list.txt').write_text(''.join(str(selected_run/'sparse/odm_input/images'/r['name'])+'\n' for r in finalrows));selected_tracks.write_to_file(str(sfm/'tracks.csv'))
    for directory in ('features','exif'):
        if not (sfm/directory).exists():(sfm/directory).symlink_to(root/'probe'/directory,target_is_directory=True)
    (sfm/'matches').mkdir(exist_ok=True);baseline=Path(cfg['baseline'])/'sparse/odm_input/opensfm';outdata=dataset.DataSet(str(sfm));olddata=dataset.DataSet(str(baseline));matches_by_image=defaultdict(dict)
    pairs=load(root/'pairs.json')
    for start in range(0,len(pairs),256):
        with np.load(root/'match-chunks'/f'{start:06d}.npz') as arrays:
            for j,(a,b) in enumerate(pairs[start:start+256]):
                if a not in kept or b not in kept:continue
                m=arrays[str(j)]
                if len(m)>=data.config['robust_matching_min_match']:matches_by_image[a][b]=m;matches_by_image[b][a]=m[:,::-1]
    for n in sorted(kept):
        try:oldmatches=olddata.load_matches(n) if n in oldnames else {}
        except IOError:oldmatches={}
        oldmatches.update(matches_by_image[n]);outdata.save_matches(n,oldmatches)
    original_report=load(baseline/'reports/reconstruction.json');largest=max(original_report['reconstructions'],key=lambda r:len(r.get('grow',{}).get('steps',[])));report=json.loads(json.dumps(largest));report['grow']['steps'].extend(dict(images=[n],method='heldout-landmark-pnp-and-native-triangulation') for n in sorted(selected));(sfm/'reports').mkdir(exist_ok=True);atomic_json(sfm/'reports/reconstruction.json',dict(reconstructions=[report],method='preserved-native-component-plus-verified-keyframe-expansion'))
    windows=load(cfg['windows'])['windows'][:6];wreport=[]
    for w in windows:
        a,b,c,d=w['bounds_utm'];ids={i for i,t in enumerate(targets) if a<=t[0]<=c and b<=t[1]<=d};observed={tid for n in selected for t,v in benefit.get(n,{}).items() if t in ids for tid in v['tracks']};wreport.append(dict(name=w['name'],selected_frames=sum(any(t in ids for t in benefit.get(n,{})) for n in selected),distinct_beneficial_tracks=len(observed),new_points=sum(tid not in oldpoints for tid in observed)))
    receipt(root,'selection',dict(old_frames=len(oldnames),localized_candidates=len(newnames),added_frames=len(selected),total_frames=len(kept),by_flight=dict(Counter(rows[n]['flight'] for n in selected)),roles=dict(Counter(reason.values())),added_names=sorted(selected),support_closure_names=closure,weak_cells_with_verified_supply=len(supplied),weak_cells_receiving_new_views=len(chosen),new_points=len(keep_points-oldpoints),windows=wreport,selected_run=str(selected_run),geometry_sha256=sha(sfm/'reconstruction.json'),reasons=reason))
    print('Selected',len(selected),'new frames;',len(keep_points-oldpoints),'new landmarks',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','match','build_tracks','grow','select']);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();globals()[args.stage](args.spec,args.output)
if __name__=='__main__':main()
