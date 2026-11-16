"""Optional reconstruction-guided raw-frame retrieval and frozen-map localization.

This diagnostic never changes the accepted reconstruction or treats projected
coverage as verified geometry. Camera calibration remains shared and frozen.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .refinement import project_pixels, trajectory_prediction
from .selection import extract_records, frame_name
from .schema import atomic_json
from .scan_controls import sha

PARAMETERS=dict(cell_m=40.,margin_fraction=.06,min_elevation_cosine=.25,
    novel_angle_deg=2.,batch_size=24,spacing_seconds=2.,spacing_m=5.,
    anchor_limit=12,minimum_pnp_inliers=30,holdout_median_px=4.,holdout_p90_px=8.)

def camera_matrix(camera):
    scale=max(camera['width'],camera['height'])
    return np.array([[camera['focal_x']*scale,0,(camera['width']-1)/2+camera.get('c_x',0)*scale],
        [0,camera['focal_y']*scale,(camera['height']-1)/2+camera.get('c_y',0)*scale],[0,0,1.]]),np.array([camera.get(k,0) for k in ('k1','k2','p1','p2','k3')])

def visibility(centers,rotations,targets,K,D,width,height):
    delta=targets[None]-centers[:,None]
    q=np.einsum('nki,ntk->nti',rotations,delta)
    uv=project_pixels(q,K,D)
    border=np.minimum.reduce([uv[:,:,0],uv[:,:,1],width-1-uv[:,:,0],height-1-uv[:,:,1]])
    distance=np.linalg.norm(delta,axis=2)
    rays=-delta/np.maximum(distance[:,:,None],1e-9)
    ok=(q[:,:,2]>5)&(border>=max(width,height)*PARAMETERS['margin_fraction'])&(rays[:,:,2]>=PARAMETERS['min_elevation_cosine'])
    return ok,rays,distance

def novel_gain(angle,missing):
    # One degree of interpolation between existing rays is not a new view.
    return np.where(missing,2.,np.clip((angle-PARAMETERS['novel_angle_deg'])/8.,0.,1.))

def holdout_track(track):
    return int(hashlib.sha256(str(track).encode()).hexdigest()[:8],16)%3==0

def plan(args):
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    paths=[args.run/'selection.json',args.reconstruction,args.transform,Path(__file__)]
    if args.mesh:paths.append(args.mesh)
    selection=json.loads(paths[0].read_text())
    paths += [Path(row['index_path']) for row in selection['inventory']]
    identity={str(p):sha(p) for p in paths}
    if (output/'plan.json').exists():
        old=json.loads((output/'plan.json').read_text())
        if old['identity']!=identity or old['parameters']!=PARAMETERS:raise ValueError('Frozen plan identity changed')
        print('Verified frozen plan',flush=True);return old
    rec=max(json.loads(args.reconstruction.read_text()),key=lambda r:len(r['shots']))
    origin=np.array(json.loads(args.transform.read_text())['mesh_to_global_utm_translation'])
    camera=next(iter(rec['cameras'].values()));K,D=camera_matrix(camera)
    rows={r['name']:r for r in selection['rows']};names=sorted(rec['shots'])
    centers=[];rotations=[];registered=defaultdict(list)
    for name in names:
        shot=rec['shots'][name];rotation=cv2.Rodrigues(np.array(shot['rotation']))[0].T
        center=-rotation@np.array(shot['translation'])+origin
        centers.append(center);rotations.append(rotation)
        row=rows[name];registered[row['flight']].append(dict(frame=row['frame'],center_utm=center.tolist(),rotation_cam_to_utm=rotation.tolist()))
    centers=np.array(centers);rotations=np.array(rotations)
    xyz=np.array([p['coordinates'] for p in rec['points'].values()])+origin
    # Fixed AOI, sampled uniformly; no manual windows or reference-image regions.
    grid=np.load(args.run/'selection/aoi-grid.npz');iy,ix=np.nonzero(grid['mask'])
    xy=np.column_stack([grid['origin_utm'][0]+(ix+.5)*float(grid['grid_m']),grid['origin_utm'][1]+(iy+.5)*float(grid['grid_m'])])
    cells={}
    for point in xy:cells.setdefault(tuple(np.floor(point/PARAMETERS['cell_m']).astype(int)),point)
    surface_heights={}
    if args.mesh:
        from .surface_check import Surface,load_triangles
        print('Indexing current surface footprint',flush=True)
        surface=Surface(load_triangles(args.mesh));lo,hi=surface.nodes[0][:2];step=PARAMETERS['cell_m']
        for x in range(int(np.floor((lo[0]+origin[0])/step)),int(np.ceil((hi[0]+origin[0])/step))):
            for y in range(int(np.floor((lo[1]+origin[1])/step)),int(np.ceil((hi[1]+origin[1])/step))):
                xy_global=(np.array([x,y])+.5)*step
                hit=surface.intersect(np.r_[xy_global-origin[:2],hi[2]+100],[0,0,-1])
                if hit is not None:
                    cells[x,y]=xy_global;surface_heights[x,y]=float(hit[2]+origin[2])
        del surface
    keys=sorted(cells)
    xy=np.array([cells[key] for key in keys])
    tree=cKDTree(xyz[:,:2]);distance,near=tree.query(xy,k=5)
    height=np.median(xyz[near,2],axis=1)
    for i,key in enumerate(keys):
        if key in surface_heights:height[i]=surface_heights[key]
    targets=np.column_stack([xy,height])
    oldvis,oldrays,_=visibility(centers,rotations,targets,K,D,camera['width'],camera['height'])
    flights=np.array([rows[n]['flight'] for n in names])
    # Verified sparse tracks, not potential image footprints, define weak cells.
    from opensfm import dataset
    tracks=dataset.DataSet(str(args.baseline/'sparse/odm_input/opensfm')).load_tracks_manager()
    cross=[]
    for tid in tracks.get_track_ids():
        if tid not in rec['points']:continue
        if len({n.split('__')[0] for n in tracks.get_track_observations(tid) if n in rec['shots']})>=3:
            cross.append(np.array(rec['points'][tid]['coordinates'])[:2]+origin[:2])
    support=np.array(cKDTree(cross).query_ball_point(xy,20.,return_length=True)) if cross else np.zeros(len(xy))
    weights=1+3/(1+support/5.)
    catalogs=[];pool=[];inventory=[]
    for info in selection['inventory']:
        raw=np.load(info['index_path']);frames=raw['frame_numbers'];C=raw['values'][:,:3];R=raw['rotations_cam_to_utm']
        predicted,rotation,nearest=trajectory_prediction(frames,C,R,registered[info['flight']],info['fps'])
        eligible=raw['scope']&raw['ground_eligible']&np.isfinite(raw['quality_score'])
        ids=np.flatnonzero(eligible)
        sameflight=flights==info['flight'];raytrees=[];missing=[]
        for t in range(len(targets)):
            old=oldrays[sameflight&oldvis[:,t],t]
            raytrees.append(cKDTree(old) if len(old) else None);missing.append(not len(old))
        missing=np.array(missing);best=[];visible_any=np.zeros(len(targets),int);novel_any=np.zeros(len(targets),int)
        for start in range(0,len(ids),128):
            idslice=ids[start:start+128]
            visible,rays,_=visibility(predicted[idslice],rotation[idslice],targets,K,D,camera['width'],camera['height'])
            angle=np.zeros(visible.shape)
            for t,rt in enumerate(raytrees):
                v=np.flatnonzero(visible[:,t])
                if len(v):angle[v,t]=180 if rt is None else np.degrees(2*np.arcsin(np.clip(rt.query(rays[v,t])[0]/2,0,1)))
            gain=novel_gain(angle,missing[None])*visible
            visible_any+=visible.sum(0);novel_any+=(gain>0).sum(0)
            quality=np.clip(raw['quality_score'][idslice],0,1)
            score=(gain*weights).sum(1)*quality
            for j,i in enumerate(idslice):
                name=frame_name(info['flight'],info['stream'],int(frames[i]))
                if name in rows or score[j]<=0:continue
                best.append(dict(name=name,index=int(i),score=float(score[j]),gain=gain[j].astype(float),angle=angle[j],visible=visible[j],flight=info['flight'],catalog=len(catalogs)))
        best.sort(key=lambda r:(-r['score'],r['name']));pool.extend(best[:200])
        catalogs.append(dict(info=info,raw=raw,C=predicted,R=rotation,nearest=nearest))
        inventory.append(dict(flight=info['flight'],raw_frames=len(frames),eligible_frames=len(ids),ranked_novel_frames=len(best),potential_visible_cells=visible_any.tolist(),potential_novel_cells=novel_any.tolist()))
        print('Searched',info['flight'],len(frames),'frames;',len(best),'novel candidates',flush=True)
    chosen=[];covered=np.zeros(len(targets))
    while pool and len(chosen)<PARAMETERS['batch_size']:
        for c in pool:
            quality=float(catalogs[c['catalog']]['raw']['quality_score'][c['index']])
            c['marginal']=float((np.maximum(0,c['gain']-covered)*weights).sum()*quality)
        c=max(pool,key=lambda r:(r['marginal'],r['name']));pool.remove(c)
        if c['marginal']<=0:break
        cat=catalogs[c['catalog']];info=cat['info'];i=c['index'];frame=int(cat['raw']['frame_numbers'][i])
        if any(p['flight']==c['flight'] and (abs(p['frame']-frame)/info['fps']<PARAMETERS['spacing_seconds'] or np.linalg.norm(np.array(p['retrieval_center_utm'])-cat['C'][i])<PARAMETERS['spacing_m']) for p in chosen):continue
        # Diverse anchors: best overlap within each flight, plus temporal neighbor.
        relevant=np.flatnonzero(c['gain']>0)
        overlap=(oldvis[:,relevant]).sum(1)
        anchors=[]
        for f in sorted(set(flights)):
            possible=np.flatnonzero((flights==f)&(overlap>0))
            ordered=sorted(possible,key=lambda j:(-int(overlap[j]),float(np.linalg.norm(centers[j]-cat['C'][i])),names[j]))
            anchors.extend(names[j] for j in ordered[:2])
        neighbors=sorted(np.flatnonzero(flights==info['flight']),key=lambda j:abs(rows[names[j]]['frame']-frame))
        anchors=list(dict.fromkeys([names[j] for j in neighbors[:2]]+anchors))[:PARAMETERS['anchor_limit']]
        row=dict(name=c['name'],flight=info['flight'],stream=info['stream'],frame=frame,video_path=info['video_path'],camera=info['camera'],timestamp=frame/info['fps'],center_utm=cat['raw']['values'][i,:3].tolist(),rotation_prior=cv2.Rodrigues(cat['raw']['rotations_cam_to_utm'][i].T)[0].ravel().tolist(),image_path=str(output/'images'/c['name']),source_video_sha256=info['video_sha256'],quality=dict(score=float(cat['raw']['quality_score'][i])),selection_role='reconstruction_guided_probe',retrieval_center_utm=cat['C'][i].tolist(),retrieval_rotation_cam_to_utm=cat['R'][i].tolist(),nearest_registered_seconds=float(cat['nearest'][i]),target_ids=relevant.tolist(),novel_angles_deg=c['angle'][relevant].tolist(),marginal_gain=c['marginal'],anchors=anchors)
        chosen.append(row);covered=np.maximum(covered,c['gain'])
    targetrows=[dict(id=i,xyz_utm=t.tolist(),verified_three_flight_tracks_within_20m=int(support[i]),priority=float(weights[i]),existing_potential_flights=sorted(set(flights[oldvis[:,i]]))) for i,t in enumerate(targets)]
    result=dict(schema='keyframe-probe-v1',identity=identity,parameters=PARAMETERS,run=str(args.run),baseline=str(args.baseline),reconstruction=str(args.reconstruction),origin_utm=origin.tolist(),camera=camera,targets=targetrows,inventory=inventory,rows=chosen,registered_images=len(names),selected_images=len(rows),limitations=['Potential coverage uses corrected telemetry, Brown projection and nearest sparse terrain height; visibility is not occlusion-tested.','Same-flight viewing-ray novelty is distinct from total image count.','No accepted reconstruction is modified.'])
    atomic_json(output/'plan.json',result)
    return result

def verify(args):
    from opensfm import dataset,features_processing,matching
    started=time.time();root=args.output;plan=json.loads((root/'plan.json').read_text())
    identity=dict(plan=sha(root/'plan.json'),source=sha(Path(__file__)))
    if (root/'verification.json').exists():
        old=json.loads((root/'verification.json').read_text())
        if old['identity']!=identity:raise ValueError('Verification identity changed')
        print('Verified completed localization',flush=True);return
    rows=plan['rows'];extract_records(rows,root/'images');atomic_json(root/'extracted-rows.json',rows)
    source=Path(plan['baseline'])/'sparse/odm_input/opensfm';sfm=root/'opensfm';sfm.mkdir(exist_ok=True)
    for directory in ('features','exif','reports'):(sfm/directory).mkdir(exist_ok=True)
    names=sorted({n for row in rows for n in row['anchors']})
    for name in names:
        for directory,suffix in [('features','.features.npz'),('exif','.exif')]:
            src=source/directory/(name+suffix);dst=sfm/directory/(name+suffix)
            if not src.exists():raise ValueError('Missing native anchor input '+str(src))
            if not dst.exists():dst.symlink_to(src)
    shutil.copy2(source/'config.yaml',sfm/'config.yaml')
    (sfm/'images').mkdir(exist_ok=True)
    reconstruction=max(json.loads(Path(plan['reconstruction']).read_text()),key=lambda r:len(r['shots']))
    cameraid=next(iter(reconstruction['cameras']))
    for row in rows:
        image=sfm/'images'/row['name']
        if not image.exists():image.symlink_to(root/'images'/row['name'])
        # Copy only format metadata; GPS is not used for explicit pair selection.
        exif=json.loads((source/'exif'/(row['anchors'][0]+'.exif')).read_text());exif['camera']=cameraid
        atomic_json(sfm/'exif'/(row['name']+'.exif'),exif)
    atomic_json(sfm/'camera_models.json',{cameraid:plan['camera']})
    (sfm/'image_list.txt').write_text(''.join(str(sfm/'images'/r['name'])+'\n' for r in rows))
    data=dataset.DataSet(str(sfm));data.config['processes']=2;data.config['read_processes']=1
    features_processing.run_features_processing(data,[r['name'] for r in rows],False)
    pairs=[(r['name'],anchor) for r in rows for anchor in r['anchors']]
    exifs={n:data.load_exif(n) for n in {v for p in pairs for v in p}}
    print('Native matching',len(pairs),'pairs',flush=True)
    matches=matching.match_images_with_pairs(data,{'processes':2},exifs,pairs)
    np.savez_compressed(root/'native-matches.npz',**{str(i):np.asarray(matches[pair]) for i,pair in enumerate(pairs)})
    atomic_json(root/'native-pairs.json',pairs);matching.clear_cache()
    tracks=dataset.DataSet(str(source)).load_tracks_manager()
    rec=max(json.loads(Path(plan['reconstruction']).read_text()),key=lambda r:len(r['shots']))
    lookup={name:{int(obs.id):tid for tid,obs in tracks.get_shot_observations(name).items() if tid in rec['points']} for name in names}
    K,D=camera_matrix(plan['camera']);scale=max(plan['camera']['width'],plan['camera']['height']);offset=np.array([(plan['camera']['width']-1)/2,(plan['camera']['height']-1)/2])
    output=[];minimum=int(data.config['robust_matching_min_match'])
    for row in rows:
        associations=defaultdict(lambda:defaultdict(set));paircounts={}
        for anchor in row['anchors']:
            match=np.asarray(matches[row['name'],anchor]).reshape(-1,2);paircounts[anchor]=len(match)
            if len(match)<minimum:continue
            for a,b in match:
                tid=lookup[anchor].get(int(b))
                if tid is not None:associations[int(a)][tid].add(anchor)
        # No ambiguous descriptor is silently assigned to competing landmarks.
        pairs3d=[(feature,next(iter(tids)),next(iter(tids.values()))) for feature,tids in associations.items() if len(tids)==1]
        multiplicity=Counter(tid for _,tid,_ in pairs3d)
        pairs3d=[p for p in pairs3d if multiplicity[p[1]]==1]
        feat=data.load_features(row['name']);points=feat.points[:,:2]*scale+offset
        tids=[p[1] for p in pairs3d];ids=np.array([p[0] for p in pairs3d],int)
        XYZ=np.array([rec['points'][tid]['coordinates'] for tid in tids],float).reshape(-1,3)
        UV=points[ids];held=np.array([holdout_track(tid) for tid in tids],bool)
        result=dict(name=row['name'],native_pair_matches=paircounts,unambiguous_3d_correspondences=len(tids),training_correspondences=int((~held).sum()),heldout_correspondences=int(held.sum()),accepted=False)
        if (~held).sum()>=6 and held.sum()>=10:
            cv2.setRNGSeed(0)
            ok,r,t,inliers=cv2.solvePnPRansac(XYZ[~held],UV[~held],K,D,iterationsCount=2000,reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if ok and inliers is not None and len(inliers)>=6:
                trainids=np.flatnonzero(~held)[inliers.ravel()]
                r,t=cv2.solvePnPRefineLM(XYZ[trainids],UV[trainids],K,D,r,t)
                projection=cv2.projectPoints(XYZ,r,t,K,D)[0].reshape(-1,2);error=np.linalg.norm(projection-UV,axis=1)
                rotation=cv2.Rodrigues(r)[0];center=(-rotation.T@t.ravel())+np.array(plan['origin_utm'])
                q=(XYZ@rotation.T+t.ravel())[:,2];good=(error<=4)&(q>0)
                bins=set(tuple(v) for v in np.floor(UV[good]/[plan['camera']['width']/4,plan['camera']['height']/4]).astype(int))
                held_errors=error[held];flight_support=Counter()
                for goodindex in np.flatnonzero(good):
                    for f in {n.split('__')[0] for n in pairs3d[goodindex][2]}:flight_support[f]+=1
                localized=[]
                for j in np.flatnonzero(good):
                    tid=tids[j];xyz=XYZ[j];newray=(center-np.array(plan['origin_utm'])-xyz);newray/=np.linalg.norm(newray)
                    oldrays=[]
                    for name in tracks.get_track_observations(tid):
                        if name not in rec['shots'] or name.split('__')[0]!=row['flight']:continue
                        shot=rec['shots'][name];R=cv2.Rodrigues(np.array(shot['rotation']))[0];C=-R.T@np.array(shot['translation']);ray=C-xyz;oldrays.append(ray/np.linalg.norm(ray))
                    angle=180. if not oldrays else float(np.degrees(np.arccos(np.clip(np.max(np.array(oldrays)@newray),-1,1))))
                    localized.append(dict(track=tid,xyz_utm=(xyz+plan['origin_utm']).tolist(),angle_to_nearest_existing_same_flight_deg=angle,heldout=bool(held[j])))
                result.update(training_inliers=len(trainids),verified_inliers=int(good.sum()),heldout_median_px=float(np.median(held_errors)),heldout_p90_px=float(np.percentile(held_errors,90)),heldout_inliers=int(good[held].sum()),occupied_4x4_bins=len(bins),inlier_anchor_flights=dict(flight_support),center_utm=center.tolist(),rotation_cam_to_utm=rotation.T.tolist(),retrieval_center_error_m=float(np.linalg.norm(center-row['retrieval_center_utm'])),verified_tracks=localized)
                result['accepted']=bool(len(trainids)>=PARAMETERS['minimum_pnp_inliers'] and len(bins)>=6 and np.median(held_errors)<=PARAMETERS['holdout_median_px'] and np.percentile(held_errors,90)<=PARAMETERS['holdout_p90_px'] and len(flight_support)>=min(2,len(plan['inventory'])))
        output.append(result);print('Localized',row['name'],result['accepted'],result.get('verified_inliers',0),flush=True)
    atomic_json(root/'verification.json',dict(identity=identity,parameters=PARAMETERS,rows=output,accepted_frames=sum(r['accepted'] for r in output),elapsed_seconds=time.time()-started,limitations=['Frozen all-flight landmark map and shared camera; this is conditional localization, not independently surveyed accuracy.','Hashed landmark holdout evaluates points excluded from pose fitting. Native pair geometry sees all pair matches.','No bundle adjustment, surface update or dense reconstruction has run.']))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['plan','verify']);p.add_argument('--run',type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--reconstruction',type=Path);p.add_argument('--transform',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mesh',type=Path)
    args=p.parse_args();(plan if args.stage=='plan' else verify)(args)
if __name__=='__main__':main()
