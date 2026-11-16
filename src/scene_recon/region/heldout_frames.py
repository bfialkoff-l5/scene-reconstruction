"""Localize unused neighboring video frames against frozen SfM tracks, without BA.

Selection is fixed before rendering: one unused frame on either side of each
recorded review frame, nearest15-frame offset within12..30frames. Failed poses
remain reported; selection is never retuned to the rendered result.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2
from .schema import atomic_json
from .surface_reconstruction import identity

def run(cfg,root):
    from opensfm import dataset,features,pygeometry
    root=Path(root);root.mkdir(parents=True,exist_ok=True);images=root/'images';images.mkdir(exist_ok=True)
    source=Path(cfg['source_dense'])/'opensfm';data=dataset.DataSet(str(source));rec=data.load_reconstruction()[0];tracks=data.load_tracks_manager();rect=json.loads((source/'undistorted/reconstruction.json').read_text())[0]
    rows=json.loads(Path(cfg['selection_rows']).read_text());lookup={r['name']:r for r in rows};registered=set(rec.shots);plan=[]
    for name in json.loads(Path(cfg['review_plan']).read_text())['shots']:
        anchor=lookup[name]
        for direction in [-1,1]:
            choices=sorted(range(12,31),key=lambda v:(abs(v-15),v))
            frame=next(anchor['frame']+direction*d for d in choices if anchor['frame']+direction*d>=0 and not any(r['flight']==anchor['flight'] and r['stream']==anchor['stream'] and r['frame']==anchor['frame']+direction*d for r in rows))
            selected=dict(anchor=anchor['name'],name=f"{anchor['flight']}__{anchor['stream']}__{frame:06d}.png",frame=frame,flight=anchor['flight'],stream=anchor['stream'],video_path=anchor['video_path'],source_video_sha256=anchor['source_video_sha256'])
            if selected['name'] in registered:raise ValueError('Heldout image is part of reconstruction')
            plan.append(selected)
    atomic_json(root/'selection-plan.json',dict(frames=plan,policy='Nearest unused +/-15-frame neighbors in fixed12..30frame search; no reconstruction/product-dependent reselection'))
    rawcam=rec.shots[plan[0]['anchor']].camera;rectspec=next(iter(rect['cameras'].values()));rectcam=pygeometry.Camera.create_perspective(rectspec['focal'],0,0);rectcam.width=rectspec['width'];rectcam.height=rectspec['height']
    mx,my=pygeometry.compute_camera_mapping(rawcam,rectcam,rectcam.width,rectcam.height)
    # Real selected-frame capability check before using these maps on unseen frames.
    anchor=lookup[plan[0]['anchor']];original=cv2.imread(anchor['image_path']);stored=cv2.imread(str(source/'undistorted/images'/(anchor['name']+'.tif')));computed=cv2.remap(original,mx,my,cv2.INTER_LINEAR);mae=float(np.mean(np.abs(stored.astype(float)-computed.astype(float))))
    if mae>1.:raise ValueError('Native rectification capability check failed: '+str(mae))
    atomic_json(root/'rectification-proof.json',dict(anchor=anchor['name'],mean_absolute_channel_difference=mae,raw_camera_id=rawcam.id,pinhole_focal=rectcam.focal))
    features_cache={};observations_cache={};video_hashes={};outputs=[]
    for item in plan:
        entry=dict(item);video=Path(item['video_path'])
        try:
            if str(video) not in video_hashes:
                video_hashes[str(video)]=identity(video)
                if video_hashes[str(video)]['sha256']!=item['source_video_sha256']:raise ValueError('Source video identity changed')
            cap=cv2.VideoCapture(str(video))
            if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,item['frame']):raise ValueError('Cannot seek original video')
            ok,bgr=cap.read();position=cap.get(cv2.CAP_PROP_POS_FRAMES);cap.release()
            if not ok or abs(position-item['frame']-1)>0.1:raise ValueError('Source video frame index mismatch')
            rawpath=images/(item['name']+'-raw.png');cv2.imwrite(str(rawpath),bgr)
            points,desc,_=features.extract_features(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),data.config,False)
            neighbors=sorted([r for r in rows if r['flight']==item['flight'] and r['stream']==item['stream'] and r['name'] in registered],key=lambda r:(abs(r['frame']-item['frame']),r['name']))[:5]
            candidates=[]
            for neighbor in neighbors:
                name=neighbor['name']
                if name not in features_cache:features_cache[name]=data.load_features(name);observations_cache[name]={int(o.id):tid for tid,o in tracks.get_shot_observations(name).items() if tid in rec.points}
                train=features_cache[name];mapping=observations_cache[name];matches=cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc.astype(np.float32),train.descriptors.astype(np.float32),k=2)
                for pair in matches:
                    if len(pair)==2 and pair[0].distance<.75*pair[1].distance and pair[0].trainIdx in mapping:candidates.append((pair[0].distance,pair[0].queryIdx,mapping[pair[0].trainIdx]))
            chosen=[];queries=set();ids=set()
            for distance,query,tid in sorted(candidates):
                if query in queries or tid in ids:continue
                queries.add(query);ids.add(tid);chosen.append((query,tid))
            if len(chosen)<60:raise ValueError('Insufficient heldout feature-to-track matches: '+str(len(chosen)))
            xyz=np.array([rec.points[tid].coordinates for q,tid in chosen]);uv=np.array([points[q,:2] for q,tid in chosen]);rays=np.array([rawcam.pixel_bearing(v) for v in uv]);xy=rays[:,:2]/rays[:,2,None]
            cv2.setRNGSeed(0);ok,rvec,tvec,inliers=cv2.solvePnPRansac(xyz,xy,np.eye(3),None,iterationsCount=2000,reprojectionError=.0015,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers)<50 or len(inliers)<.25*len(chosen):raise ValueError('Heldout PnP insufficient inliers')
            ind=inliers.ravel();rvec,tvec=cv2.solvePnPRefineLM(xyz[ind],xy[ind],np.eye(3),None,rvec,tvec);R=cv2.Rodrigues(rvec)[0];C=-R.T@tvec.ravel();predicted=np.array([rawcam.project(R@p+tvec.ravel()) for p in xyz[ind]]);error=np.linalg.norm(predicted-uv[ind],axis=1)*max(rawcam.width,rawcam.height)
            reference=rec.shots[item['anchor']];delta=float(np.linalg.norm(C-reference.pose.get_origin()));angle=float(np.arccos(np.clip((np.trace(R@reference.pose.get_rotation_matrix().T)-1)/2,-1,1))*180/np.pi)
            if np.median(error)>3 or delta>20 or angle>15:raise ValueError(f'Heldout pose gate failed: reprojection{np.median(error)}, center{delta}, rotation{angle}')
            rectified=cv2.remap(bgr,mx,my,cv2.INTER_LINEAR);path=images/(item['name']+'-rectified512.png');cv2.imwrite(str(path),cv2.resize(rectified,(512,288),interpolation=cv2.INTER_AREA))
            entry.update(valid=True,R=R.tolist(),C=C.tolist(),focal=rectcam.focal,image=str(path),raw_image=identity(rawpath),matches=len(chosen),inliers=len(ind),median_reprojection_px=float(np.median(error)),p90_reprojection_px=float(np.percentile(error,90)),distance_from_anchor_m=delta,rotation_from_anchor_deg=angle,neighbors=[r['name'] for r in neighbors])
        except Exception as exc:entry.update(valid=False,error=str(exc))
        outputs.append(entry);print(item['name'],entry['valid'],entry.get('inliers',entry.get('error')),flush=True)
        atomic_json(root/'poses.json',dict(frames=outputs,source_geometry=identity(source/'reconstruction.json'),videos=video_hashes,method='Previously unused frames localized by nativeDSPSIFT-to-frozen3Dtracks and robustPnP; cameras/calibration/surface not optimized. Every attempted pose and failure retained. Pixel evidence is held out of reconstruction/depth/texturing, but poses depend on fitted SfM landmarks; not independent survey truth.'))
    if sum(r['valid'] for r in outputs)<8:raise ValueError('Too few heldout poses; failures retained without reselection')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
