"""Whole-AOI deficit retrieval and automatic temporal bridge proposals.

The native adapter verifies/localizes/grows these proposals. Metadata scoring is
explicitly potential coverage; it never marks a terrain cell as reconstructed.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .selection import approximate_footprints,explicit_pairs,extract_records,frame_name

def project_pixels(q,K,D):
    x=q[...,0]/np.where(abs(q[...,2])>1e-8,q[...,2],np.nan);y=q[...,1]/np.where(abs(q[...,2])>1e-8,q[...,2],np.nan);r=x*x+y*y;k1,k2,p1,p2,k3=D;rad=1+k1*r+k2*r*r+k3*r*r*r
    return np.stack([K[0,0]*(x*rad+2*p1*x*y+p2*(r+2*x*x))+K[0,2],K[1,1]*(y*rad+p1*(r+2*y*y)+2*p2*x*y)+K[1,2]],axis=-1)

def trajectory_prediction(frames,centers,rotations,registered,fps):
    """Interpolate solved-vs-raw local trajectory corrections; preserve raw alternatives."""
    predicted=centers.copy();R=rotations.copy();distance=np.full(len(frames),np.inf)
    if not registered:return predicted,R,distance
    registered=sorted(registered,key=lambda r:r['frame']);rf=np.array([r['frame'] for r in registered]);indices=np.searchsorted(frames,rf);valid=indices<len(frames);registered=[r for r,b in zip(registered,valid) if b];rf=rf[valid];indices=indices[valid]
    if not len(rf):return predicted,R,distance
    dC=np.array([r['center_utm'] for r in registered])-centers[indices];dR=np.array([cv2.Rodrigues(np.array(r['rotation_cam_to_utm'])@rotations[i].T)[0].ravel() for r,i in zip(registered,indices)])
    nearest=np.min(abs(frames[:,None]-rf[None]),axis=1)/fps;distance=nearest;weight=np.exp(-np.maximum(0,nearest-2)/15)
    for k in range(3):predicted[:,k]+=np.interp(frames,rf,dC[:,k])*weight
    delta=np.column_stack([np.interp(frames,rf,dR[:,k]) for k in range(3)])*weight[:,None]
    for i,v in enumerate(delta):R[i]=cv2.Rodrigues(v)[0]@rotations[i]
    return predicted,R,distance

def temporal_bridge_indices(frame_numbers,centers,quality,eligible,registered_frames,target_index,fps,max_bridges=10):
    """Connect source time, including frames not chosen by the initial backbone."""
    if not registered_frames:return []
    target=int(frame_numbers[target_index]);anchor=min(registered_frames,key=lambda n:abs(n-target));gap=abs(target-anchor);step=max(1,round(.5*fps))
    if gap<=step:return []
    count=min(max_bridges,max(0,int(np.ceil(gap/step))-1));out=[]
    for value in np.linspace(anchor,target,count+2)[1:-1]:
        possible=np.flatnonzero(eligible&(abs(frame_numbers-value)<=max(1,round(.05*fps))))
        if not len(possible):continue
        best=int(max(possible,key=lambda i:(quality[i],-abs(frame_numbers[i]-value))))
        if out and np.linalg.norm(centers[best,:2]-centers[out[-1],:2])<1:continue
        if best!=target_index:out.append(best)
    return out

def _load_deficits(probe,run,selection,checkpoint,mission):
    source=probe
    if isinstance(probe,(str,Path)):source=json.loads(Path(probe).read_text())
    if 'deficits_path' in source:source=json.loads(Path(source['deficits_path']).read_text())
    deficits=source.get('deficits',[]) if isinstance(source,dict) else source
    if not isinstance(deficits,list):raise ValueError('Probe deficits must contain a list or deficits_path')
    grid=np.load(run/'selection/aoi-grid.npz');mask=grid['mask'];origin=grid['origin_utm'];step=float(grid['grid_m']);ys,xs=np.nonzero(mask);eligible=np.column_stack([origin[0]+(xs+.5)*step,origin[1]+(ys+.5)*step]);tree=cKDTree(eligible);targets=[];unrepairable=[]
    for i,d in enumerate(deficits):
        if not d.get('repairable_by_views',True):unrepairable.append(d);continue
        xy=d.get('center_utm')
        if xy is None and d.get('center_local') is not None:xy=(np.array(d['center_local'][:2])+selection['world']['origin_utm'][:2]).tolist()
        if xy is None:raise ValueError('Deficit requires explicit center_utm or center_local')
        xy=np.array(xy,float)[:2];nearest,idx=tree.query(xy)
        if nearest>16:continue # Tile belongs entirely outside frozen AOI; source NPZ remains intact.
        col,row=np.floor((xy-origin)/step).astype(int)
        if not (0<=row<mask.shape[0] and 0<=col<mask.shape[1] and mask[row,col]):xy=eligible[int(idx)]
        targets.append(dict(d,id=str(d.get('id',i)),center_utm=xy.tolist(),height_median_m=d.get('height_median_m'),priority=float(d.get('priority',1)),deficit_cells=int(d.get('deficit_cells',1))))
    # Uniform deterministic tile coverage, with priority ordering inside each chunk.
    targets.sort(key=lambda d:(-d['priority'],d['id']))
    if len(targets)>1200:
        byspace=sorted(targets,key=lambda d:(d['center_utm'][0],d['center_utm'][1]));targets=[byspace[i] for i in np.linspace(0,len(byspace)-1,1200,dtype=int)]
    return targets,unrepairable,len(deficits)

def propose_refinement(run: Path, mission: dict, checkpoint: dict, deficits: dict, round_index: int=0) -> dict:
    run=Path(run);folder=run/'refinement'/f'round-{round_index:02d}';folder.mkdir(parents=True,exist_ok=True);selection=json.loads((run/'selection.json').read_text());targets,unrepairable,total_deficits=_load_deficits(deficits,run,selection,checkpoint,mission);budget=mission['refinement'];empty=dict(rows=[],pairs=[],max_accept=budget['max_new_images_per_round'],stop_reason='no_qualified_proposals',round_index=round_index)
    if not targets:
        result=dict(empty,diagnostics=dict(total_deficits=total_deficits,unrepairable_deficits=len(unrepairable)));(folder/'proposals.json').write_text(json.dumps(result,indent=2));return result
    components=json.loads(Path(checkpoint['reconstruction_path']).read_text());rec=max(components,key=lambda c:len(c['shots']));world=checkpoint.get('world_frame',selection['world']);origin=np.array(world['origin_utm']);oldrows={r['name']:r for r in selection['rows']};oldrows.update({r['name']:r for r in checkpoint.get('all_rows',[]) if isinstance(r,dict)});oldrows.update({r['name']:r for r in checkpoint.get('accepted_rows',[]) if isinstance(r,dict)});registered={};known_rows=[]
    for name,shot in rec['shots'].items():
        if name not in oldrows:continue
        row=dict(oldrows[name]);R=cv2.Rodrigues(np.array(shot['rotation']))[0];C=-R.T@np.array(shot['translation'])+origin;row['retrieval_center_utm']=C.tolist();registered.setdefault((row['flight'],row['stream']),[]).append(dict(frame=row['frame'],center_utm=C.tolist(),rotation_cam_to_utm=R.T.tolist()));known_rows.append(row)
    camera=next(iter(rec['cameras'].values()));scale=max(camera['width'],camera['height']);cam=dict(K=[[camera['focal_x']*scale,0,(camera['width']-1)/2+camera.get('c_x',0)*scale],[0,camera['focal_y']*scale,(camera['height']-1)/2+camera.get('c_y',0)*scale],[0,0,1]],D=[camera.get(k,0) for k in ['k1','k2','p1','p2','k3']],width=camera['width'],height=camera['height']);K,D=np.array(cam['K']),np.array(cam['D']);xyz=np.array([p['coordinates'] for p in rec['points'].values()]);xy=np.array([t['center_utm'] for t in targets]);z=[];pointtree=cKDTree(xyz[:,:2]+origin[:2]) if len(xyz) else None;fallback=float(np.median(xyz[:,2])+origin[2]) if len(xyz) else float(np.median(selection['ground_retrieval_heights']))
    for target in targets:
        h=target['height_median_m']
        if h is None and pointtree is not None:
            distance,ix=pointtree.query(target['center_utm'],k=min(8,len(xyz)));near=np.atleast_1d(ix)[np.atleast_1d(distance)<40]
            if len(near):h=float(np.median(xyz[near,2])+origin[2])
        z.append(fallback if h is None else float(h))
    targetxyz=np.column_stack([xy,z]);weight=np.array([max(.1,t['priority'])*np.sqrt(max(1,t['deficit_cells'])) for t in targets]);padding=mission['selection']['initial_nominal_pixel_search_padding'];margin=mission['selection']['direct_view_interior_margin_fraction']*scale;anglelimit=mission['selection']['direct_view_max_off_vertical_deg'];hist=run/'refinement/proposal-history.json';history=json.loads(hist.read_text()) if hist.exists() else {};seen=set(n for names in history.values() for n in names);catalogs=[];ranked=[]
    for info in selection['inventory']:
        raw=np.load(info['index_path']);idx={k:raw[k] for k in raw.files};frames=idx['frame_numbers'];C=idx['values'][:,:3];R=idx['rotations_cam_to_utm'];key=(info['flight'],info['stream']);corrected,correctR,distance=trajectory_prediction(frames,C,R,registered.get(key,[]),info['fps']);valid=idx['scope']&idx['ground_eligible']&np.isfinite(idx['quality_score']);step=max(1,round(info['fps']*mission['selection']['candidate_time_step_s']));pool=np.flatnonzero(valid&(np.arange(len(frames))%step==0));ci=len(catalogs);catalogs.append(dict(info=info,idx=idx,C=C,R=R,corrected=corrected,correctR=correctR,distance=distance,registered=registered.get(key,[])))
        def score(indices):
            results=[]
            for start in range(0,len(indices),128):
                ix=indices[start:start+128];best=np.zeros(len(ix));bestcover=[[] for _ in ix];rawpreferred=np.zeros(len(ix),bool)
                for alternative,(cc,rr) in enumerate([(corrected[ix],correctR[ix]),(C[ix],R[ix])]):
                    q=np.einsum('nki,ntk->nti',rr,targetxyz[None]-cc[:,None]);uv=project_pixels(q,K,D);border=np.minimum.reduce([uv[:,:,0],uv[:,:,1],cam['width']-1-uv[:,:,0],cam['height']-1-uv[:,:,1]]);delta=cc[:,None]-targetxyz[None];length=np.linalg.norm(delta,axis=2);off=np.degrees(np.arccos(np.clip(delta[:,:,2]/length,-1,1)));potential=(q[:,:,2]>5)&(border>=-padding)&(off<=85);direct=potential&(border>=margin)&(off<=anglelimit);gsd=min(K[0,0],K[1,1])*np.maximum(0,delta[:,:,2])/np.maximum(length*length,1);quality=.3+.7*np.clip(idx['quality_score'][ix],0,1);scores=np.sum((direct+.1*potential)*weight[None]*np.minimum(1,gsd/10),axis=1)*quality
                    for k in range(len(ix)):
                        if scores[k]>best[k]:best[k]=scores[k];bestcover[k]=np.flatnonzero(direct[k] if direct[k].any() else potential[k]).tolist();rawpreferred[k]=bool(alternative)
                for k,i in enumerate(ix):
                    name=frame_name(info['flight'],info['stream'],int(frames[i]))
                    if best[k]>0 and name not in rec['shots'] and name not in seen:results.append(dict(catalog=ci,index=int(i),score=float(best[k]),targets=bestcover[k],raw_preferred=bool(rawpreferred[k])))
            return results
        coarse=score(pool);expand=set()
        for candidate in sorted(coarse,key=lambda c:-c['score'])[:40]:
            i=candidate['index'];expand.update(range(max(0,i-step),min(len(frames),i+step+1)))
        expanded=score(np.array(sorted(i for i in expand if valid[i]),int));byid={c['index']:c for c in coarse+expanded};ranked.extend(byid.values())
    # Preserve source flight/direction diversity instead of filling with adjacent duplicates.
    ranked.sort(key=lambda c:(-c['score'],catalogs[c['catalog']]['info']['flight'],c['index']));chosen=[];records={};direct_limit=min(budget['max_new_images_per_round'],budget['max_proposals_per_round']);max_proposals=budget['max_proposals_per_round'];remaining_budget_rejections=0
    def record(ci,i,role,proposal):
        c=catalogs[ci];info=c['info'];idx=c['idx'];frame=int(idx['frame_numbers'][i]);name=frame_name(info['flight'],info['stream'],frame);rawq=idx['quality_raw'][i];use_raw=proposal.get('raw_preferred',False);cc=c['C'][i] if use_raw else c['corrected'][i];rr=c['R'][i] if use_raw else c['correctR'][i];heights=np.array(selection['ground_retrieval_heights']);bb,poly=approximate_footprints(cc[None],rr[None],cam,heights,anglelimit,mission['selection']['direct_view_interior_margin_fraction']);return dict(name=name,flight=info['flight'],stream=info['stream'],frame=frame,video_path=info['video_path'],image_path=str(run/'images'/name),center_utm=c['C'][i].tolist(),rotation_prior=cv2.Rodrigues(c['R'][i].T)[0].ravel().tolist(),timestamp=frame/info['fps'],camera=info['camera'],retrieval_camera=cam,source_video_sha256=info['video_sha256'],quality=dict(feature_count=int(rawq[0]),sharpness=float(rawq[1]),exposure_fraction=float(rawq[2]),score=float(idx['quality_score'][i]),reduced_max_side=640),selection_role=role,proposal_round=round_index,retrieval_center_utm=cc.tolist(),retrieval_rotation_cam_to_utm=rr.tolist(),retrieval_uses_raw_alternative=use_raw,nearest_registered_time_s=float(c['distance'][i]) if np.isfinite(c['distance'][i]) else None,proposal_target_ids=[targets[t]['id'] for t in proposal.get('targets',[])],potential_gain_not_verified=True,footprint_bounds_utm=bb[0].tolist() if np.isfinite(bb[0]).all() else [None]*4,footprint_utm=poly[0])
    for proposal in ranked:
        if len(chosen)>=direct_limit or len(records)>=max_proposals:break
        ci,i=proposal['catalog'],proposal['index'];c=catalogs[ci];C=c['corrected'][i]
        if any(p['catalog']==ci and (np.linalg.norm(C-catalogs[ci]['corrected'][p['index']])<2 or abs(int(c['idx']['frame_numbers'][i])-int(c['idx']['frame_numbers'][p['index']]))<max(2,round(.1*c['info']['fps']))) for p in chosen):continue
        name=frame_name(c['info']['flight'],c['info']['stream'],int(c['idx']['frame_numbers'][i]));records[name]=record(ci,i,'deficit_direct_or_context',proposal);chosen.append(proposal)
        valid=c['idx']['scope']&c['idx']['ground_eligible']&np.isfinite(c['idx']['quality_score']);bridge=temporal_bridge_indices(c['idx']['frame_numbers'],c['C'],c['idx']['quality_score'],valid,[r['frame'] for r in c['registered']],i,c['info']['fps'],10)
        for bi in bridge:
            bname=frame_name(c['info']['flight'],c['info']['stream'],int(c['idx']['frame_numbers'][bi]))
            if bname in rec['shots'] or bname in records or bname in seen:continue
            if len(records)>=max_proposals:remaining_budget_rejections+=1;break
            records[bname]=record(ci,bi,'temporal_bridge',proposal)
    rows=list(records.values());extract_records(rows,run/'images');pairrows={r['name']:r for r in known_rows+rows};pairs=explicit_pairs(list(pairrows.values()),mission);newnames=set(records);pairs=[p for p in pairs if p[0] in newnames or p[1] in newnames];history[str(round_index)]=sorted(records);hist.parent.mkdir(exist_ok=True);hist.write_text(json.dumps(history,indent=2));result=dict(required_outputs=[r['image_path'] for r in rows]+[str(folder/'proposals.json')],rows=rows,pairs=pairs,max_accept=budget['max_new_images_per_round'],round_index=round_index,proposal_manifest=str(folder/'proposals.json'),stop_reason=None if rows else 'no_qualified_proposals',diagnostics=dict(total_deficit_tiles=total_deficits,queried_repairable_tiles=len(targets),unrepairable_tiles=len(unrepairable),candidate_ranked=len(ranked),direct_proposals=len(chosen),temporal_bridges=sum(r['selection_role']=='temporal_bridge' for r in rows),budget_truncated_bridge_candidates=remaining_budget_rejections,trajectory_correction='Interpolated solved-minus-raw camera center and rotation with distance decay; raw alternative retained',native_frame_rate_expansion='Allnativeframes in ±candidate_time_step around top40coarsecandidates perflight',verification='Allproposalcoverageisgeometricretrievalonly; nativeimagegeometryandmeasuredprobe decideacceptance'))
    (folder/'proposals.json').write_text(json.dumps(result,indent=2));return result
