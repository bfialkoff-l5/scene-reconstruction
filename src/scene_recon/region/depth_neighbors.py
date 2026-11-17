"""Add geometrically complementary dense neighbors to native view lists.

Uses solved cameras and a deterministic whole-scene mesh probe lattice. Keeps
all existing native depth neighbors and adds up to four usable complementary
views. No site coordinates, review windows, flight quotas or holdout matches.
Coarse z-buffer visibility is a proposal approximation, not evidence of depth.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from .depth_consensus import header
from .schema import atomic_json
from .surface_reconstruction import identity


def complement(candidates,existing,centers,target,limit=4):
    chosen=list(dict.fromkeys(existing));added=[]
    for _ in range(limit):
        ranked=[]
        for item in candidates:
            j=item['id']
            if j in chosen:continue
            ray=centers[j]-target;ray/=np.linalg.norm(ray)
            if chosen:
                rays=centers[chosen]-target;rays/=np.linalg.norm(rays,axis=1)[:,None]
                angle=float(np.degrees(np.arccos(np.clip((rays@ray).max(),-1,1))))
            else:angle=5.
            score=item['score']*(.3+.7*min(angle/5.,1.))
            ranked.append((score,-j,item))
        if not ranked:break
        item=max(ranked,key=lambda x:x[:2])[2];chosen.append(item['id']);added.append(item)
    # Native fork355 filters only its first8 neighbors; interleave useful new
    # directions with existing order, rather than appending them beyond that gate.
    ordered=[];original=list(dict.fromkeys(existing));extra=[a['id'] for a in added]
    for k in range(max(len(original),len(extra))):
        if k<len(original):ordered.append(original[k])
        if k<len(extra):ordered.append(extra[k])
    return ordered,added


def run(cfg,output):
    from opensfm import io
    output=Path(output);output.mkdir(parents=True,exist_ok=True);start=time.time()
    rec=io.reconstructions_from_json(json.loads(Path(cfg['rectified']).read_text()))[0]
    if cfg.get('camera_order_audit'):order_file=Path(cfg['camera_order_audit'])
    else:
        from .interface_camera_check import check
        order_file=output/'native-camera-order.json';check(cfg['scene'],cfg['rectified'],order_file)
    audit=json.loads(order_file.read_text());names=[r['name'] for r in audit['rows']]
    if set(names)!=set(rec.shots) or len(names)!=len(set(names)):raise ValueError('Native camera order/population mismatch')
    indices={n:i for i,n in enumerate(names)};centers=np.array([rec.shots[n].pose.get_origin() for n in names]);old={};depths=sorted(Path(cfg['depths']).glob('depth*.dmap'))
    for path in depths:
        h=header(path);i=int(h['ids'][0])
        if names[i]!=h['name']:raise ValueError('Depth image IDs do not match exported native camera order')
        old[i]=[int(j) for j in h['ids'][1:] if j!=i]
    data=np.load(cfg['lattice']);cells=data['cell'];startcell=np.r_[True,np.diff(cells)!=0];first=np.flatnonzero(startcell);xy=data['xy'];origin=data['origin'];z=data['z']
    # Deterministic every-fourth covered cell, with its lowest existing surface.
    # Unknown ground is not invented, and no maximum-height rejection is applied.
    select=np.arange(0,len(first),4);points=np.c_[xy[select]-origin[:2],z[first[select]]-origin[2]]
    visible=[]
    for i,name in enumerate(names):
        s=rec.shots[name];cam=s.camera;cp=s.pose.transform_many(points);p=cam.project_many(cp);uv=(p*np.array([cam.width,cam.width])+np.array([(cam.width-1)/2,(cam.height-1)/2]))/np.array([cam.width,cam.height]);valid=(cp[:,2]>0)&np.isfinite(uv).all(1)&(uv[:,0]>.025)&(uv[:,0]<.975)&(uv[:,1]>.025)&(uv[:,1]<.975);ids=np.flatnonzero(valid)
        if len(ids):
            bins=np.floor(uv[ids]*[64,36]).astype(int);binid=bins[:,1]*64+bins[:,0];near=np.full(64*36,np.inf);np.minimum.at(near,binid,cp[ids,2]);ids=ids[cp[ids,2]<=near[binid]*1.03+2.]
        visible.append(ids)
    V=csr_matrix((np.ones(sum(map(len,visible)),np.float32),(np.repeat(np.arange(len(names)),list(map(len,visible))),np.concatenate(visible))),shape=(len(names),len(points)))
    counts=np.asarray(V.sum(1)).ravel();overlap=(V@V.T).toarray();rows=[];lines=[]
    for i,name in enumerate(names):
        possible=np.flatnonzero((overlap[i]>=12)&(overlap[i]/np.maximum(1,np.minimum(counts[i],counts))>=.15));candidates=[];target=np.median(points[visible[i]],axis=0) if len(visible[i]) else centers[i]+rec.shots[name].pose.get_rotation_matrix().T@np.array([0,0,100.])
        for j in possible:
            if j==i:continue
            shared=np.intersect1d(visible[i],visible[j],assume_unique=True);P=points[shared[np.linspace(0,len(shared)-1,min(64,len(shared))).astype(int)]];a=centers[i]-P;b=centers[j]-P;ra=np.linalg.norm(a,axis=1);rb=np.linalg.norm(b,axis=1);angles=np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/ra/rb,-1,1)));angle=float(np.median(angles));ratio=float(np.median(np.maximum(ra,rb)/np.minimum(ra,rb)))
            if not(1<=angle<=45) or ratio>2.5:continue
            score=float(overlap[i,j]/max(1,counts[i])*np.sqrt(len(shared))*np.sin(np.radians(min(angle,20))))
            candidates.append(dict(id=int(j),name=names[j],score=score,median_angle_deg=angle,shared_probes=len(shared),cross_flight=name.split('__')[0]!=names[j].split('__')[0]))
        selected,added=complement(candidates,old.get(i,[]),centers,target,cfg.get('additional_views',4));selected=[j for j in selected if j!=i]
        if not selected:raise ValueError('No existing or geometrically supported neighbors for '+name)
        lines.append(' '.join(map(str,[i,*selected])));rows.append(dict(id=i,name=name,original=old.get(i,[]),selected=selected,added=added,probe_visibility=len(visible[i])))
    neighborfile=output/'neighbors.txt';neighborfile.write_text('\n'.join(lines)+'\n');report=dict(inputs=dict(rectified=identity(cfg['rectified']),camera_order_audit=identity(order_file),lattice=identity(cfg['lattice'])),config=cfg,algorithm=identity(__file__),rows=rows,images=len(rows),depth_headers_checked=len(depths),probe_points=len(points),added_views=sum(len(r['added']) for r in rows),added_cross_flight_views=sum(a['cross_flight'] for r in rows for a in r['added']),elapsed_seconds=time.time()-start,output=identity(neighborfile),limits='Mesh probes are approximate visibility proposals; no missing-depth veto, forced cross-flight quota, review-window tuning or image evidence claimed. Original native neighbors retained; native output depth headers must verify actual use.')
    atomic_json(output/'neighbors.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
