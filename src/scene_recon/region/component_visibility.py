"""Conservative detached-surface veto from observed sparse-landmark rays.

Unknown is retained. A component must be redundantly covered by the main mesh
and broadly contradict strong photographic tracks before removal is eligible.
No site coordinates, hand-selected components, terrain or semantic masks.
"""
import argparse,itertools,json,math,time,gzip
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull,QhullError
from .mesh_layers import mesh_arrays
from .surface_check import Surface
from .surface_reconstruction import identity
from .schema import atomic_json

POLICY=dict(minimum_track_views=6,maximum_inlier_error_px=4.,maximum_median_error_px=2.,minimum_track_angle_deg=1.,pixel_sigma_floor=1.5,orientation_margin_deg=.1,minimum_range_margin_m=10.,pose_margin_m=3.,range_margin_multiplier=3.,minimum_lower_gap_m=5.,minimum_contradicting_tracks=10,maximum_endorsing_tracks=2,minimum_contradiction_fraction=.95,minimum_camera_groups=2,camera_group_angle_deg=3.,minimum_witness_hull_fraction=.25)

def hull_area(points):
    try:return float(ConvexHull(np.asarray(points)[:,:2]).volume) if len(points)>=3 else 0.
    except QhullError:return 0.

def camera_groups(centers,target,degrees):
    dirs=np.asarray(centers)-target
    if not len(dirs):return 0
    dirs/=np.linalg.norm(dirs,axis=1)[:,None];anchors=[];threshold=np.cos(np.radians(degrees))
    for d in dirs:
        if not any(d@a>=threshold for a in anchors):anchors.append(d)
    return len(anchors)

def decision(row,policy=POLICY):
    n=row['contradicting_tracks'];e=row['endorsing_tracks']
    return bool(row['all_vertices_and_centroids_have_lower_surface'] and n>=policy['minimum_contradicting_tracks'] and e<=policy['maximum_endorsing_tracks'] and n/max(1,n+e)>=policy['minimum_contradiction_fraction'] and row['contradicting_camera_groups']>=policy['minimum_camera_groups'] and row['witness_hull_fraction']>=policy['minimum_witness_hull_fraction'])

def scan_xy_range(center,direction,world_xy,sigma_xy,policy=POLICY):
    """Closest ray range to isotropic XY measurement; no altitude input exists."""
    center=np.asarray(center);direction=np.asarray(direction);world_xy=np.asarray(world_xy)
    h2=float(direction[:2]@direction[:2])
    if h2<1e-8 or not np.isfinite(sigma_xy) or sigma_xy<=0:return None
    distance=float((world_xy-center[:2])@direction[:2]/h2)
    if distance<=0:return None
    cross=float(np.linalg.norm(center[:2]+distance*direction[:2]-world_xy))
    horizontal_sigma=math.sqrt(sigma_xy**2+(policy['pose_margin_m']/3)**2+(distance*np.radians(policy['orientation_margin_deg']))**2)
    if cross>policy['range_margin_multiplier']*horizontal_sigma:return None
    margin=max(policy['minimum_range_margin_m'],policy['range_margin_multiplier']*horizontal_sigma/math.sqrt(h2)+policy['pose_margin_m'])
    return distance,margin,cross

def run(cfg,output,apply=False):
    from opensfm import io,dataset
    root=Path(output);root.mkdir(parents=True,exist_ok=True);mesh=Path(cfg['mesh']);geometry=Path(cfg['geometry']);folder=Path(cfg['opensfm']);policy=dict(POLICY,**cfg.get('policy',{}))
    signature=dict(mesh=identity(mesh),geometry=identity(geometry),tracks=identity(folder/'tracks.csv'),algorithm=identity(__file__),policy=policy)
    if cfg.get('scan_controls'):
        signature.update(scan_controls=identity(cfg['scan_controls']),transform=identity(cfg['transform']))
    marker=root/'visibility-audit.json';started=time.time();v,f=mesh_arrays(mesh)
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);graph=coo_matrix((np.ones(len(edges),dtype='u1'),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr();nc,labels=connected_components(graph,directed=False);fl=labels[f[:,0]];counts=np.bincount(fl,minlength=nc);dominant=int(counts.argmax());del edges,graph
    if marker.exists():
        report=json.loads(marker.read_text())
        if report['inputs']!=signature:raise ValueError('Component evidence inputs changed')
    else:
        raw=json.loads(geometry.read_text())[0];rec=io.reconstructions_from_json([raw])[0];tracks=dataset.DataSet(str(folder)).load_tracks_manager();centers={n:s.pose.get_origin() for n,s in rec.shots.items()};rotations={n:s.pose.get_rotation_matrix() for n,s in rec.shots.items()}
        main=Surface(v[f[fl==dominant]].astype(float));quality={};scan_by_shot={};origin=None
        if cfg.get('scan_controls'):
            origin=np.array(json.loads(Path(cfg['transform']).read_text())['mesh_to_global_utm_translation'])
            records=json.load(gzip.open(cfg['scan_controls'],'rt'))
            for record in records:
                if record['split']=='train' and record['shot'] in rec.shots:scan_by_shot.setdefault(record['shot'],[]).append(record)
        def point_key(P,pid):
            return str(pid) if origin is None else 'world-cell:'+str(tuple(np.floor((P[:2]+origin[:2])/2).astype(int)))
        def strong_point(pid):
            pid=str(pid)
            if pid in quality:return quality[pid]
            quality[pid]=None
            if pid not in rec.points:return None
            P=np.array(rec.points[pid].coordinates);observations=tracks.get_track_observations(pid);errors=[];Cs=[]
            for name,obs in observations.items():
                if name not in rec.shots:continue
                shot=rec.shots[name];cp=shot.pose.transform(P)
                if cp[2]<=0:continue
                error=float(np.linalg.norm(shot.camera.project(cp)-obs.point)*max(shot.camera.width,shot.camera.height))
                if error<=policy['maximum_inlier_error_px']:errors.append(error);Cs.append(centers[name])
            if len(errors)<policy['minimum_track_views'] or np.median(errors)>policy['maximum_median_error_px']:return None
            dirs=P-np.array(Cs);dirs/=np.linalg.norm(dirs,axis=1)[:,None];angle=float(np.arccos(np.clip((dirs@dirs.T).min(),-1,1)))
            if angle<np.radians(policy['minimum_track_angle_deg']):return None
            result=dict(P=P,angle=angle,sigma_px=max(policy['pixel_sigma_floor'],float(np.sqrt(np.mean(np.square(errors))))),views=len(errors),median_error_px=float(np.median(errors)))
            quality[pid]=result;return result
        rows=[]
        for c in range(nc):
            if c==dominant:continue
            ids=np.flatnonzero(fl==c);vertices=v[np.unique(f[ids])].astype(float);tri=v[f[ids]].astype(float);row=dict(component=c,faces=len(ids),vertices=len(vertices),contradicting_tracks=0,endorsing_tracks=0,contradicting_camera_groups=0,witness_hull_fraction=0.,all_vertices_and_centroids_have_lower_surface=False,witnesses=[])
            # Cheap rejection before a full redundant-coverage proof.
            probes=tri[np.linspace(0,len(tri)-1,min(96,len(tri))).astype(int)].mean(1)
            def lower(p):
                hit=main.intersect([*p[:2],main.nodes[0][1][2]+100],[0,0,-1])
                return hit is not None and p[2]-hit[2]>policy['minimum_lower_gap_m']
            if not all(lower(p) for p in probes):row['retained_reason']='No complete lower-surface alternative';rows.append(row);continue
            row['all_vertices_and_centroids_have_lower_surface']=all(lower(p) for p in itertools.chain(vertices,tri.mean(1)))
            if not row['all_vertices_and_centroids_have_lower_surface']:row['retained_reason']='Incomplete lower coverage';rows.append(row);continue
            surface=Surface(tri);lo,hi=vertices.min(0),vertices.max(0);corners=np.array(list(itertools.product(*zip(lo,hi))));contradict={};endorse=set();hits=[];source_centers={};tested=0
            for name,shot in sorted(rec.shots.items()):
                C=centers[name];R=rotations[name];cp=(corners-C)@R.T
                if np.all(cp[:,2]<=0):continue
                camera=shot.camera;scale=max(camera.width,camera.height)
                if np.all(cp[:,2]>0):
                    pixels=np.array([camera.project(p) for p in cp]);low=pixels.min(0)-4/scale;high=pixels.max(0)+4/scale
                    bound=np.array([camera.width-1,camera.height-1])/2/scale
                    if np.any(high < -bound) or np.any(low>bound):continue
                else:low=np.array([-np.inf,-np.inf]);high=-low
                params=raw['cameras'][raw['shots'][name]['camera']];focal=min(params.get('focal_x',params.get('focal',1)),params.get('focal_y',params.get('focal',1)))*scale
                for pid,obs in tracks.get_shot_observations(name).items():
                    if np.any(obs.point<low) or np.any(obs.point>high):continue
                    point=strong_point(pid)
                    if point is None:continue
                    P=point['P'];error=float(np.linalg.norm(shot.project(P)-obs.point)*scale)
                    if error>policy['maximum_inlier_error_px']:continue
                    direction=R.T@camera.pixel_bearing(obs.point);direction/=np.linalg.norm(direction);hit=surface.intersect(C,direction)
                    if hit is None:continue
                    tested+=1;distance=float(np.linalg.norm(P-C));surface_distance=float(np.linalg.norm(hit-C));angular=math.hypot(point['sigma_px']/focal,np.radians(policy['orientation_margin_deg']));margin=max(policy['minimum_range_margin_m'],policy['range_margin_multiplier']*distance*angular/max(np.sin(point['angle']),1e-8)+policy['pose_margin_m']);delta=distance-surface_distance
                    if delta>margin:
                        pid=str(pid);contradict[point_key(P,pid)]=True;hits.append(hit);source_centers[name]=C
                        row['witnesses'].append(dict(point=pid,shot=name,uv=np.asarray(obs.point).tolist(),hit_local=hit.tolist(),landmark_local=P.tolist(),range_difference_m=delta,margin_m=margin,track_views=point['views'],track_angle_deg=float(np.degrees(point['angle'])),median_reprojection_px=point['median_error_px']))
                    elif abs(delta)<=margin:endorse.add(point_key(P,pid))
            for name,records in sorted(scan_by_shot.items()):
                shot=rec.shots[name];C=centers[name];R=rotations[name]
                for record in records:
                    uv=record['refined_normalized_uv'];direction=R.T@shot.camera.pixel_bearing(uv);direction/=np.linalg.norm(direction);hit=surface.intersect(C,direction)
                    if hit is None:continue
                    xy=np.array(record['world_xyz'][:2])-origin[:2]
                    estimate=scan_xy_range(C,direction,xy,float(record['sigma_xy_m']),policy)
                    if estimate is None:continue
                    distance,margin,cross=estimate;delta=distance-float(np.linalg.norm(hit-C));key='world-cell:'+str(tuple(np.floor(np.array(record['world_xyz'][:2])/2).astype(int)));tested+=1
                    if delta>margin:
                        contradict[key]=True;hits.append(hit);source_centers[name]=C
                        row['witnesses'].append(dict(point=key,shot=name,uv=uv,source='training_scan_xy',match_id=record['match_id'],hit_local=hit.tolist(),world_xy=record['world_xyz'][:2],range_difference_m=delta,margin_m=margin,cross_track_m=cross,scan_altitude_used=False))
                    elif abs(delta)<=margin:endorse.add(key)
            row.update(tested_strong_landmark_rays=tested,contradicting_tracks=len(contradict),endorsing_tracks=len(endorse),contradicting_camera_groups=camera_groups([source_centers[k] for k in sorted(source_centers)],vertices.mean(0),policy['camera_group_angle_deg']),witness_hull_fraction=min(1.,hull_area(hits)/max(hull_area(vertices),1e-8)),evidence_unit='Distinct2m worldXY cells across both sources' if origin is not None else 'Distinct sparse landmark IDs')
            row['eligible_for_veto']=decision(row,policy);rows.append(row);print('component',c,{k:row[k] for k in ['contradicting_tracks','endorsing_tracks','witness_hull_fraction','eligible_for_veto']},flush=True)
        report=dict(inputs=signature,dominant_component=dominant,components=rows,elapsed_seconds=time.time()-started,limits='Sparse tracks are not independent groundtruth. Conservative geometric margins are engineering guards, not calibrated confidence intervals. Unknown retained; only redundant detached components can be vetoed. No main-surface smoothing or edits.');atomic_json(marker,report)
    veto=[r['component'] for r in report['components'] if r.get('eligible_for_veto')]
    if apply:
        keep=~np.isin(fl,veto);selected_faces=np.flatnonzero(keep);selected_vertices=np.unique(f[keep]);remap=np.full(len(v),-1,np.int64);remap[selected_vertices]=np.arange(len(selected_vertices));vf=v[selected_vertices];ff=remap[f[keep]].astype('<u4');dest=root/'visibility-filtered.ply';header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(vf)}\nproperty float32 x\nproperty float32 y\nproperty float32 z\nelement face {len(ff)}\nproperty list uint8 uint32 vertex_indices\nend_header\n';packed=np.empty(len(ff),dtype=np.dtype([('n','u1'),('i','<u4',(3,))]));packed['n']=3;packed['i']=ff
        with dest.open('wb') as stream:stream.write(header.encode());stream.write(vf.tobytes());stream.write(packed.tobytes())
        vv,faces=mesh_arrays(dest)
        if not np.array_equal(vv,v[selected_vertices]) or not np.array_equal(selected_vertices[faces],f[selected_faces]):raise ValueError('Surviving geometry changed')
        np.save(root/'retained-face-indices.npy',selected_faces);np.save(root/'retained-vertex-indices.npy',selected_vertices)
        if identity(mesh)!=signature['mesh']:raise ValueError('Source mesh changed')
        atomic_json(root/'visibility-complete.json',dict(inputs=signature,removed_components=veto,removed_faces=int((~keep).sum()),output=identity(dest),surviving_geometry_bit_identical=True,source_mesh_unchanged=True))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--apply',action='store_true');a=p.parse_args();run(json.loads(a.spec.read_text()),a.output,a.apply)
if __name__=='__main__':main()
