"""Native global Brown bundle adjustment with explicit observation partitions.

No fixed historical geometry: every registered pose/landmark is variable except
one pose and one scalar baseline gauge. Telemetry is an uncertain robust prior.
"""
from __future__ import annotations
import hashlib
import numpy as np
import cv2
from opensfm import pybundle, pygeometry


def observation_partition(name, feature_id, extractor_hash):
    key = f'{name}|{int(feature_id)}|{extractor_hash}'.encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % 10
    return 'screen' if bucket == 0 else 'audit' if bucket == 1 else 'fit'


def parameters(camera):
    return {kind.name: float(value) for kind, value in camera.get_parameters_map().items()}


def camera_valid(camera, seed, mission):
    """Whole raw-image Brown forward Jacobian and inverse roundtrip gates."""
    p, q = parameters(camera), parameters(seed)
    bounds = mission['calibration']
    ratio = p['focal'] / q['focal']
    lo, hi = bounds['focal_ratio_bounds_from_seed']
    reasons = []
    if not lo < ratio < hi: reasons.append('focal_bound')
    limit = bounds['principal_point_max_shift_fraction_of_max_image_dimension']
    if max(abs(p['cx']-q['cx']), abs(p['cy']-q['cy'])) >= limit: reasons.append('principal_point_bound')
    s = max(camera.width, camera.height)
    raw = np.array([(x, y) for y in np.linspace(0, camera.height-1, 25) for x in np.linspace(0, camera.width-1, 41)])
    norm = (raw-np.array([(camera.width-1)/2, (camera.height-1)/2]))/s
    rays = camera.pixel_bearing_many(norm)
    xy = rays[:, :2]/rays[:, 2:]
    # Derivative of the distortion plane in undistorted camera coordinates.
    def forward(z):
        xyz = np.column_stack([z, np.ones(len(z))])
        return camera.project_many(xyz)
    eps = 1e-6
    dx = (forward(xy+[eps,0])-forward(xy-[eps,0]))/(2*eps)
    dy = (forward(xy+[0,eps])-forward(xy-[0,eps]))/(2*eps)
    det = dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]
    error = np.linalg.norm(forward(xy)-norm,axis=1)*s
    if not np.all(np.isfinite(rays)) or np.any(rays[:,2]<=0): reasons.append('invalid_ray')
    if not np.all(np.isfinite(det)) or np.min(det)<=0: reasons.append('folded_brown_map')
    if not np.all(np.isfinite(error)) or np.max(error)>.05: reasons.append('inverse_roundtrip')
    return {'valid':not reasons,'reasons':reasons,'focal_ratio':ratio if np.isfinite(ratio) else None,
            'min_forward_jacobian_determinant':float(np.min(det[np.isfinite(det)])) if np.any(np.isfinite(det)) else None,
            'max_raw_pixel_roundtrip':float(np.max(error[np.isfinite(error)])) if np.any(np.isfinite(error)) else None,'samples':len(raw)}


def fixed_tiles(rec, edge_m=20.):
    return {tid:tuple(np.floor(np.asarray(point.coordinates)[:2]/edge_m).astype(int).tolist()) for tid,point in rec.points.items()}


def screen_tile_regressions(before,after,minimum_count=30):
    failed=[]
    for key,old in before.items():
        old=old['screen'];new=after.get(key,{}).get('screen',{})
        if old['count']<minimum_count or old['median_raw_px'] is None:continue
        if new.get('median_raw_px') is None or new.get('count',0)<old['count'] or new['median_raw_px']>max(old['median_raw_px']*1.1,old['median_raw_px']+.25):failed.append(key)
    return failed


def evaluate(rec, full_tracks, extractor_hash, tiles=None):
    errors = {'fit':[], 'screen':[], 'audit':[]}
    by_shot = {};tile_errors={}
    tiles=fixed_tiles(rec) if tiles is None else tiles
    behind = 0
    for name,shot in rec.shots.items():
        obs = full_tracks.get_shot_observations(name)
        ids = [tid for tid in obs if tid in rec.points]
        if not ids: continue
        xyz = np.array([rec.points[tid].coordinates for tid in ids])
        uv = np.array([obs[tid].point for tid in ids])
        camera_xyz = shot.pose.transform_many(xyz)
        projected = shot.project_many(xyz)
        residual = np.linalg.norm(projected-uv,axis=1)*max(shot.camera.width,shot.camera.height)
        behind += int(np.count_nonzero(camera_xyz[:,2]<=0))
        group = {'fit':[],'screen':[],'audit':[]}
        for tid,error in zip(ids,residual):
            part=observation_partition(name,obs[tid].id,extractor_hash)
            error=float(error) if np.isfinite(error) else 1e12
            errors[part].append(error);group[part].append(error)
            if tid in tiles:
                tile=','.join(map(str,tiles[tid]))
                if tile not in tile_errors:tile_errors[tile]={'fit':[],'screen':[],'audit':[]}
                tile_errors[tile][part].append(error)
        by_shot[name]={part:summary(values) for part,values in group.items()}
    return {'partitions':{p:summary(v) for p,v in errors.items()},'by_shot':by_shot,
            'by_tile':{key:{part:summary(values) for part,values in parts.items()} for key,parts in tile_errors.items()},
            'tile_policy':{'edge_m':20.,'coordinate_frame':'native_metric_ENU_XY','membership_key':'stable_track_ID','membership':'caller-frozen pre-calibration XY when supplied; current snapshot otherwise'},
            'behind_camera_observations':behind,'shots':len(rec.shots),'points':len(rec.points),
            'partition_population':'All supplied candidate observations on reconstructed landmarks; original FIT includes native-rejected links and is not the global-BA objective population.',
            'solver_population':'Preserved native-active observation graph; see checkpoint observation_graph counts and hashes.',
            'claim':'Conditional on descriptor/pair verification. Screen/audit observations excluded before triangulation, resection and bundle; final all-observation refit has no untouched audit.'}


def summary(values):
    a=np.asarray(values)
    return {'count':len(a),'median_raw_px':float(np.median(a)) if len(a) else None,
            'p90_raw_px':float(np.percentile(a,90)) if len(a) else None,
            'inliers_5px':int(np.count_nonzero(a<5))}


def global_bundle(rec, tracks, seed, active_names, threads=16, priors=None, iterations=60, gauge_origin=None):
    """Optimize a whole connected reconstruction via native Ceres sparse Schur."""
    graph=active_tracks(rec)
    if graph.num_tracks()==0:raise ValueError('Global BA requires an explicit native accepted observation graph; reconstruction JSON alone is insufficient')
    if graph.num_tracks()!=len(rec.points):raise ValueError('Accepted observation graph must cover every optimized landmark; refusing an incomplete or stale membership graph')
    ba=pybundle.BundleAdjuster()
    ba.set_robust_telemetry_priors(True)
    cameras=dict(rec.cameras)
    for cid,camera in cameras.items():
        ba.add_camera(cid,camera,seed,False)
        active=[i for i,kind in enumerate(camera.get_parameters_types()) if kind.name in active_names]
        ba.set_camera_parameters_to_optimize(cid,active)
    ba.add_rig_camera('identity',pygeometry.Pose(),pygeometry.Pose(),True)
    names=sorted(rec.shots)
    for name in names:
        shot=rec.shots[name]
        ba.add_rig_instance(name,shot.pose,{name:shot.camera.id},{name:'identity'},False)
        if priors and name in priors:
            prior=priors[name]
            ba.add_rig_instance_position_prior(name,np.asarray(prior['center']),np.asarray(prior['sigma']), 'telemetry')
            if 'rotation' in prior:
                ba.add_rotation_prior(name,np.asarray(prior['rotation']),float(prior.get('rotation_sigma',np.radians(5))))
    for tid,point in rec.points.items(): ba.add_point(tid,point.coordinates,False)
    nobs=0
    for name in names:
        for tid,obs in graph.get_shot_observations(name).items():
            if tid in rec.points:
                ba.add_point_projection_observation(name,tid,obs.point,1./max(rec.shots[name].camera.width,rec.shots[name].camera.height));nobs+=1
    if gauge_origin is not None and gauge_origin not in rec.shots:
        raise ValueError('Requested gauge origin is not a reconstructed shot')
    origin=gauge_origin if gauge_origin is not None else names[0]
    if len(names)>1:
        center=rec.shots[origin].pose.get_origin()
        scale=max(names[1:],key=lambda n:np.linalg.norm(rec.shots[n].pose.get_origin()-center))
        ba.set_gauge_fix_shots(origin,scale)
    else: raise ValueError('At least two registered shots required for global gauge')
    ba.set_internal_parameters_prior_sd(.1,.1,.1,.1,.03,.03,.1,.1)
    ba.set_point_projection_loss_function('SoftLOneLoss',2.)
    ba.set_linear_solver_type('SPARSE_SCHUR');ba.set_num_threads(threads)
    ba.set_max_num_iterations(iterations);ba.set_compute_reprojection_errors(False)
    ba.run()
    old_centers={name:rec.shots[name].pose.get_origin().copy() for name in names}
    for cid,camera in cameras.items():
        for kind,value in ba.get_camera(cid).get_parameters_map().items():camera.set_parameter_value(kind,value)
    # Monocular input is flattened by worker before this function; each rig instance
    # has one shot and an identity rig camera. Updating the instance is authoritative.
    for name in names:
        pose=ba.get_rig_instance_pose(name)
        shot=rec.shots[name]
        instance=rec.rig_instances[shot.rig_instance_id]
        instance.pose=pose
    for tid,point in rec.points.items():point.coordinates=ba.get_point(tid).p
    shifts=[float(np.linalg.norm(rec.shots[n].pose.get_origin()-old_centers[n])) for n in names]
    return {'brief_report':ba.brief_report(),'full_report':ba.full_report(), 'active_camera_parameters':list(active_names),
            'observation_membership':'preserved_native_active_graph','candidate_observations_ignored':True,'variable_shots':len(names)-1,'variable_points':len(rec.points),'observations':nobs,
            'gauge':{'origin_shot':origin,'scale_shot':scale,'type':'one_pose_and_one_baseline_scalar'},
            'camera_shift_max_m':max(shifts),'camera_shift_median_m':float(np.median(shifts)),
            'camera_parameters':{cid:parameters(c) for cid,c in cameras.items()},
            'telemetry_prior_policy':'Cauchy(3), >=3m horizontal, vertical omitted by 1e6m sigma when datum unresolved; attitude >=5deg'}


def active_tracks(rec, *, capture_native=False):
    """Accepted observation graph, independent of lossy reconstruction JSON."""
    if capture_native or not hasattr(rec,'_region_active_tracks'):
        rec._region_active_tracks=rec.map.to_tracks_manager()
    return rec._region_active_tracks


def filter_rejected(tracks,rejected):
    """Keep all candidate tracks, including unregistered/future bridge tracks."""
    from opensfm import pymap
    result=pymap.TracksManager()
    for name in tracks.get_shot_ids():
        banned=rejected.get(name,set())
        for tid,obs in tracks.get_shot_observations(name).items():
            if int(obs.id) not in banned:result.add_observation(name,tid,obs)
    return result


def extend_native_rejections(rec,candidates,rejected):
    """Only classify links to existing native landmarks in registered shots.

    Absent/new geometry and unregistered views stay eligible for later growth.
    """
    graph=active_tracks(rec)
    for name in rec.shots:
        accepted=graph.get_shot_observations(name)
        for tid,obs in candidates.get_shot_observations(name).items():
            if tid in rec.points and (tid not in accepted or accepted[tid].id!=obs.id):
                rejected.setdefault(name,set()).add(int(obs.id))
    return rejected
