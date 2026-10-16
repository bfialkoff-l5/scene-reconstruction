"""Cold native sparse SfM and whole-model shared Brown refinement.

All engine state is checkpoint-local. Raw-frame names and feature IDs define
stable partitions; no historical experiment or reconstruction is an input.
"""
from __future__ import annotations
import copy,hashlib,json,logging,os,shutil,time
from pathlib import Path
import cv2
import numpy as np
import yaml
from pyproj import Transformer
from opensfm import dataset,geo,io,matching,pymap,pygeometry,reconstruction,tracking
from opensfm.actions import detect_features,create_tracks
from opensfm.align import apply_similarity
from .schema import atomic_json,fingerprint
from .native_ba import observation_partition,global_bundle,evaluate,camera_valid,parameters,fixed_tiles,screen_tile_regressions,active_tracks,filter_rejected,extend_native_rejections
from .georeference import metric_alignment,georeference_sanity,_rotation_mean,_targets,enu_to_grid_rotation

logger=logging.getLogger(__name__)
CAMERA_ID='region-shared-brown'


def _flat(rec):
    obj=io.reconstruction_to_json(rec)
    for key in ('rig_instances','rig_cameras','biases'):obj.pop(key,None)
    result=io.reconstruction_from_json(obj)
    result._region_active_tracks=active_tracks(rec)
    return result


def _camera(row):
    c=row['camera'];K=np.asarray(c['K']);D=np.asarray(c['D']).reshape(-1)
    w,h=int(c['width']),int(c['height']);s=max(w,h)
    if len(D)!=5:raise ValueError('Region Brown model requires five lab distortion coefficients')
    camera=pygeometry.Camera.create_brown(float(K[0,0]/s),float(K[1,1]/K[0,0]),
        (K[:2,2]-[(w-1)/2,(h-1)/2])/s,D[[0,1,4,2,3]])
    camera.id=CAMERA_ID;camera.width=w;camera.height=h
    return camera


def _pairs(value):
    if isinstance(value,dict):value=value['pairs']
    return [tuple(pair) for pair in value]


def _world(run,rows,mission):
    selected=json.loads((run/'selection.json').read_text()) if (run/'selection.json').exists() else {}
    world=selected.get('world',{})
    origin=world.get('origin_utm')
    if origin is None:origin=np.median(np.asarray([r['center_utm'] for r in rows]),axis=0).tolist()
    return {'origin_utm':[float(x) for x in origin], 'crs':mission['projected_crs'],
            'height_datum':'telemetry_unverified; no SCAN or reference height fitting'}


def _prepare(path,rows,mission,world,previous=None):
    path.mkdir(parents=True,exist_ok=True);images=path/'images';images.mkdir(exist_ok=True)
    for row in rows:
        source=Path(row['image_path']).resolve()
        if not source.is_file():raise FileNotFoundError(source)
        dest=images/row['name']
        if not dest.exists():dest.symlink_to(source)
    config={'feature_type':'DSPSIFT','feature_process_size':2048,'feature_min_frames':8000,
        'matcher_type':'FLANN','flann_checks':64,'lowes_ratio':.8,'symmetric_matching':True,
        'processes':mission.get('execution',{}).get('threads',16),'read_processes':2,
        'optimize_camera_parameters':False,'bundle_use_gps':False,'use_altitude_tag':True,
        'bundle_use_rotation_prior':False,'bundle_compensate_gps_bias':False,
        'align_method':'naive','reconstruction_algorithm':'incremental',
        'triangulation_min_ray_angle':1.,'resection_min_inliers':35,'resection_threshold':.004,
        'bundle_outlier_filtering_type':'FIXED','bundle_outlier_fixed_threshold':.006,
        'save_partial_reconstructions':False,'bundle_max_iterations':50}
    (path/'config.yaml').write_text(yaml.safe_dump(config))
    data=dataset.DataSet(str(path))
    camera=_camera(rows[0])
    for row in rows:
        other=_camera(row)
        if not np.allclose(other.get_parameters_values(),camera.get_parameters_values(),rtol=0,atol=1e-9):
            raise ValueError('One shared physical camera requires consistent raw lab calibration across flights')
        if (other.width,other.height)!=(camera.width,camera.height):raise ValueError('Mixed raw image sizes unsupported')
    data.save_camera_models({CAMERA_ID:camera})
    inverse=Transformer.from_crs(world['crs'],'EPSG:4326',always_xy=True)
    ox,oy,oz=world['origin_utm'];lon,lat=inverse.transform(ox,oy)
    reference=geo.TopocentricConverter(lat,lon,oz);data.save_reference(reference)
    for row in rows:
        x,y,z=row['center_utm'];longitude,latitude=inverse.transform(x,y)
        data.save_exif(row['name'],{'camera':CAMERA_ID,'width':camera.width,'height':camera.height,
            'orientation':1,'capture_time':float(row.get('timestamp',row.get('time_s',0))),
            'gps':{'latitude':latitude,'longitude':longitude,'altitude':float(z),'dop':10.},
            'make':'region','model':mission.get('physical_camera_group','shared')})
    if previous:
        for directory in ('features','matches','reports'):
            source=Path(previous)/directory;target=path/directory
            if source.exists():shutil.copytree(source,target,dirs_exist_ok=True,copy_function=shutil.copy2)
    extractor=fingerprint({k:data.config[k] for k in ('feature_type','feature_root','feature_process_size','feature_min_frames','sift_peak_threshold','sift_edge_threshold')})
    atomic_json(path/'extractor.json',{'hash':extractor,'parameters':{k:data.config[k] for k in ('feature_type','feature_process_size','feature_min_frames')}})
    return data,camera,extractor


def _fit_tracks(full,extractor):
    fit=pymap.TracksManager();counts={'fit':0,'screen':0,'audit':0}
    h=hashlib.sha256()
    # Apply observation masks before any native resection or triangulation.
    for tid in sorted(full.get_track_ids()):
        observations=full.get_track_observations(tid)
        selected=[]
        for name,obs in sorted(observations.items()):
            part=observation_partition(name,obs.id,extractor);counts[part]+=1
            h.update(f'{name}|{obs.id}|{part}\n'.encode())
            if part=='fit':selected.append((name,obs))
        if len(selected)>=2:
            for name,obs in selected:fit.add_observation(name,tid,obs)
    return fit,{'population_counts':counts,'partition_sha256':h.hexdigest(),'key':'shot_name|feature_id|extractor_hash','fit_fraction':.8,'screen_fraction':.1,'audit_fraction':.1}


def _match_tracks(data,pairs,extractor):
    detect_features.run_dataset(data)
    exifs={name:data.load_exif(name) for name in data.images()}
    # Preserve old matches when extending; run only absent explicit pairs.
    cached={}
    for name in data.images():
        try:
            for neighbor,m in data.load_matches(name).items():cached[(name,neighbor)]=m
        except (IOError,FileNotFoundError):pass
    pending=[(a,b) for a,b in pairs if (a,b) not in cached and (b,a) not in cached]
    found=matching.match_images_with_pairs(data,{},exifs,pending) if pending else {}
    for key,value in found.items():cached[key]=value
    if pending:matching.save_matches(data,data.images(),cached)
    matching.clear_cache()
    create_tracks.run_dataset(data)
    full=data.load_tracks_manager();data.save_tracks_manager(full,'tracks-all.csv')
    fit,split=_fit_tracks(full,extractor);data.save_tracks_manager(fit)
    atomic_json(Path(data.data_path)/'observation-partitions.json',split)
    return full,fit,split


def _native_to_export(reference,world,rec):
    """Record a region-local conformal approximation of ENU→UTM.

    UTM is not a single rigid map over an ellipsoid. A least-squares similarity
    preserves camera geometry exactly; its geodetic approximation error is saved.
    """
    project=Transformer.from_crs('EPSG:4326',world['crs'],always_xy=True)
    origin=np.asarray(world['origin_utm'])
    centers=np.array([shot.pose.get_origin() for shot in rec.shots.values()])
    middle=np.median(centers,axis=0)
    radius=max(float(np.ptp(centers,axis=0).max())/2,100.)
    samples=middle+np.array([[x,y,z] for x in (-radius,0,radius) for y in (-radius,0,radius) for z in (-100,0,100)])
    targets=[]
    for xyz in samples:
        lat,lon,alt=reference.to_lla(*xyz);east,north=project.transform(lon,lat)
        targets.append([east-origin[0],north-origin[1],alt-origin[2]])
    targets=np.asarray(targets);xm=samples.mean(0);ym=targets.mean(0)
    U,S,Vt=np.linalg.svd((targets-ym).T@(samples-xm));sign=np.eye(3);sign[-1,-1]=np.linalg.det(U@Vt)
    rotation=U@sign@Vt;scale=float(np.sum(S*np.diag(sign))/np.sum((samples-xm)**2));translation=ym-scale*rotation@xm
    residual=np.linalg.norm((scale*(rotation@samples.T)).T+translation-targets,axis=1)
    return {'scale':scale,'rotation':rotation.tolist(),'translation':translation.tolist(),
            'equation':'export_local = scale * rotation @ native_ENU + translation',
            'geodetic_similarity_max_error_m':float(max(residual)),
            'geodetic_similarity_median_error_m':float(np.median(residual)), 'test_samples':len(samples)}


def _priors(rows,data,world,transform,mission):
    inverse=Transformer.from_crs(world['crs'],'EPSG:4326',always_xy=True)
    reference=data.load_reference();A=np.asarray(transform['rotation'])
    priors={}
    for row in rows:
        x,y,z=row['center_utm'];lon,lat=inverse.transform(x,y)
        center=np.asarray(reference.to_topocentric(lat,lon,z))
        rotation=cv2.Rodrigues(np.asarray(row['rotation_prior'],dtype=float))[0]@A
        horizontal=max(3.,float(mission['telemetry']['horizontal_sigma_floor_m']))
        attitude=max(5.,float(mission['telemetry']['attitude_sigma_floor_deg']))
        priors[row['name']]={'center':center,'sigma':[horizontal,horizontal,1e6],
            'rotation':rotation,'rotation_sigma':np.radians(attitude)}
    return priors


def _clone(rec):return _flat(rec)


def _calibrate(data,rec,full,fit,extractor,seed,rows,mission,world,path):
    active_tracks(rec,capture_native=True)
    rec=_flat(rec)
    transform=_native_to_export(data.load_reference(),world,rec)
    priors=_priors(rows,data,world,transform,mission)
    tiles=fixed_tiles(rec)
    tile_ids=sorted(tiles)
    np.savez_compressed(path/'calibration-tile-membership.npz',track_ids=np.asarray(tile_ids),tile_ij=np.asarray([tiles[tid] for tid in tile_ids],dtype=np.int64),edge_m=20.)
    initial_eval=evaluate(rec,full,extractor,tiles=tiles)
    records=[{'stage':'initial_fixed_lab_camera','evaluation':initial_eval,'accepted':True}]
    before=initial_eval
    releases=[('pose_and_geometry',[]),('focal',['focal']),('principal_point_and_k1_k2',['focal','cx','cy','k1','k2']),
              ('p1_p2_k3_only_if_validated',['focal','cx','cy','k1','k2','p1','p2','k3'])]
    for label,active in releases:
        candidate=_clone(rec)
        report=global_bundle(candidate,fit,seed,active,threads=mission.get('execution',{}).get('threads',16),priors=priors)
        validation=evaluate(candidate,full,extractor,tiles=tiles)
        physical=camera_valid(next(iter(candidate.cameras.values())),seed,mission)
        previous=before['partitions']['screen'];current=validation['partitions']['screen']
        reasons=[]
        if not physical['valid']:reasons.extend(physical['reasons'])
        if validation['behind_camera_observations']>before['behind_camera_observations']:reasons.append('new_behind_camera_observations')
        if not current['count'] or current['count']<previous['count']:reasons.append('screen_population_loss')
        if current['median_raw_px'] is not None and previous['median_raw_px'] is not None:
            median_gain=1-current['median_raw_px']/max(previous['median_raw_px'],1e-12)
            p90_gain=1-current['p90_raw_px']/max(previous['p90_raw_px'],1e-12)
            if median_gain < 0 or p90_gain < 0:reasons.append('screen_regression')
            if active and median_gain<mission['validation']['calibration_release_min_screen_median_gain_fraction'] and p90_gain<mission['validation']['calibration_release_min_screen_p90_gain_fraction']:reasons.append('insufficient_screen_gain')
        else:reasons.append('no_screen_measurements')
        tile_failures=screen_tile_regressions(before['by_tile'],validation['by_tile'],mission['validation']['minimum_observations_per_tile_quality_guard'])
        if tile_failures:reasons.append('spatial_tile_quality_regression')
        # Preserve the per-shot guard as well as fixed spatial membership.
        for name,old in before['by_shot'].items():
            old=old['screen'];new=validation['by_shot'].get(name,{}).get('screen',{})
            if old['count']>=mission['validation']['minimum_observations_per_tile_quality_guard'] and old['median_raw_px'] is not None:
                if new.get('median_raw_px',1e12)>max(old['median_raw_px']*1.1,old['median_raw_px']+.25):reasons.append('per_shot_quality_regression');break
        accepted=not reasons
        records.append({'stage':label,'accepted':accepted,'reasons':reasons,'bundle':report,'physical':physical,'evaluation':validation,'regressing_screen_tiles':tile_failures})
        data.save_reconstruction([candidate],f'candidate-{label}.json',minify=True)
        if accepted:rec=candidate;before=validation
    atomic_json(path/'calibration-stages.json',{'stages':records,'audit_used_for_selection':False,'shared_camera':True,'tile_membership_path':str(path/'calibration-tile-membership.npz'),'tile_edge_m':20.,'tile_membership_sha256':hashlib.sha256((path/'calibration-tile-membership.npz').read_bytes()).hexdigest()})
    return rec,records


def _save_checkpoint(run,path,data,rec,full,fit,extractor,rows,mission,world,split,report,stages):
    edge_state=_save_edge_state(path,data,rec,_load_rejected(path/'rejected-edges.tsv'),extractor)
    data.save_reconstruction([rec],minify=True)
    transform=_native_to_export(data.load_reference(),world,rec)
    exported=_clone(rec);apply_similarity(exported,transform['scale'],np.asarray(transform['rotation']),np.asarray(transform['translation']))
    obj=io.reconstruction_to_json(exported)
    for key in ('rig_cameras','rig_instances','biases'):obj.pop(key,None)
    # This is a local metric frame, not native ENU; do not advertise native reference_lla.
    obj.pop('reference_lla',None)
    atomic_json(path/'reconstruction.json',[obj])
    world={**world,'native_reference_lla':{'latitude':data.load_reference().lat,'longitude':data.load_reference().lon,'altitude':data.load_reference().alt},'native_to_export':transform}
    atomic_json(path/'world.json',world)
    tile_path=path/'calibration-tile-membership.npz'
    frozen_tiles=None
    if tile_path.exists():
        with np.load(tile_path,allow_pickle=False) as tile_data:
            frozen_tiles={str(tid):tuple(map(int,ij)) for tid,ij in zip(tile_data['track_ids'],tile_data['tile_ij'])}
    metrics=evaluate(rec,full,extractor,tiles=frozen_tiles)
    if frozen_tiles is not None:
        metrics['tile_membership_path']=str(tile_path)
        metrics['tile_membership_sha256']=hashlib.sha256(tile_path.read_bytes()).hexdigest()
    georef=georeference_sanity(rec,rows,data.load_reference(),world,mission)
    if not georef['valid']:raise RuntimeError('Checkpoint is not in a plausible metric world gauge: '+','.join(georef['reasons']))
    atomic_json(path/'georeference-sanity.json',georef)
    metrics['georeference']=georef
    metrics.update({'selected_images':len(rows),'registered_images':len(rec.shots),'components':report.get('components',1),
        'shared_camera':parameters(next(iter(rec.cameras.values()))),'split':split,'native_report':report,
        'calibration_accepted_stages':[s['stage'] for s in stages if s['accepted']],
        'all_observation_refit':False,'height_datum':'unverified_telemetry; no reference or SCAN fitting'})
    accepted=[r for r in rows if r['name'] in rec.shots];rejected=[r for r in rows if r['name'] not in rec.shots]
    atomic_json(path/'metrics.json',metrics);atomic_json(path/'rows.json',rows)
    # Full tracks retain held observations for conditional evaluation, while fitting
    # always consumes dataset/tracks.csv. Products use all matched tracks for views.
    result={'checkpoint_dir':str(path),'dataset_path':str(data.data_path),'reconstruction_path':str(path/'reconstruction.json'),
        'tracks_path':str(Path(data.data_path)/'tracks-all.csv'),'fit_tracks_path':str(Path(data.data_path)/'tracks.csv'),'active_tracks_path':edge_state['active_tracks_path'],'observation_graph':edge_state,
        'world_frame':world,'metrics':metrics,'all_rows':rows,'accepted_rows':accepted,'rejected_rows':rejected}
    result['required_outputs']=[str(path/'reconstruction.json'),str(path/'world.json'),str(path/'metrics.json'),str(path/'georeference-sanity.json'),str(Path(data.data_path)/'reconstruction.json'),result['tracks_path'],result['fit_tracks_path']]
    for extra in (path/'calibration-stages.json',tile_path,Path(edge_state['active_tracks_path']),Path(edge_state['rejected_edges_path']),path/'observation-graph.json'):
        if extra.exists():result['required_outputs'].append(str(extra))
    cache_import=Path(data.data_path)/'matching-cache-import.json'
    if cache_import.exists():
        cache_provenance=json.loads(cache_import.read_text())
        result['matching_cache']=cache_provenance
        result['required_outputs'].extend(cache_provenance.get('required_outputs',[str(cache_import)]))
    atomic_json(path/'checkpoint.json',result)
    return result


def run_sparse(run:Path,rows:list,mission:dict,checkpoint:str='initial',matching_cache_run=None)->dict:
    run=Path(run);path=run/'sparse'/checkpoint;path.mkdir(parents=True,exist_ok=True)
    if (path/'checkpoint.json').exists():return json.loads((path/'checkpoint.json').read_text())
    world=_world(run,rows,mission);data,seed,extractor=_prepare(path/'dataset',rows,mission,world)
    pairs=_pairs(json.loads((run/'pairs.json').read_text()))
    from .cache import reuse_raw_matches
    cache=reuse_raw_matches(run,data,rows,pairs,donor_run=matching_cache_run)
    full,fit,split=_match_tracks(data,pairs,extractor)
    logging.basicConfig(level=logging.INFO)
    report,recs=_cold_native(data,fit,rows,mission,world,path)
    report['components']=len(recs)
    if not recs:raise RuntimeError('Cold native sparse SfM did not reconstruct any connected component')
    data.save_reconstruction(recs,'components-before-global.json',minify=True)
    rec=max(recs,key=lambda r:len(r.shots))
    report['metric_alignment']=metric_alignment(rec,rows,data.load_reference(),world,mission)
    atomic_json(path/'metric-alignment.json',report['metric_alignment'])
    if not report['metric_alignment']['valid']:raise RuntimeError('Metric alignment rejected native scene: '+','.join(report['metric_alignment']['reasons']))
    # Disconnected components are explicitly reported, never silently merged by GPS.
    native_graph=active_tracks(rec,capture_native=True)
    rejected=extend_native_rejections(rec,fit,{})
    _save_edge_state(path,data,rec,rejected,extractor)
    rec,stages=_calibrate(data,rec,full,fit,extractor,seed,rows,mission,world,path)
    return _save_checkpoint(run,path,data,rec,full,fit,extractor,rows,mission,world,split,report,stages)


def run_growth(run,checkpoint,oldrows,batch,mission,round_index):
    run=Path(run);path=run/'sparse'/f'growth-{round_index}';path.mkdir(parents=True,exist_ok=True)
    if (path/'checkpoint.json').exists():return json.loads((path/'checkpoint.json').read_text())
    byname={r['name']:r for r in checkpoint.get('all_rows',oldrows)}
    for row in batch.get('rows',[]):byname[row['name']]=row
    rows=list(byname.values());world=checkpoint['world_frame']
    olddata=dataset.DataSet(checkpoint['dataset_path']);oldrec=olddata.load_reconstruction()[0]
    oldfull=olddata.load_tracks_manager('tracks-all.csv')
    oldactive=_load_active(checkpoint,olddata)
    rejected=_load_rejected(Path(checkpoint['observation_graph']['rejected_edges_path']))
    data,seed,extractor=_prepare(path/'dataset',rows,mission,world,previous=olddata.data_path)
    # New-pair geometric verification uses the accepted camera; immutable raw
    # lab calibration remains `seed` for bounds and BA priors. Feature IDs do not change.
    data.save_camera_models({CAMERA_ID:oldrec.cameras[CAMERA_ID]})
    atomic_json(path/'matching-camera.json',{'model':io.camera_to_json(oldrec.cameras[CAMERA_ID]),
        'source_checkpoint':checkpoint['checkpoint_dir'],'cached_previous_matches_retained':True})
    pairs=_pairs(batch['pairs']);full,fit,split=_match_tracks(data,pairs,extractor)
    fit=filter_rejected(fit,rejected);data.save_tracks_manager(fit)
    # Stable observation keys map changing native track IDs after graph growth.
    lookup={}
    for tid in fit.get_track_ids():
        for name,obs in fit.get_track_observations(tid).items():lookup[(name,obs.id)]=tid
    obj=io.reconstruction_to_json(oldrec)
    obj['points']={}
    for key in ('rig_instances','rig_cameras','biases'):obj.pop(key,None)
    rec=io.reconstruction_from_json(obj)
    proposed={};collisions={};ambiguous=0;old_point_targets=set()
    for oldid,point in oldrec.points.items():
        votes={}
        for name,obs in oldactive.get_track_observations(oldid).items():
            tid=lookup.get((name,obs.id))
            if tid is not None:votes[tid]=votes.get(tid,0)+1
        old_point_targets.update(votes)
        # A split old track or merge of two old landmarks is quarantined rather
        # than silently borrowing either 3D coordinate for the changed graph.
        if len(votes)!=1:
            ambiguous+=bool(votes);continue
        tid=next(iter(votes))
        if votes[tid]<2:continue
        proposed[oldid]=tid;collisions[tid]=collisions.get(tid,0)+1
    retained=0
    for oldid,tid in proposed.items():
        if collisions[tid]!=1:continue
        point=oldrec.points[oldid];retained+=1
        new=rec.create_point(tid,point.coordinates);new.color=point.color
        for name,oldobs in oldactive.get_track_observations(oldid).items():
            if name in rec.shots and lookup.get((name,oldobs.id))==tid:
                reconstruction.add_observation_to_reconstruction(fit,rec,name,tid)
    atomic_json(path/'track-remap.json',{'old_landmarks':len(oldrec.points),'retained_unique':retained,
        'ambiguous_old_splits':ambiguous,'merged_track_targets_quarantined':sum(n>1 for n in collisions.values()),
        'key':'shot_name+feature_id','minimum_observation_votes':2})
    reconstruction.triangulate_shot_features(fit,rec,set(rec.shots),data.config)
    rec,report=_grow_bounded(data,rec,full,fit,extractor,mission,max_accept=min(int(batch.get('max_accept',mission['refinement']['max_new_images_per_round'])),mission['refinement']['max_new_images_per_round']))
    report['components']=1
    active_tracks(rec,capture_native=True);extend_native_rejections(rec,fit,rejected)
    _save_edge_state(path,data,rec,rejected,extractor)
    rec,stages=_calibrate(data,rec,full,fit,extractor,seed,rows,mission,world,path)
    result=_save_checkpoint(run,path,data,rec,full,fit,extractor,rows,mission,world,split,report,stages)
    result['newly_registered_images']=sorted(set(rec.shots)-set(oldrec.shots))
    result['metrics']['new_bridge_high_confidence_points']=_bridge_points(rec,active_tracks(rec),rows,old_point_targets,set(result['newly_registered_images']),mission)
    result['metrics']['bridge_point_definition']='Previously untriangulated track, >=3 registered FIT views including newly accepted temporal bridge, every FIT reprojection<=3px, positive depth, >=minimum triangulation angle. Excludes every mapped old-landmark track; sparse support only.'
    atomic_json(path/'metrics.json',result['metrics'])
    atomic_json(path/'checkpoint.json',result)
    return result


def final_refit(run,checkpoint,rows,mission):
    """All partitions become eligible, with fixed native inlier handling."""
    run=Path(run);path=run/'sparse'/'final-all-observation';path.mkdir(parents=True,exist_ok=True)
    if (path/'checkpoint.json').exists():return json.loads((path/'checkpoint.json').read_text())
    old=dataset.DataSet(checkpoint['dataset_path']);world=checkpoint['world_frame']
    data,seed,extractor=_prepare(path/'dataset',rows,mission,world,previous=old.data_path)
    full=old.load_tracks_manager('tracks-all.csv');data.save_tracks_manager(full,'tracks-all.csv')
    rejected=_load_rejected(Path(checkpoint['observation_graph']['rejected_edges_path']))
    rec=old.load_reconstruction()[0];_restore_active(rec,_load_active(checkpoint,old))
    candidates=filter_rejected(full,rejected)
    threshold=float(data.config['bundle_outlier_fixed_threshold'])*max(seed.width,seed.height)
    admitted,held_rejected=_admit_final_observations(rec,candidates,extractor,threshold,rejected)
    reconstruction.triangulate_shot_features(candidates,rec,set(rec.shots),data.config)
    active_tracks(rec,capture_native=True)
    removed_before=_prune_active(rec,threshold,rejected)
    extend_native_rejections(rec,candidates,rejected)
    transform=_native_to_export(data.load_reference(),world,rec)
    report=global_bundle(rec,active_tracks(rec),seed,[],threads=mission['execution']['threads'],priors=_priors(rows,data,world,transform,mission))
    removed_after=_prune_active(rec,threshold,rejected)
    cleanup=None
    if removed_after:
        cleanup=global_bundle(rec,active_tracks(rec),seed,[],threads=mission['execution']['threads'],priors=_priors(rows,data,world,transform,mission))
        _prune_active(rec,threshold,rejected)
    physical=camera_valid(next(iter(rec.cameras.values())),seed,mission)
    if not physical['valid']:raise RuntimeError('Final fixed-camera refit camera failed physical validation')
    report.update(final_held_observations_admitted=admitted,final_held_observations_rejected=held_rejected,
        active_outliers_removed_before=removed_before,active_outliers_removed_after=removed_after,
        cleanup_bundle=cleanup,outlier_threshold_raw_px=threshold)
    _save_edge_state(path,data,rec,rejected,extractor)
    data.save_tracks_manager(active_tracks(rec))
    result=_save_checkpoint(run,path,data,rec,full,active_tracks(rec),extractor,rows,mission,world,
        {'final_all_observation_refit':True,'untouched_audit_claim':False},report,[])
    fitted=evaluate(rec,active_tracks(rec),extractor)
    raw_partitions=result['metrics']['partitions']
    result['metrics'].update(fitted)
    result['metrics'].update({'all_observation_refit':True,'all_observation_refit_has_untouched_audit_claim':False,
        'pre_refit_conditional_validation_path':str(Path(checkpoint['checkpoint_dir'])/'metrics.json'),
        'pre_refit_screen_audit_qualification':checkpoint['metrics']['partitions'],
        'post_refit_errors_are_fitted':True,'putative_candidate_partitions_not_all_fitted':raw_partitions,
        'claim':'Final robust training uses accepted FIT and geometrically valid SCREEN/AUD observations; active-graph errors are fitted and have no untouched-audit claim.'})
    atomic_json(path/'metrics.json',result['metrics']);atomic_json(path/'checkpoint.json',result)
    return result


def _hull_fraction(points,camera):
    if len(points)<3:return 0.
    points=np.asarray(points,dtype=np.float32)
    area=float(cv2.contourArea(cv2.convexHull(points)))
    return area/(camera.width*camera.height/max(camera.width,camera.height)**2)


def _secondary_pairs(data,rec,full,fit,extractor,name,anchor_ids,mission):
    """Disjoint FIT features test fixed-pose epipolar/cheirality agreement.

    The native pair matcher's robust matches remain conditional candidates. This
    test uses no SCREEN/AUDIT observation and excludes all original 3D anchors.
    """
    new=rec.shots[name];newobs=full.get_shot_observations(name)
    feature_to_track={obs.id:tid for tid,obs in newobs.items()}
    matches={}
    try:matches.update(data.load_matches(name))
    except (IOError,FileNotFoundError):pass
    for ref in rec.shots:
        if ref==name or ref in matches:continue
        try:
            other=data.load_matches(ref)
            if name in other and len(other[name]):matches[ref]=np.asarray(other[name]).reshape(-1,2)[:,::-1]
        except (IOError,FileNotFoundError):pass
    verified=[];threshold=mission['validation']['secondary_pose_gate']
    new_features=data.load_features(name).points
    for ref,m in matches.items():
        if ref not in rec.shots or len(m)<threshold['pair_inliers_min']:continue
        refshot=rec.shots[ref];ref_features=data.load_features(ref).points
        ref_obs=full.get_shot_observations(ref);ref_mapping={o.id:tid for tid,o in ref_obs.items()}
        kept=[]
        for a,b in np.asarray(m,dtype=int):
            if observation_partition(name,a,extractor)!='fit' or observation_partition(ref,b,extractor)!='fit':continue
            if feature_to_track.get(int(a)) in anchor_ids or ref_mapping.get(int(b)) in anchor_ids:continue
            kept.append((a,b))
        if len(kept)<threshold['pair_inliers_min']:continue
        indices=np.asarray(kept,dtype=int)
        uv1=new_features[indices[:,0],:2];uv2=ref_features[indices[:,1],:2]
        ray1=new.camera.pixel_bearing_many(uv1);ray2=refshot.camera.pixel_bearing_many(uv2)
        x1=ray1/ray1[:,2:];x2=ray2/ray2[:,2:]
        R1=new.pose.get_rotation_matrix();R2=refshot.pose.get_rotation_matrix()
        t1=new.pose.translation;t2=refshot.pose.translation
        relative=R2@R1.T;t=t2-relative@t1
        cross=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
        E=cross@relative;Ex=(E@x1.T).T;Etx=(E.T@x2.T).T
        numerator=np.abs(np.sum(x2*Ex,axis=1));denom=np.sqrt(np.sum(Ex[:,:2]**2,axis=1)+np.sum(Etx[:,:2]**2,axis=1))
        error=numerator/np.maximum(denom,1e-15)*max(new.camera.width,new.camera.height)*new.camera.focal
        good=error<threshold['pair_median_epipolar_max_raw_px']*2
        if np.count_nonzero(good)<threshold['pair_inliers_min']:continue
        P1=np.column_stack([R1,t1]);P2=np.column_stack([R2,t2])
        homogeneous=cv2.triangulatePoints(P1,P2,x1[:,:2].T,x2[:,:2].T)
        xyz=(homogeneous[:3]/homogeneous[3:]).T
        positive=(new.pose.transform_many(xyz)[:,2]>0)&(refshot.pose.transform_many(xyz)[:,2]>0)
        good&=positive
        n=int(np.count_nonzero(good));fraction=n/len(kept)
        hull=_hull_fraction(uv1[good],new.camera)
        median=float(np.median(error[good])) if n else 1e12
        if n>=threshold['pair_inliers_min'] and fraction>=threshold['pair_consensus_min'] and hull>=threshold['pair_hull_fraction_min'] and median<=threshold['pair_median_epipolar_max_raw_px']:
            verified.append({'reference':ref,'disjoint_fit_matches':len(kept),'positive_epipolar_inliers':n,'consensus':fraction,'hull_fraction':hull,'median_epipolar_raw_px':median})
    return verified


def _pose_gate(data,rec,full,fit,extractor,name,anchor_ids,mission):
    shot=rec.shots[name];values={'fit':[],'screen':[]};uv=[]
    for tid,obs in full.get_shot_observations(name).items():
        if tid not in anchor_ids or tid not in rec.points:continue
        part=observation_partition(name,obs.id,extractor)
        if part not in values:continue
        xyz=rec.points[tid].coordinates
        error=float(np.linalg.norm(shot.project(xyz)-obs.point)*max(shot.camera.width,shot.camera.height))
        if shot.pose.transform(xyz)[2]<=0:error=1e12
        values[part].append(error)
        if part=='fit' and error<mission['validation']['pose_inlier_threshold_raw_px']:uv.append(obs.point)
    config=mission['validation'];fiterr=np.asarray(values['fit']);screen=np.asarray(values['screen'])
    inliers=fiterr[fiterr<config['pose_inlier_threshold_raw_px']]
    screen_inliers=screen[screen<config['pose_inlier_threshold_raw_px']]
    report={'fit_correspondences':len(fiterr),'fit_inliers':len(inliers),'fit_inlier_median_raw_px':float(np.median(inliers)) if len(inliers) else None,
        'fit_hull_fraction':_hull_fraction(uv,shot.camera),'screen_correspondences':len(screen),'screen_inliers':len(screen_inliers),
        'screen_all_median_raw_px':float(np.median(screen)) if len(screen) else None,'audit_used':False}
    fitgood=len(inliers)>=config['pose_min_fit_inliers'] and float(np.median(inliers))<=config['pose_fit_median_max_raw_px'] and report['fit_hull_fraction']>=config['pose_fit_hull_min_fraction']
    screengood=len(screen_inliers)>=config['pose_min_screen_inliers'] and len(screen)>0 and np.median(screen)<=config['pose_screen_median_max_raw_px']
    secondary=[]
    if fitgood and not screengood and len(screen_inliers)>=config['pose_min_screen_inliers'] and len(screen)>0 and len(screen_inliers)/len(screen)>=config['secondary_pose_gate']['screen_inlier_fraction_min']:
        secondary=_secondary_pairs(data,rec,full,fit,extractor,name,anchor_ids,mission)
        screengood=len(secondary)>=config['secondary_pose_gate']['disjoint_reference_pairs_min']
    report.update(secondary_pairs=secondary,accepted=bool(fitgood and screengood),policy='fit+screen_or_screen-consensus-and-two-disjoint-fit-pairs')
    return report


def _grow_bounded(data,rec,full,fit,extractor,mission,max_accept):
    remaining=set(data.images())-set(rec.shots);steps=[];maximum=mission['refinement']['max_growth_iterations_per_batch'];accepted_count=0
    for iteration in range(maximum):
        count=0
        candidates=reconstruction.reconstructed_points_for_images(fit,rec,remaining)
        for name,_ in candidates:
            if accepted_count>=max_accept:break
            anchors=set(rec.points)
            ok,newshots,native=reconstruction.resect(data,fit,rec,name,data.config['resection_threshold'],data.config['resection_min_inliers'])
            if not ok:steps.append({'name':name,'iteration':iteration,'accepted':False,'native':native,'reason':'native_resection_failed'});continue
            evidence=_pose_gate(data,rec,full,fit,extractor,name,anchors,mission)
            steps.append({'name':name,'iteration':iteration,'native':native,**evidence})
            if not evidence['accepted']:
                for newname in newshots:rec.remove_shot(newname)
                continue
            remaining-=newshots;count+=len(newshots);accepted_count+=len(newshots)
            reconstruction.triangulate_shot_features(fit,rec,newshots,data.config)
        if count==0 or accepted_count>=max_accept:break
    reconstruction.paint_reconstruction(data,fit,rec)
    return rec,{'steps':steps,'max_growth_iterations':maximum,'iterations':iteration+1,'accepted_count':accepted_count,'max_accept':max_accept,'stop_reason':'acceptance_budget' if accepted_count>=max_accept else 'no_additional_verified_pose' if count==0 else 'iteration_budget','not_reconstructed_images':sorted(remaining),'components':1}


def _bridge_points(rec,fit,rows,old_targets,newly_registered,mission):
    bridge_names={r['name'] for r in rows if r.get('selection_role')=='temporal_bridge'}&newly_registered
    if not bridge_names:return 0
    count=0
    for tid,point in rec.points.items():
        if tid in old_targets:continue
        obs={n:o for n,o in fit.get_track_observations(tid).items() if n in rec.shots}
        if len(obs)<mission['validation']['new_high_confidence_point_min_views'] or not bridge_names.intersection(obs):continue
        directions=[];valid=True
        for name,o in obs.items():
            shot=rec.shots[name];xyz=point.coordinates
            residual=np.linalg.norm(shot.project(xyz)-o.point)*max(shot.camera.width,shot.camera.height)
            if not np.isfinite(residual) or residual>mission['validation']['new_high_confidence_point_max_reprojection_raw_px'] or shot.pose.transform(xyz)[2]<=0:
                valid=False;break
            direction=xyz-shot.pose.get_origin();directions.append(direction/np.linalg.norm(direction))
        if not valid:continue
        cosine=np.clip(np.asarray(directions)@np.asarray(directions).T,-1,1)
        angle=float(np.degrees(np.arccos(cosine.min())))
        if angle>=mission['selection']['minimum_triangulation_angle_deg']:count+=1
    return count


def _seed_gate(rec,rows,data,mission):
    byname={r['name']:r for r in rows};names=sorted(rec.shots)
    if len(names)!=2:return {'valid':False,'reasons':['seed_must_have_two_monocular_images']}
    targets=_targets([byname[n] for n in names],data.load_reference(),mission['projected_crs'])
    delta=targets[names[1]]-targets[names[0]]
    raw_distance=float(np.linalg.norm(delta[:2]))
    minimum=max(8.,3*mission['telemetry']['horizontal_sigma_floor_m'])
    if raw_distance<minimum:return {'valid':False,'reasons':['telemetry_baseline_too_short_for_ambiguity_screen'],'raw_horizontal_baseline_m':raw_distance,'minimum_m':minimum}
    grid=enu_to_grid_rotation(data.load_reference(),mission['projected_crs'])
    orientations=[]
    for n in names:
        target=cv2.Rodrigues(np.asarray(byname[n]['rotation_prior'],dtype=float))[0]@grid
        orientations.append(target.T@rec.shots[n].pose.get_rotation_matrix())
    relative_error=float(np.degrees(np.linalg.norm(cv2.Rodrigues(orientations[0]@orientations[1].T)[0])))
    orientation=_rotation_mean(np.asarray(orientations))
    predicted=orientation@(rec.shots[names[1]].pose.get_origin()-rec.shots[names[0]].pose.get_origin())
    cosine=float(np.dot(predicted,delta)/max(np.linalg.norm(predicted)*np.linalg.norm(delta),1e-12))
    reasons=[]
    if relative_error>max(20.,3*mission['telemetry']['attitude_sigma_floor_deg']):reasons.append('relative_rotation_inconsistent_with_weak_attitude')
    if cosine<np.cos(np.radians(45)):reasons.append('translation_branch_opposes_weak_telemetry')
    return {'valid':not reasons,'reasons':reasons,'relative_attitude_error_deg':relative_error,
        'attitude_aligned_translation_cosine':cosine,'raw_horizontal_baseline_m':raw_distance,
        'interpretation':'Coarse ambiguity screening only; native image-based two-view reconstruction supplies poses/points'}


def _cold_native(data,fit,rows,mission,world,path):
    """Native incremental SfM with bounded, telemetry-screened seed retries.

    Native two-view estimation, triangulation, resection and growth are untouched.
    A nearly planar scene can supply an image-consistent wrong motion branch;
    descriptor counts alone cannot choose that global reconstruction reliably.
    """
    common=tracking.all_common_tracks_with_features(fit)
    pairs=reconstruction.compute_image_pairs(common,data)
    remaining=set(fit.get_shot_ids());recs=[];attempts=[];grown=0
    max_bootstrap=int(mission.get('execution',{}).get('native_max_bootstrap_attempts',64))
    max_grown=int(mission.get('execution',{}).get('native_max_grown_candidates',8))
    for a,b in pairs:
        if a not in remaining or b not in remaining:continue
        if len(attempts)>=max_bootstrap or grown>=max_grown:break
        # Skip an unusable telemetry separation before expensive two-view work.
        byname={r['name']:r for r in rows}
        separation=np.linalg.norm(np.asarray(byname[a]['center_utm'])[:2]-np.asarray(byname[b]['center_utm'])[:2])
        if separation<max(8.,3*mission['telemetry']['horizontal_sigma_floor_m']):continue
        _,uv1,uv2=common[a,b]
        candidate,bootstrap=reconstruction.bootstrap_reconstruction(data,fit,a,b,uv1,uv2)
        item={'pair':[a,b],'native_bootstrap':bootstrap}
        attempts.append(item)
        if candidate is None:item['accepted']=False;continue
        item['seed_gate']=_seed_gate(candidate,rows,data,mission)
        if not item['seed_gate']['valid']:item['accepted']=False;continue
        grown+=1
        candidate,grow=reconstruction.grow_reconstruction(data,fit,candidate,set(remaining)-set(candidate.shots),[])
        item['native_grow']=grow
        probe=_flat(candidate)
        try:
            item['metric_alignment']=metric_alignment(probe,rows,data.load_reference(),world,mission)
        except ValueError as error:
            item['metric_alignment']={'valid':False,'reasons':['degenerate_metric_alignment'],'detail':str(error)}
        item['accepted']=item['metric_alignment']['valid']
        atomic_json(path/'cold-seed-attempts.json',{'attempts':attempts,'max_bootstrap_attempts':max_bootstrap,'max_grown_candidates':max_grown})
        if not item['accepted']:continue
        recs.append(candidate);remaining-=set(candidate.shots)
    atomic_json(path/'cold-seed-attempts.json',{'attempts':attempts,'max_bootstrap_attempts':max_bootstrap,'max_grown_candidates':max_grown})
    return {'num_candidate_image_pairs':len(pairs),'seed_attempts':len(attempts),'grown_candidates':grown,
        'accepted_components':len(recs),'not_reconstructed_images':sorted(remaining),
        'bootstrap_attempt_budget':max_bootstrap,'grown_candidate_budget':max_grown},sorted(recs,key=lambda r:-len(r.shots))


def _load_rejected(path):
    result={};path=Path(path)
    if not path.exists():return result
    with path.open() as stream:
        for line in stream:
            if line.startswith('#'):continue
            name,fid=line.rstrip('\n').split('\t')
            result.setdefault(name,set()).add(int(fid))
    return result


def _save_edge_state(path,data,rec,rejected,extractor):
    """Persist the exact accepted graph independently of lossy JSON exports."""
    path=Path(path);graph=active_tracks(rec)
    active_path=Path(data.data_path)/'tracks-active.csv'
    data.save_tracks_manager(graph,'tracks-active.csv')
    ledger=path/'rejected-edges.tsv'
    with ledger.open('w') as stream:
        stream.write('# stable shot_name\tfeature_id; cumulative native-inactive or refit-outlier edges\n')
        for name in sorted(rejected):
            for fid in sorted(rejected[name]):stream.write(f'{name}\t{fid}\n')
    edges=0
    for name in graph.get_shot_ids():
        obs=graph.get_shot_observations(name);edges+=len(obs)
        if any(int(o.id) in rejected.get(name,set()) for o in obs.values()):
            raise ValueError('Rejected observation entered accepted graph')
    evidence={'schema':'native-observation-graph-v1','active_tracks_path':str(active_path),
        'active_tracks_sha256':_file_sha(active_path),
        'active_observations':edges,'active_landmarks':graph.num_tracks(),
        'rejected_edges_path':str(ledger),'rejected_edges_sha256':_file_sha(ledger),
        'rejected_observations':sum(map(len,rejected.values())),'stable_rejection_key':'shot_name|feature_id|extractor_hash',
        'extractor_hash':extractor,'source':'native reconstruction.map active observations preserved before JSON flattening',
        'candidate_graph_preserved_separately':True}
    atomic_json(path/'observation-graph.json',evidence)
    return evidence


def _load_active(checkpoint,data):
    evidence=checkpoint.get('observation_graph')
    if not evidence:raise ValueError('Checkpoint lacks native active observation graph; refusing to infer it from all candidate tracks')
    for key,hashkey in [('active_tracks_path','active_tracks_sha256'),('rejected_edges_path','rejected_edges_sha256')]:
        if _file_sha(Path(evidence[key]))!=evidence[hashkey]:raise ValueError('Observation graph provenance mismatch')
    return data.load_tracks_manager(Path(evidence['active_tracks_path']).name)


def _restore_active(rec,graph):
    for name in graph.get_shot_ids():
        if name not in rec.shots:continue
        for tid in graph.get_shot_observations(name):
            if tid in rec.points:reconstruction.add_observation_to_reconstruction(graph,rec,name,tid)
    active_tracks(rec,capture_native=True)
    return rec


def _prune_active(rec,threshold_raw_px,rejected):
    """Existing native fixed-threshold policy, applied only to active links."""
    from opensfm import pymap
    source=active_tracks(rec);kept=pymap.TracksManager();bytrack={};removed=0
    for name in source.get_shot_ids():
        if name not in rec.shots:continue
        shot=rec.shots[name];obs=source.get_shot_observations(name)
        ids=[tid for tid in obs if tid in rec.points]
        if not ids:continue
        X=np.asarray([rec.points[tid].coordinates for tid in ids]);uv=np.asarray([obs[tid].point for tid in ids])
        errors=np.linalg.norm(shot.project_many(X)-uv,axis=1)*max(shot.camera.width,shot.camera.height)
        positive=shot.pose.transform_many(X)[:,2]>0
        for tid,error,front in zip(ids,errors,positive):
            if front and np.isfinite(error) and error<=threshold_raw_px:
                kept.add_observation(name,tid,obs[tid]);bytrack[tid]=bytrack.get(tid,0)+1
            else:rejected.setdefault(name,set()).add(int(obs[tid].id));removed+=1
    # Avoid introducing unobserved/free singleton landmarks into Schur elimination.
    for tid in list(rec.points):
        if bytrack.get(tid,0)<2:rec.remove_point(tid)
    cleaned=pymap.TracksManager()
    for name in kept.get_shot_ids():
        for tid,obs in kept.get_shot_observations(name).items():
            if tid in rec.points:cleaned.add_observation(name,tid,obs)
    rec._region_active_tracks=cleaned
    return removed


def _admit_final_observations(rec,candidates,extractor,threshold,rejected):
    """Admit held observations with the existing native fixed threshold only.

    Native-rejected FIT feature IDs remain permanently excluded, even if their
    residual happens to look smaller after geometry changes.
    """
    graph=active_tracks(rec);admitted=0;outliers=0
    for name in rec.shots:
        shot=rec.shots[name];known=graph.get_shot_observations(name)
        obs=candidates.get_shot_observations(name)
        ids=[tid for tid in obs if tid in rec.points and tid not in known]
        if not ids:continue
        X=np.asarray([rec.points[tid].coordinates for tid in ids]);uv=np.asarray([obs[tid].point for tid in ids])
        errors=np.linalg.norm(shot.project_many(X)-uv,axis=1)*max(shot.camera.width,shot.camera.height)
        positive=shot.pose.transform_many(X)[:,2]>0
        for tid,error,front in zip(ids,errors,positive):
            o=obs[tid];part=observation_partition(name,o.id,extractor)
            if part=='fit' or int(o.id) in rejected.get(name,set()):
                rejected.setdefault(name,set()).add(int(o.id));continue
            if front and np.isfinite(error) and error<=threshold:
                reconstruction.add_observation_to_reconstruction(candidates,rec,name,tid);admitted+=1
            else:rejected.setdefault(name,set()).add(int(o.id));outliers+=1
    active_tracks(rec,capture_native=True)
    return admitted,outliers


def _file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()
