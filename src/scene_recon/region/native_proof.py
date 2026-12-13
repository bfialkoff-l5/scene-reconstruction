"""Finite numerical capability proof for the pinned native calibration engine."""
import argparse,copy,hashlib,json
from pathlib import Path
import cv2
import numpy as np
from opensfm import io,pygeometry,pybundle,pymap
from .native_ba import global_bundle,parameters,observation_partition,camera_valid


def prove(output):
    rng=np.random.default_rng(78113)
    true=pygeometry.Camera.create_brown(.72,1.02,[.012,-.008],[-.035,.006,.001,-.0007,.0005]);true.id='shared';true.width=1920;true.height=1080
    xyz=np.column_stack([rng.uniform(-4,4,180),rng.uniform(-2,2,180),rng.uniform(9,15,180)])
    centers=np.array([[0,0,0],[2,0,0],[4,.2,0],[6,-.3,.1],[8,.1,.2]])
    shifts=[];tests={}
    for active in [['focal'],['focal','cx','cy','k1','k2'],['focal','cx','cy','k1','k2','p1','p2','k3']]:
        initial=pygeometry.Camera.create_brown(.69,1.02,[0,0],[-.02,.002,0,0,0]);initial.id='shared';initial.width=1920;initial.height=1080
        before=parameters(initial)
        ba=pybundle.BundleAdjuster();ba.add_camera('shared',initial,initial,False)
        ba.set_camera_parameters_to_optimize('shared',[i for i,t in enumerate(initial.get_parameters_types()) if t.name in active]);ba.add_rig_camera('identity',pygeometry.Pose(),pygeometry.Pose(),True)
        for j,c in enumerate(centers):
            pose=pygeometry.Pose();pose.set_origin(c);ba.add_rig_instance(str(j),pose,{str(j):'shared'},{str(j):'identity'},True)
        for i,x in enumerate(xyz):
            ba.add_point(str(i),x,True)
            for j,c in enumerate(centers):ba.add_point_projection_observation(str(j),str(i),true.project(x-c),1/1920.)
        ba.set_internal_parameters_prior_sd(1e6,1e6,1e6,1e6,1e6,1e6,1e6,1e6)
        ba.set_linear_solver_type('DENSE_QR');ba.set_max_num_iterations(60);ba.set_num_threads(2);ba.run()
        after=parameters(ba.get_camera('shared'))
        locked=[k for k in before if k not in active]
        assert all(after[k]==before[k] for k in locked),(active,before,after)
        assert abs(after['focal']-before['focal'])>.001
        tests['+'.join(active)]={'locked_bit_exact':True,'before':before,'after':after,'report':ba.brief_report()}
    # Global freedom test: points and every pose outside minimum gauge are free.
    data={'cameras':{'shared':io.camera_to_json(true)},'shots':{},'points':{}}
    tm=pymap.TracksManager()
    for j,c in enumerate(centers):
        corrupted=c.copy()
        if j==3:corrupted+=np.array([.3,-.2,.15])
        data['shots'][str(j)]={'camera':'shared','rotation':[0,0,0],'translation':(-corrupted).tolist()}
    for i,x in enumerate(xyz):
        data['points'][str(i)]={'coordinates':(x+rng.normal(0,.025,3)).tolist(),'color':[100,100,100]}
        for j,c in enumerate(centers):
            uv=true.project(x-c);tm.add_observation(str(j),str(i),pymap.Observation(float(uv[0]),float(uv[1]),1/1920.,100,100,100,i))
    rec=io.reconstruction_from_json(data)
    for name in tm.get_shot_ids():
        for tid,obs in tm.get_shot_observations(name).items():rec.add_observation(name,tid,obs)
    report=global_bundle(rec,tm,true,[],threads=2,iterations=60)
    error=float(np.linalg.norm(rec.shots['3'].pose.get_origin()-centers[3]))
    assert error<.03,error
    assert report['camera_shift_max_m']>.2,report
    tests['global_free_geometry']={'outside_camera_error_m':error,**report}
    # Independent raw-pixel parity against OpenCV including nonzero pp and Brown D.
    K=np.array([[true.focal*1920,0,959.5+true.principal_point[0]*1920],[0,true.focal*true.aspect_ratio*1920,539.5+true.principal_point[1]*1920],[0,0,1]])
    D=np.array([true.k1,true.k2,true.p1,true.p2,true.k3])
    raw=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    native=true.project_many(xyz)*1920+[959.5,539.5]
    parity=float(np.max(np.linalg.norm(raw-native,axis=1)));assert parity<1e-8
    tests['raw_pixel_parity_max_px']=parity
    # Exercise the raw-row adapter separately: native factory uses a different
    # coefficient order from OpenCV CSVs. Nonzero all five terms detect reorder bugs.
    from .sfm import _camera,_fit_tracks
    row={'camera':{'K':K.tolist(),'D':D.tolist(),'width':1920,'height':1080}}
    adapted=_camera(row)
    adapter_error=float(np.max(np.linalg.norm(adapted.project_many(xyz)*1920+[959.5,539.5]-raw,axis=1)))
    assert adapter_error<1e-8,adapter_error
    tests['raw_row_camera_adapter_parity_max_px']=adapter_error
    large_D=np.array([-.03,.1,.01,-.003,.6])
    wide=_camera({'camera':{'K':K.tolist(),'D':large_D.tolist(),'width':1920,'height':1080}})
    raw_grid=np.array([(x,y) for x in np.linspace(0,1919,41) for y in np.linspace(0,1079,25)])
    rays=wide.pixel_bearing_many((raw_grid-[959.5,539.5])/1920)
    cv_wide=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),K,large_D)[0].reshape(-1,2)
    native_wide=wide.project_many(rays)*1920+[959.5,539.5]
    corner_error=float(np.max(np.linalg.norm(cv_wide-native_wide,axis=1)))
    assert corner_error<1e-8,corner_error
    tests['full_sensor_large_k3_adapter_parity']={'samples':len(raw_grid),'max_raw_px':corner_error,'k3':float(large_D[4]),'includes_four_corners':True}
    full=pymap.TracksManager()
    for i in range(1000):
        for name in ['flight1__a__0.png','flight2__b__1.png','flight3__c__2.png']:
            full.add_observation(name,str(i),pymap.Observation(.1,.1,.001,0,0,0,i))
    fit,split=_fit_tracks(full,'test-extractor')
    for name in fit.get_shot_ids():
        assert all(observation_partition(name,o.id,'test-extractor')=='fit' for o in fit.get_shot_observations(name).values())
    assert min(split['population_counts'].values())>150
    tests['pre_triangulation_mask_exclusion']=split
    assert observation_partition('flight__stream__123.png',5,'hash')==observation_partition('flight__stream__123.png',5,'hash')
    tests['split_stable']=True
    tests['ray_gate']=camera_valid(true,true,{'calibration':{'focal_ratio_bounds_from_seed':[.85,1.15],'principal_point_max_shift_fraction_of_max_image_dimension':.1}})
    assert tests['ray_gate']['valid']
    # A projection-parity test cannot detect an arbitrary unit world gauge.
    # Explicitly recover a non-unit rotated/transposed cold SfM frame instead.
    from .georeference import metric_alignment,enu_to_grid_rotation
    from opensfm import geo
    from pyproj import Transformer
    world={'origin_utm':[500000.,3500000.,0.],'crs':'EPSG:32636'}
    longitude,latitude=Transformer.from_crs(world['crs'],'EPSG:4326',always_xy=True).transform(500000.,3500000.)
    reference=geo.TopocentricConverter(latitude,longitude,0.)
    project=Transformer.from_crs('EPSG:4326',world['crs'],always_xy=True)
    grid=enu_to_grid_rotation(reference,world['crs'])
    gauge_R=cv2.Rodrigues(np.array([.6,-.4,.9]))[0];gauge_scale=37.;gauge_t=np.array([30.,-40.,160.])
    gauge_data={'cameras':{'shared':io.camera_to_json(true)},'shots':{},'points':{}}
    gauge_rows=[];expected={}
    for j,c in enumerate(centers):
        target=c*20+[20,-40,150];name=str(j);expected[name]=target
        Renu=cv2.Rodrigues(np.array([.02*j,-.01*j,.1*j]))[0]
        Cnative=gauge_R.T@(target-gauge_t)/gauge_scale;Rnative=Renu@gauge_R
        gauge_data['shots'][name]={'camera':'shared','rotation':cv2.Rodrigues(Rnative)[0].ravel().tolist(),'translation':(-Rnative@Cnative).tolist()}
        lat,lon,alt=reference.to_lla(*target);east,north=project.transform(lon,lat)
        gauge_rows.append({'name':name,'center_utm':[east,north,alt],'rotation_prior':cv2.Rodrigues(Renu@grid.T)[0].ravel().tolist()})
    gauge_rec=io.reconstruction_from_json(gauge_data)
    gauge_report=metric_alignment(gauge_rec,gauge_rows,reference,world,{'telemetry':{'horizontal_sigma_floor_m':3.}})
    gauge_error=max(float(np.linalg.norm(gauge_rec.shots[n].pose.get_origin()-expected[n])) for n in expected)
    assert gauge_report['valid'] and gauge_error<1e-4,(gauge_report,gauge_error)
    assert abs(gauge_report['initialization']['scale']-gauge_scale)<1e-4
    tests['arbitrary_unit_world_metric_alignment']={'max_center_error_m':gauge_error,'report':gauge_report}
    from .sfm import _seed_gate
    from types import SimpleNamespace
    seed_json=io.reconstruction_to_json(gauge_rec)
    for key in ['rig_cameras','rig_instances','biases']:seed_json.pop(key,None)
    seed_json['shots']={n:v for n,v in seed_json['shots'].items() if n in ['0','1']}
    seed_rec=io.reconstruction_from_json(seed_json)
    seed_mission={'projected_crs':world['crs'],'telemetry':{'horizontal_sigma_floor_m':3.,'attitude_sigma_floor_deg':5.}}
    seed_data=SimpleNamespace(load_reference=lambda:reference)
    good=_seed_gate(seed_rec,gauge_rows,seed_data,seed_mission);assert good['valid'],good
    C0=seed_rec.shots['0'].pose.get_origin();C1=seed_rec.shots['1'].pose.get_origin()
    instance=seed_rec.rig_instances[seed_rec.shots['1'].rig_instance_id]
    pose=instance.pose;pose.set_origin(2*C0-C1);instance.pose=pose
    bad=_seed_gate(seed_rec,gauge_rows,seed_data,seed_mission);assert not bad['valid'],bad
    tests['native_seed_ambiguity_screen']={'good_motion':good,'reversed_translation':bad}
    output=Path(output);build=json.loads((output/'native-mask-build.json').read_text());build.update({'schema':'region-native-runtime-v1','proof_passed':True,'proof':tests,'image_digest':'opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1'})
    (output/'region-native-manifest.json').write_text(json.dumps(build,indent=2));print(json.dumps({'passed':True,'parity_max_px':parity,'outside_camera_error_m':error,'manifest':str(output/'region-native-manifest.json')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();prove(a.output)
