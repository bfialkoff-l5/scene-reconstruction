"""Read-only camera comparison, with explicit main/secondary component split."""
from pathlib import Path
import importlib.util,json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('comparison',ROOT/'audits/odm-integrated-20261018/compare_geometry.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
BASE=Path('/opt/dlami/nvme/eitan_recon/region-runs')
OLD=BASE/'eitan-consolidated-five-proven-20261018/odm_input'
NEW=BASE/'eitan-integrated-five-20261018-v1/sparse/odm_input'
OUT=BASE/'eitan-integrated-certification-20261018-v1/baseline-comparison'


def key(name):
    parts=Path(name).stem.split('__');return (parts[0],int(parts[-1]))


def main_component(ds):
    d=json.loads((ds/'opensfm/reports/reconstruction.json').read_text())
    groups=[]
    for r in d['reconstructions']:
        if 'grow' not in r:continue
        names=set(r['bootstrap']['image_pair'])
        for s in r['grow']['steps']:names.update(s.get('images',[]))
        groups.append({key(n) for n in names})
    return max(groups,key=len)


def summary(values):
    return {k:float(v) for k,v in zip(('median','p90','p95','max'),np.percentile(values,[50,90,95,100]))}


def cv_camera(model):
    w,h=model['width'],model['height'];s=max(w,h)
    k=np.array([[model['focal_x']*s,0,model['c_x']*s+w/2],[0,model['focal_y']*s,model['c_y']*s+h/2],[0,0,1.]])
    d=np.array([model[k] for k in ('k1','k2','p1','p2','k3')]);return k,d


a,ra,reca=helper.cameras(OLD);b,rb,recb=helper.cameras(NEW)
keys=sorted(set(a)&set(b));oldmain,newmain=main_component(OLD),main_component(NEW);both=oldmain&newmain
rows=[]
for k in keys:
    delta=b[k]-a[k];rel=ra[k].T@rb[k];angle=np.degrees(np.arccos(np.clip((np.trace(rel)-1)/2,-1,1)))
    rows.append(dict(flight=k[0],frame=k[1],delta_utm_m=delta.tolist(),horizontal_m=float(np.linalg.norm(delta[:2])),vertical_absolute_m=float(abs(delta[2])),orientation_deg=float(angle),both_main=k in both))
models=[next(iter(r['cameras'].values())) for r in (reca,recb)];ca,cb=models
camera_delta=dict(focal_x_percent=(cb['focal_x']/ca['focal_x']-1)*100,focal_y_percent=(cb['focal_y']/ca['focal_y']-1)*100,principal_point_delta_raw_px=[(cb['c_x']-ca['c_x'])*1920,(cb['c_y']-ca['c_y'])*1920])
# Ray differences are diagnostic: pose and calibration changes can compensate.
pixels=np.array([[x,y] for y in np.linspace(54,1025,9) for x in np.linspace(96,1823,13)],np.float64)[:,None,:]
bearings=[]
for m in models:
    k,d=cv_camera(m);p=cv2.undistortPointsIter(pixels,k,d,None,None,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,200,1e-12))[:,0]
    rays=np.c_[p,np.ones(len(p))];rays/=np.linalg.norm(rays,axis=1)[:,None];bearings.append(rays)
angles=np.degrees(np.arccos(np.clip(np.sum(bearings[0]*bearings[1],axis=1),-1,1)));camera_delta['bearing_difference_deg_on_117_interior_pixels']=summary(angles)
result=dict(all_cameras={k:summary([r[k] for r in rows]) for k in ('horizontal_m','vertical_absolute_m','orientation_deg')},main_component_cameras={k:summary([r[k] for r in rows if r['both_main']]) for k in ('horizontal_m','vertical_absolute_m','orientation_deg')},common_main_component_frames=len(both),main_component_membership_equal=oldmain==newmain,calibration=camera_delta,worst_cameras=sorted(rows,key=lambda r:-r['horizontal_m'])[:12],models={'old':ca,'new':cb})
(OUT/'cameras.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('models','worst_cameras')},indent=2))
