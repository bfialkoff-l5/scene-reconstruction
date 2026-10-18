"""Evaluation-only comparison of cold outputs against preserved recipe runs.

Transforms are diagnostics, never applied to cameras, points, or imagery.
"""
from pathlib import Path
import importlib.util
import json
import struct
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('camera_agreement',ROOT/'audits/controlled-20261018/compare_sparse.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
BASE=Path('/opt/dlami/nvme/eitan_recon/region-runs')


def cameras(dataset,default_flight=None):
    rec=json.loads((dataset/'opensfm/reconstruction.topocentric.json').read_text())[0]
    ref=json.loads((dataset/'opensfm/reference_lla.json').read_text())
    names=sorted(rec['shots']);centers=[];rotations=[];keys=[]
    probe=helper.to_utm(np.vstack([np.zeros(3),np.eye(3)]),ref)
    u,_,vt=np.linalg.svd((probe[1:]-probe[0]).T);basis=u@vt
    for name in names:
        shot=rec['shots'][name];r=cv2.Rodrigues(np.array(shot['rotation']))[0].T
        centers.append(-r@np.array(shot['translation']));rotations.append(basis@r)
        parts=Path(name).stem.split('__')
        keys.append((parts[0],int(parts[-1])) if len(parts)==3 else (default_flight,int(parts[0])))
    xyz=helper.to_utm(np.array(centers),ref)
    return dict(zip(keys,xyz)),dict(zip(keys,rotations)),rec


def compare(run,old,default_flight=None):
    new_ds=run/'sparse/odm_input';old_ds=old/'odm_input'
    current,rot,rec=cameras(new_ds,default_flight);previous,prev_rot,old_rec=cameras(old_ds,default_flight)
    keys=sorted(set(current)&set(previous))
    if len(keys)<4:raise ValueError('Insufficient common registered cameras')
    result=helper.compare(np.array([current[k] for k in keys]),np.array([previous[k] for k in keys]))
    result['common_registered_cameras']=len(keys)
    result['registered_counts']={'current':len(current),'previous':len(previous)}
    result['landmark_counts']={'current':len(rec['points']),'previous':len(old_rec['points'])}
    result['intrinsic_models']={'current':rec['cameras'],'previous':old_rec['cameras']}
    result['raw_orientation_disagreement_deg']=helper.angular_disagreement(np.array([rot[k] for k in keys]),np.array([prev_rot[k] for k in keys]))
    result['source']=str(run);result['baseline']=str(old)
    result['geometry_or_camera_adjustment_applied']=False
    return result


def main():
    result={}
    for label,new,old,flight in [
        ('single','eitan-integrated-single-20261018-v1','eitan-consolidated-single-proven-20261018','0088_20260122_eitan_1'),
        ('five','eitan-integrated-five-20261018-v1','eitan-consolidated-five-proven-20261018',None)]:
        if not (BASE/new/'stages/sparse.json').exists():continue
        stage=json.loads((BASE/new/'stages/sparse.json').read_text())
        if stage['status']!='complete':continue
        result[label]=compare(BASE/new,BASE/old,flight)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
