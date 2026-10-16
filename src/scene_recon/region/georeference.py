"""Metric gauge initialization from uncertain telemetry, before gauge locking.

This applies one image-geometry-preserving similarity. Attitudes establish the
world orientation; horizontal positions establish scale/translation. Unverified
vertical positions establish only a common height offset, never terrain shape.
"""
import cv2
import numpy as np
from pyproj import Transformer
from opensfm.align import apply_similarity


def _rotation_mean(rotations):
    def polar(matrix):
        u,_,vt=np.linalg.svd(matrix);d=np.eye(3);d[2,2]=np.linalg.det(u@vt)
        return u@d@vt
    result=polar(np.sum(rotations,axis=0))
    for _ in range(12):
        angles=np.array([np.linalg.norm(cv2.Rodrigues(r@result.T)[0]) for r in rotations])
        weights=np.minimum(1,np.radians(5)/np.maximum(angles,1e-12))
        result=polar(np.einsum('i,ijk->jk',weights,rotations))
    return result


def enu_to_grid_rotation(reference,crs):
    project=Transformer.from_crs('EPSG:4326',crs,always_xy=True)
    def grid(x):
        lat,lon,z=reference.to_lla(*x);east,north=project.transform(lon,lat)
        return np.array([east,north,z])
    delta=.5
    J=np.column_stack([(grid(np.eye(3)[i]*delta)-grid(-np.eye(3)[i]*delta))/(2*delta) for i in range(3)])
    u,_,vt=np.linalg.svd(J);return u@vt


def _targets(rows,reference,crs):
    inverse=Transformer.from_crs(crs,'EPSG:4326',always_xy=True)
    result={}
    for row in rows:
        east,north,z=row['center_utm'];lon,lat=inverse.transform(east,north)
        result[row['name']]=np.asarray(reference.to_topocentric(lat,lon,z))
    return result


def metric_alignment(rec,rows,reference,world,mission):
    byname={r['name']:r for r in rows};names=sorted(set(rec.shots)&set(byname))
    if len(names)<3:raise ValueError('Metric telemetry alignment requires at least three reconstructed cameras')
    grid_rotation=enu_to_grid_rotation(reference,world['crs'])
    targets=_targets([byname[n] for n in names],reference,world['crs'])
    source=np.array([rec.shots[n].pose.get_origin() for n in names])
    measured=np.array([targets[n] for n in names])
    rotations=[]
    for n in names:
        target=cv2.Rodrigues(np.asarray(byname[n]['rotation_prior'],dtype=float))[0]@grid_rotation
        rotations.append(target.T@rec.shots[n].pose.get_rotation_matrix())
    A=_rotation_mean(np.asarray(rotations));rotated=(A@source.T).T
    weights=np.ones(len(names));horizontal_floor=max(3.,mission['telemetry']['horizontal_sigma_floor_m'])
    for _ in range(20):
        mean_x=np.average(rotated[:,:2],axis=0,weights=weights);mean_y=np.average(measured[:,:2],axis=0,weights=weights)
        X=rotated[:,:2]-mean_x;Y=measured[:,:2]-mean_y
        denominator=np.sum(weights[:,None]*X**2)
        if denominator<1e-10:raise ValueError('Native scene has no usable horizontal camera baseline for metric scale')
        u,singular,vt=np.linalg.svd((weights[:,None]*Y).T@X)
        signs=np.eye(2);signs[1,1]=np.linalg.det(u@vt)
        yaw=u@signs@vt
        scale=float(np.sum(singular*np.diag(signs))/denominator)
        if not np.isfinite(scale) or scale<=0:raise ValueError('Telemetry metric similarity has nonpositive scale')
        xy=mean_y-scale*yaw@mean_x
        residual=np.linalg.norm(scale*(yaw@rotated[:,:2].T).T+xy-measured[:,:2],axis=1)
        weights=np.minimum(1.,horizontal_floor/np.maximum(residual,1e-12))
    yaw3=np.eye(3);yaw3[:2,:2]=yaw
    A=yaw3@A;rotated=(A@source.T).T
    b=np.array([*xy,np.median(measured[:,2]-scale*rotated[:,2])])
    before={'native_center_span':np.ptp(source,axis=0).tolist(),'raw_enu_center_span_m':np.ptp(measured,axis=0).tolist()}
    apply_similarity(rec,scale,A,b)
    report=georeference_sanity(rec,rows,reference,world,mission)
    report.update({'initialization':{'scale':scale,'rotation':A.tolist(),'translation':b.tolist(),
        'equation':'metric_native_ENU = scale * rotation @ arbitrary_SfM + translation',
        'horizontal_fit':'robust XY similarity (yaw, scale, translation) after attitude/up initialization, Huber IRLS',
        'positional_yaw_correction_deg':float(np.degrees(np.arctan2(yaw[1,0],yaw[0,0]))),
        'vertical_fit':'one median translation only; unverified telemetry height datum; no vertical shape constraint',**before}})
    return report


def georeference_sanity(rec,rows,reference,world,mission):
    byname={r['name']:r for r in rows};names=sorted(set(rec.shots)&set(byname))
    measured=_targets([byname[n] for n in names],reference,world['crs'])
    X=np.array([rec.shots[n].pose.get_origin() for n in names]);Y=np.array([measured[n] for n in names])
    span=float(np.linalg.norm(np.ptp(Y[:,:2],axis=0)));solved_span=float(np.linalg.norm(np.ptp(X[:,:2],axis=0)))
    ratio=solved_span/max(span,1e-12);errors=np.linalg.norm(X[:,:2]-Y[:,:2],axis=1)
    A=enu_to_grid_rotation(reference,world['crs']);angles=[];up=[]
    for n in names:
        target=cv2.Rodrigues(np.asarray(byname[n]['rotation_prior'],dtype=float))[0]@A
        actual=rec.shots[n].pose.get_rotation_matrix()
        angles.append(float(np.degrees(np.linalg.norm(cv2.Rodrigues(actual@target.T)[0]))))
        up.append(float(np.degrees(np.arccos(np.clip(np.dot(actual[:,2],target[:,2]),-1,1)))))
    reasons=[]
    if span<5:reasons.append('insufficient_raw_horizontal_baseline')
    if not .5<ratio<2:reasons.append('nonmetric_camera_span')
    if np.median(errors)>max(20.,.3*span):reasons.append('camera_centers_far_from_region')
    if np.median(angles)>25 or np.percentile(angles,90)>50:reasons.append('world_orientation_inconsistent_with_weak_attitude')
    return {'valid':not reasons,'reasons':reasons,'registered_cameras':len(names),
        'solved_center_span_m':np.ptp(X,axis=0).tolist(),'raw_center_span_m':np.ptp(Y,axis=0).tolist(),
        'horizontal_span_ratio':ratio,'horizontal_center_error_median_m':float(np.median(errors)),
        'horizontal_center_error_p90_m':float(np.percentile(errors,90)),
        'attitude_difference_median_deg':float(np.median(angles)),'attitude_difference_p90_deg':float(np.percentile(angles,90)),
        'world_up_difference_median_deg':float(np.median(up)),
        'median_vertical_center_offset_m':float(np.median(X[:,2]-Y[:,2])),
        'height_datum':'unverified; telemetry global vertical offset is initialization only',
        'interpretation':'Sanity against uncertain telemetry, not absolute geospatial accuracy or ground truth'}
