"""Export fitted, forward, geometrically supported observations/landmarks."""
import numpy as np


def maximum_ray_angle_deg(point, centers):
    directions=np.asarray(point,dtype=float)-np.asarray(centers,dtype=float)
    norms=np.linalg.norm(directions,axis=1)
    if len(norms)<2 or not np.isfinite(norms).all() or np.any(norms<=0):
        return 0.
    directions/=norms[:,None]
    return float(np.degrees(np.arccos(np.clip(np.min(directions@directions.T),-1.,1.))))


def apply_fitted_export(data, baseline, names, expected_graph, min_ray_angle_deg):
    """Change only the derivative dataset. Never mutate the baseline dataset."""
    from opensfm import pymap
    from .scan_bundle import freeze_graph
    frozen,point_ids,report=freeze_graph(baseline.load_reconstruction()[0],
        baseline.load_tracks_manager(),set(names),baseline.config)
    if report!=expected_graph:
        raise ValueError('Cannot reproduce the fitted observation membership')
    reconstruction=data.load_reconstruction()[0]
    original=baseline.load_tracks_manager()
    supports={}
    for name,ids,uv in frozen:
        for point in ids:
            point=str(point)
            if reconstruction.shots[name].pose.transform(reconstruction.points[point].coordinates)[2]>0:
                supports.setdefault(point,[]).append(name)
    keep=set()
    angles=[]
    for point,shots in supports.items():
        angle=maximum_ray_angle_deg(reconstruction.points[point].coordinates,
            [reconstruction.shots[name].pose.get_origin() for name in shots])
        if angle>=min_ray_angle_deg:
            keep.add(point);angles.append(angle)
    if not keep:
        raise ValueError('No geometrically supported fitted landmarks')
    before_points=len(reconstruction.points)
    for point in list(reconstruction.points):
        if point not in keep:reconstruction.remove_point(point)
    fitted=pymap.TracksManager()
    observations=0
    for name,ids,uv in frozen:
        source=original.get_shot_observations(name)
        for point in ids:
            point=str(point)
            if point in keep and name in supports[point]:
                fitted.add_observation(name,point,source[point]);observations+=1
    data.save_reconstruction([reconstruction])
    data.save_tracks_manager(fitted)
    return dict(policy='Fitted observation membership, positive depth, native minimum triangulation angle',
        baseline_graph=report,minimum_ray_angle_deg=min_ray_angle_deg,
        points_before=before_points,points_after=len(keep),points_removed=before_points-len(keep),
        observations_after=observations,minimum_retained_maximum_ray_angle_deg=min(angles),
        unchanged_camera_and_retained_point_parameters=True)
