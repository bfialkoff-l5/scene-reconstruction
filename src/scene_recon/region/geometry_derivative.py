"""Verify a point-subset export without weakening camera/geometry identity checks."""
import numpy as np


def verify_point_subset(parent,child,report):
    if parent['cameras']!=child['cameras'] or set(parent['shots'])!=set(child['shots']):
        raise ValueError('Derivative camera identity differs')
    for name,shot in child['shots'].items():
        original=parent['shots'][name]
        for field,tolerance in [('rotation',1e-12),('translation',1e-10)]:
            if not np.allclose(shot[field],original[field],atol=tolerance,rtol=0):
                raise ValueError('Derivative camera pose differs')
        if {k:v for k,v in shot.items() if k not in ('rotation','translation')}!={k:v for k,v in original.items() if k not in ('rotation','translation')}:
            raise ValueError('Derivative shot metadata differs')
    if not child['points'] or not set(child['points']).issubset(parent['points']):
        raise ValueError('Derivative point membership is invalid')
    for point,value in child['points'].items():
        if value!=parent['points'][point]:raise ValueError('Derivative retained point differs')
    if report['points_before']!=len(parent['points']) or report['points_after']!=len(child['points']) or report['points_removed']!=len(parent['points'])-len(child['points']):
        raise ValueError('Derivative point counts differ from export receipt')
    return dict(parent_points=len(parent['points']),exported_points=len(child['points']),
        cameras=len(child['shots']),camera_parameters_and_retained_coordinates_verified=True)
