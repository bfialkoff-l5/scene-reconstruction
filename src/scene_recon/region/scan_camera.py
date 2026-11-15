"""Explicit shared-camera policy for controlled SCAN calibration trials."""
import json
import numpy as np


def prepare_camera(ba,camera,policy_path):
    from opensfm import io
    policy=json.loads(policy_path.read_text())
    if policy['schema']!='scan-shared-camera-v1':
        raise ValueError('Unknown camera policy')
    prior=io.camera_from_json(camera.id,policy['prior'])
    if (prior.width,prior.height)!=(camera.width,camera.height):
        raise ValueError('Camera policy capture dimensions differ')
    active=set(policy['active_parameters'])
    types=list(camera.get_parameters_types())
    if not active or not active.issubset({t.name for t in types}):
        raise ValueError('Invalid active camera parameter list')
    if not hasattr(ba,'set_camera_parameters_to_optimize'):
        raise ValueError('This policy requires the versioned camera-mask engine')
    # One common prior/initialization; locked terms cannot silently retain a
    # different site-specific tangential or high-order calibration.
    for kind,value in prior.get_parameters_map().items():
        camera.set_parameter_value(kind,value)
    validate_camera(camera)
    ba.add_camera(camera.id,camera,prior,False)
    ba.set_camera_parameters_to_optimize(camera.id,[i for i,t in enumerate(types) if t.name in active])
    sd=policy['prior_sd']
    values=[sd[k] for k in ('focal','principal_point','k1','k2','p1','p2','k3','k4')]
    if not all(np.isfinite(v) and v>0 for v in values):
        raise ValueError('Camera prior standard deviations must be positive/finite')
    ba.set_internal_parameters_prior_sd(*values)
    locked={kind.name:value for kind,value in camera.get_parameters_map().items() if kind.name not in active}
    return policy,locked


def validate_camera(camera):
    if not .5<camera.focal<2.:
        raise ValueError('Camera focal outside supported validation range')
    pixels=np.array([[x,y] for x in np.linspace(-.49,.49,17) for y in np.linspace(-.27,.27,11)])
    bearings=np.array([camera.pixel_bearing(p) for p in pixels])
    projected=camera.project_many(bearings)
    if not np.isfinite(bearings).all() or not np.isfinite(projected).all() or np.any(bearings[:,2]<=0):
        raise ValueError('Invalid camera rays')
    error=float(np.max(np.linalg.norm(projected-pixels,axis=1))*max(camera.width,camera.height))
    if error>.01:
        raise ValueError(f'Camera sampled inversion roundtrip failed: {error}px')
    return dict(sampled_grid=[17,11],maximum_roundtrip_raw_px=error,
                limitation='Sampled roundtrip/positive rays; not a formal proof of global invertibility')
