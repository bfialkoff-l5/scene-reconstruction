"""Capability tests for the explicit camera-mask image, not the base engine."""
import numpy as np
import pytest
from opensfm import pybundle,pygeometry


def solve(active='subset'):
    truth=pygeometry.Camera.create_brown(.72,1.02,[.012,-.008],[-.035,.006,.001,-.0007,.0005])
    initial=pygeometry.Camera.create_brown(.69,1.02,[.012,-.008],[-.02,.006,.001,-.0007,.0005])
    before=initial.get_parameters_map()
    ba=pybundle.BundleAdjuster()
    ba.add_camera('shared',initial,initial,active=='fixed')
    if active=='subset':
        indices=[i for i,t in enumerate(initial.get_parameters_types()) if t.name in ('focal','k1')]
        ba.set_camera_parameters_to_optimize('shared',indices)
    ba.add_rig_camera('identity',pygeometry.Pose(),pygeometry.Pose(),True)
    rng=np.random.default_rng(78113)
    xyz=np.column_stack([rng.uniform(-4,4,180),rng.uniform(-2,2,180),rng.uniform(9,15,180)])
    centers=np.array([[0,0,0],[2,0,0],[4,.2,0],[6,-.3,.1],[8,.1,.2]])
    for j,c in enumerate(centers):
        pose=pygeometry.Pose();pose.set_origin(c)
        ba.add_rig_instance(str(j),pose,{str(j):'shared'},{str(j):'identity'},True)
    for i,x in enumerate(xyz):
        ba.add_point(str(i),x,True)
        for j,c in enumerate(centers):
            ba.add_point_projection_observation(str(j),str(i),truth.project(x-c),1/1920.)
    ba.set_internal_parameters_prior_sd(*([1e6]*8))
    ba.set_linear_solver_type('DENSE_QR');ba.set_max_num_iterations(80);ba.set_num_threads(2)
    ba.run()
    return before,ba.get_camera('shared').get_parameters_map()


def test_subset_recovers_free_parameters_and_holds_all_others_bit_exact():
    before,after=solve()
    for kind,value in before.items():
        if kind.name not in ('focal','k1'):
            assert after[kind]==value
        else:
            assert abs(after[kind]-value)>1e-3
            target=.72 if kind.name=='focal' else -.035
            assert abs(after[kind]-target)<1e-5


def test_default_brown_aspect_lock_and_fixed_camera_are_preserved():
    before,after=solve('default')
    assert next(v for k,v in before.items() if k.name=='aspect_ratio')==next(v for k,v in after.items() if k.name=='aspect_ratio')
    before,after=solve('fixed')
    assert before==after


def test_invalid_subset_index_rejected():
    b=pybundle.BundleAdjuster();c=pygeometry.Camera.create_perspective(.72,0.,0.)
    b.add_camera('shared',c,c,False)
    with pytest.raises(RuntimeError,match='outside model'):
        b.set_camera_parameters_to_optimize('shared',[99])
