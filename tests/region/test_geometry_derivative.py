from copy import deepcopy
import pytest
from scene_recon.region.geometry_derivative import verify_point_subset


def inputs():
    parent=dict(cameras={'c':{'focal':1.}},shots={'s':dict(camera='c',rotation=[0.,0.,0.],translation=[1.,2.,3.])},points={'a':dict(coordinates=[1.,2.,3.]),'b':dict(coordinates=[4.,5.,6.])})
    child=deepcopy(parent);del child['points']['b']
    return parent,child,dict(points_before=2,points_after=1,points_removed=1)


def test_subset_allowed_and_serialization_roundoff_tolerated():
    parent,child,report=inputs();child['shots']['s']['rotation'][0]=1e-16
    assert verify_point_subset(parent,child,report)['exported_points']==1


@pytest.mark.parametrize('change',['camera','pose','point','count'])
def test_changed_parameters_and_false_counts_rejected(change):
    parent,child,report=inputs()
    if change=='camera':child['cameras']['c']['focal']=1.01
    if change=='pose':child['shots']['s']['translation'][0]+=1.
    if change=='point':child['points']['a']['coordinates'][0]+=1.
    if change=='count':report['points_removed']=0
    with pytest.raises(ValueError):verify_point_subset(parent,child,report)
