from pathlib import Path
import numpy as np
import pytest
from scene_recon.region.odm import command


def test_boundary_only_changes_product_arguments():
    mission={'execution':{'threads':8,'dense_threads':8}}
    dataset=Path('/example/odm_input')
    baseline=command(dataset,mission,'fast')
    changed=command(dataset,mission,'fast',product_boundary_distance=125.)
    assert '--auto-boundary' in baseline
    assert '--auto-boundary' in changed
    assert changed[:-2]==baseline
    assert changed[-2:]==['--auto-boundary-distance','125.0']
    with pytest.raises(ValueError,match='must not change sparse'):
        command(dataset,mission,'sparse',product_boundary_distance=125.)


def test_buffer_contains_initial_area_and_is_translation_invariant():
    from scene_recon.region.scan_fast import containment_buffer
    cameras=np.array([[0,0,10],[100,0,10],[100,100,10],[0,100,10]],float)
    initial=np.array([[-30,0],[100,0],[100,100],[-30,100],[-30,0]],float)
    assert containment_buffer(initial,cameras)==31.
    shifted=cameras+np.array([672000,3478000,0])
    assert containment_buffer(initial+[672000,3478000],shifted)==31.


def test_recorded_boundary_uses_native_camera_origins_and_projected_crs(tmp_path):
    from osgeo import ogr,osr
    from scene_recon.region.scan_fast import boundary_distance
    source=tmp_path/'initial.gpkg';data=ogr.GetDriverByName('GPKG').CreateDataSource(str(source))
    crs=osr.SpatialReference();crs.ImportFromEPSG(32636)
    layer=data.CreateLayer('bounds',crs,ogr.wkbPolygon)
    corners=np.array([[672000.,3478000.],[672100.,3478000.],[672100.,3478100.],[672000.,3478100.],[672000.,3478000.]])
    ring=ogr.Geometry(ogr.wkbLinearRing)
    for x,y in corners:ring.AddPoint_2D(float(x),float(y))
    polygon=ogr.Geometry(ogr.wkbPolygon);polygon.AddGeometry(ring)
    feature=ogr.Feature(layer.GetLayerDefn());feature.SetGeometry(polygon);layer.CreateFeature(feature)
    feature=None;layer=None;data=None
    raw=dict(shots={str(i):dict(rotation=[0.,0.,0.],translation=(-np.r_[xy,10.]).tolist(),gps_dop=.5)
                    for i,xy in enumerate([[30,0],[100,0],[100,100],[30,100]])})
    transform=dict(crs='EPSG:32636',mesh_to_global_utm_translation=[672000,3478000,0])
    assert boundary_distance(source,raw,transform,tmp_path/'boundary.json')==31.
