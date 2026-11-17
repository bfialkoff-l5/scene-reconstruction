"""Regenerate native fast products from a candidate, without solving SfM again.

Only fixed-calibration candidates are supported. Existing rectified image pixels
are reused read-only; rectified poses, landmarks, NVM and sparse PLY are rebuilt.
This is an experimental derivative, never a production recipe or baseline edit.
"""
from __future__ import annotations
import argparse
import os
import json
from pathlib import Path
import shutil

import numpy as np

from .odm import clone_dataset, frozen, native
from .scan_controls import sha
from .schema import atomic_json


def apply_affine(rec, affine):
    """Preserve centers before changing rotations; native setters share pose state."""
    a, b = affine[:3, :3], affine[:3, 3]
    u, _, vt = np.linalg.svd(a)
    rotation = u @ vt
    for shot in rec.shots.values():
        center = np.array(shot.pose.get_origin())
        old_rotation = np.array(shot.pose.get_rotation_matrix())
        shot.pose.set_rotation_matrix(old_rotation @ rotation.T)
        shot.pose.set_origin(a @ center + b)
    for point in rec.points.values():
        point.coordinates = a @ point.coordinates + b


def require_safe_pixel_cache(source, private):
    if not private and os.access(Path(source)/'opensfm/undistorted/images',os.W_OK):
        raise ValueError('Shared rectified pixels require a read-only source mount or --private-rectified-images')

def run(args):
    from opensfm import dataset
    from opensfm.actions import undistort, export_visualsfm, export_ply
    source = args.run/'sparse/odm_input'
    boundary_source=getattr(args,'boundary_source',None)
    boundary_hash=sha(boundary_source) if boundary_source is not None else None
    fitted_export=getattr(args,'export_fitted_graph',False)
    private_pixels=getattr(args,'private_rectified_images',False)
    require_safe_pixel_cache(source,private_pixels)
    candidate = args.candidate/'reconstruction.json'
    result = json.loads((args.candidate/'result.json').read_text())
    if result['candidate_sha256'] != sha(candidate):
        raise ValueError('Candidate does not match completed BA receipt')
    if not result['shared_camera_unchanged']:
        raise ValueError('Calibration-changing candidate requires fresh rectified images; fixed-camera fast adapter cannot reuse baseline pixels')
    originals = frozen(source)
    if originals['reconstruction.json'] != result['inputs']['baseline_sha256']:
        raise ValueError('Candidate baseline mismatch')
    target = args.output/'odm_input'
    completed = args.output/'result.json'
    if completed.exists():
        saved = json.loads(completed.read_text())
        if bool(saved.get('private_rectified_images',False))!=private_pixels:raise ValueError('Completed rectified cache policy differs')
        if saved['candidate_sha256'] != sha(candidate) or saved.get('boundary_source_sha256')!=boundary_hash or bool(saved.get('fitted_export'))!=fitted_export or saved['ortho_sha256'] != sha(Path(saved['ortho'])):
            raise ValueError('Completed fast result changed')
        print('Verified completed fast product', completed, flush=True)
        return
    if target.exists():
        raise ValueError('Partial fast derivative exists; inspect before retrying')
    args.output.mkdir(parents=True, exist_ok=True)
    clone_dataset(source, target, originals)
    private_pixel_hashes={}
    if private_pixels:
        images=target/'opensfm/undistorted/images'
        if not images.is_symlink():raise ValueError('Expected shared rectified cache before isolation')
        parent_images=images.resolve();pending=images.with_name('images.private-pending')
        shutil.copytree(parent_images,pending,symlinks=False)
        private_pixel_hashes={p.name:sha(p) for p in pending.iterdir() if p.is_file()}
        images.unlink();pending.rename(images)
        atomic_json(args.output/'rectified-inputs.json',dict(source=str(parent_images),sha256=private_pixel_hashes))
    shutil.copy2(candidate, target/'opensfm/reconstruction.json')
    data = dataset.DataSet(str(target/'opensfm'))
    export_report=None
    if fitted_export:
        from .fitted_export import apply_fitted_export
        from .scan_controls import main_component
        baseline=dataset.DataSet(str(source/'opensfm'))
        base_rec=baseline.load_reconstruction()[0]
        names=main_component(args.run,set(base_rec.shots))
        camera_snapshot=json.loads((target/'opensfm/reconstruction.json').read_text())[0]
        export_report=apply_fitted_export(data,baseline,names,result['graph'],
            baseline.config['triangulation_min_ray_angle'])
        after=json.loads((target/'opensfm/reconstruction.json').read_text())[0]
        if after['cameras']!=camera_snapshot['cameras'] or set(after['shots'])!=set(camera_snapshot['shots']):
            raise ValueError('Fitted export changed cameras or shot membership')
        for name,shot in after['shots'].items():
            before=camera_snapshot['shots'][name]
            np.testing.assert_allclose(shot['rotation'],before['rotation'],atol=1e-12,rtol=0.)
            np.testing.assert_allclose(shot['translation'],before['translation'],atol=1e-10,rtol=0.)
            if {k:v for k,v in shot.items() if k not in ('rotation','translation')}!={k:v for k,v in before.items() if k not in ('rotation','translation')}:
                raise ValueError('Fitted export changed shot metadata')
        for point,value in after['points'].items():
            if value!=camera_snapshot['points'][point]:raise ValueError('Fitted export changed retained point geometry')
        atomic_json(args.output/'fitted-export.json',export_report)
    # ODM traverses earlier stages even with --rerun-from. A consistent ENU
    # snapshot prevents it applying the UTM conversion to already-UTM geometry.
    # Rebuild this file from the candidate using the inverse native transform.
    import pyproj
    from opensfm.actions.export_geocoords import _get_transformation
    origin = json.loads((args.run/'deliverables/transform.json').read_text())['mesh_to_global_utm_translation']
    affine = _get_transformation(data.load_reference(), pyproj.Proj('EPSG:32636'), origin[:2])
    enu = data.load_reconstruction()[0]
    apply_affine(enu, np.linalg.inv(affine))
    data.save_reconstruction([enu], 'reconstruction.topocentric.json')
    roundtrip = data.load_reconstruction('reconstruction.topocentric.json')[0]
    apply_affine(roundtrip, affine)
    original = data.load_reconstruction()[0]
    for name, shot in original.shots.items():
        np.testing.assert_allclose(roundtrip.shots[name].pose.get_origin(), shot.pose.get_origin(), atol=1e-7)
        np.testing.assert_allclose(roundtrip.shots[name].pose.get_rotation_matrix(), shot.pose.get_rotation_matrix(), atol=1e-6)
    before_rect = data.undistorted_dataset().load_undistorted_reconstruction()[0]
    rect_cameras = {k: list(v.get_parameters_values()) for k,v in before_rect.cameras.items()}
    undistort.run_dataset(data, skip_images=True)
    rect = data.undistorted_dataset().load_undistorted_reconstruction()[0]
    if {k:list(v.get_parameters_values()) for k,v in rect.cameras.items()} != rect_cameras:
        raise ValueError('Rectified calibration changed; cannot reuse image pixels')
    rec = data.load_reconstruction()[0]
    for name, shot in rec.shots.items():
        rect_shot = rect.shots[name+'.tif']
        np.testing.assert_allclose(rect_shot.pose.get_origin(), shot.pose.get_origin(), atol=1e-8)
        np.testing.assert_allclose(rect_shot.pose.get_rotation_matrix(), shot.pose.get_rotation_matrix(), atol=1e-8)
    export_visualsfm.run_dataset(data, points=True, image_list=None)
    export_ply.run_dataset(data, no_cameras=True, no_points=False, depthmaps=False, point_num_views=True)
    inputs = {p:sha(target/'opensfm'/p) for p in ('reconstruction.json','reconstruction.topocentric.json',
        'undistorted/reconstruction.json','undistorted/reconstruction.nvm','reconstruction.ply')}
    if fitted_export:
        inputs.update({p:sha(target/'opensfm'/p) for p in ('tracks.csv','undistorted/tracks.csv')})
    mission = json.loads((args.run/'mission.json').read_text())['mission']
    mission['execution']['threads'] = 8
    mission['execution']['min_free_gb'] = 50
    product_boundary_distance=None
    if boundary_source is not None:
        transform=json.loads((args.run/'deliverables/transform.json').read_text())
        raw=json.loads(candidate.read_text())[0]
        product_boundary_distance=boundary_distance(boundary_source,raw,transform,args.output/'initial-region-boundary.json')
    print('Rebuilt rectified geometry, NVM and sparse PLY; starting native fast products', flush=True)
    native(target, mission, 'fast',product_boundary_distance=product_boundary_distance)
    pixel_checks={}
    if private_pixels:
        import cv2
        for name,digest in private_pixel_hashes.items():
            original=parent_images/name;candidate_image=images/name
            if sha(original)!=digest:raise ValueError('Original source pixels changed: '+name)
            identical_bytes=sha(candidate_image)==digest
            if not identical_bytes:
                original_pixels=cv2.imread(str(original),cv2.IMREAD_UNCHANGED);output_pixels=cv2.imread(str(candidate_image),cv2.IMREAD_UNCHANGED)
                if original_pixels is None or output_pixels is None or not np.array_equal(original_pixels,output_pixels):raise ValueError('Fixed-camera rectified pixels changed: '+name)
            pixel_checks[name]=dict(identical_bytes=identical_bytes,decoded_pixels_verified=True)
        atomic_json(args.output/'rectified-pixel-check.json',pixel_checks)
    if {p:sha(target/'opensfm'/p) for p in inputs} != inputs:
        raise ValueError('Fast stage changed candidate geometry')
    if frozen(source) != originals:
        raise ValueError('Immutable baseline changed')
    ortho = target/'odm_orthophoto/odm_orthophoto.tif'
    from osgeo import gdal
    raster = gdal.Open(str(ortho))
    if raster is None or raster.RasterXSize == 0:
        raise ValueError('Invalid orthophoto')
    atomic_json(completed, dict(candidate_sha256=sha(candidate), baseline_sha256=originals,
        fitted_export=export_report,
        boundary_source_sha256=boundary_hash,
        boundary_policy='Native buffer derived to contain initial automatic region' if boundary_source else 'Native camera-center auto-boundary',
        product_boundary_distance=product_boundary_distance,
        geometry_unchanged_during_products=True, fixed_camera_rectified_pixels_reused=True,
        private_rectified_images=private_pixels,private_pixel_checks=len(pixel_checks),
        rectified_poses_verified=True, ortho=str(ortho), ortho_sha256=sha(ortho),
        raster=dict(width=raster.RasterXSize,height=raster.RasterYSize,
                    geotransform=raster.GetGeoTransform(),projection=raster.GetProjection())))
    print('Completed fast ortho', ortho, flush=True)


def containment_buffer(initial_vertices,camera_centers):
    """Native convex camera hull buffer sufficient to contain every initial vertex."""
    import cv2
    initial_vertices=np.asarray(initial_vertices,dtype=float)
    camera_centers=np.asarray(camera_centers,dtype=float)
    pivot=np.median(camera_centers[:,:2],axis=0)
    hull=cv2.convexHull((camera_centers[:,:2]-pivot).astype(np.float32))
    if len(hull)<3:raise ValueError('Need three noncollinear cameras for a product boundary')
    required=max(0.,max(-cv2.pointPolygonTest(hull,tuple(map(float,p-pivot)),True) for p in initial_vertices[:,:2]))
    return float(np.ceil(required)+1.) # One metre covers coordinate/curve discretization.


def boundary_distance(source,raw,transform,target):
    """Preserve initial coverage using the supported native buffer option."""
    from osgeo import ogr,osr
    from opendm.shots import get_origin
    data=ogr.Open(str(source));layer=data.GetLayer()
    if layer.GetFeatureCount()!=1:raise ValueError('Expected one initial region boundary')
    feature=layer.GetNextFeature();geometry=feature.GetGeometryRef().Clone()
    if geometry.GetGeometryName()!='POLYGON':raise ValueError('Expected polygon region boundary')
    src=layer.GetSpatialRef().Clone();dst=osr.SpatialReference();dst.SetFromUserInput(transform['crs'])
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if geometry.Transform(osr.CoordinateTransformation(src,dst))!=0:raise ValueError('Boundary projection failed')
    vertices=np.array(geometry.GetGeometryRef(0).GetPoints())[:,:2]
    origin=np.array(transform['mesh_to_global_utm_translation'])
    cameras=np.array([get_origin(s)+origin for s in raw['shots'].values() if s.get('gps_dop',999999)<999999])
    distance=containment_buffer(vertices,cameras)
    points=ogr.Geometry(ogr.wkbMultiPoint)
    for c in cameras:
        point=ogr.Geometry(ogr.wkbPoint);point.AddPoint_2D(float(c[0]),float(c[1]));points.AddGeometry(point)
    hull=points.ConvexHull()
    for _ in range(8):
        if hull.Buffer(distance).Contains(geometry):break
        distance+=max(1.,float(np.ceil(distance*.001)))
    else:raise ValueError('Could not verify initial-region containment with the native buffer')
    atomic_json(target,dict(source=str(source),source_sha256=sha(source),buffer_m=distance,
        initial_vertices_global_utm=vertices.tolist(),native_camera_count=len(cameras),native_buffer_containment_verified=True,
        policy='Derive native camera-hull buffer large enough to contain the initial automatic region, before point filtering and meshing. No hand-selected polygon or geometry correction. Exterior area may grow and requires support review.'))
    return distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--boundary-source',type=Path,help='Recorded initial reconstruction boundary GPKG; experimental product-only policy')
    parser.add_argument('--private-rectified-images',action='store_true',help='Isolate rectified cache before ODM; verify original and decoded output pixels afterward')
    parser.add_argument('--export-fitted-graph',action='store_true',help='Experimental faithful graph export plus native triangulation-angle screen')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
