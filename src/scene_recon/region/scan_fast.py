"""Regenerate native fast products from a candidate, without solving SfM again.

Only fixed-calibration candidates are supported. Existing rectified image pixels
are reused read-only; rectified poses, landmarks, NVM and sparse PLY are rebuilt.
This is an experimental derivative, never a production recipe or baseline edit.
"""
from __future__ import annotations
import argparse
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


def run(args):
    from opensfm import dataset
    from opensfm.actions import undistort, export_visualsfm, export_ply
    source = args.run/'sparse/odm_input'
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
        if saved['candidate_sha256'] != sha(candidate) or saved['ortho_sha256'] != sha(Path(saved['ortho'])):
            raise ValueError('Completed fast result changed')
        print('Verified completed fast product', completed, flush=True)
        return
    if target.exists():
        raise ValueError('Partial fast derivative exists; inspect before retrying')
    args.output.mkdir(parents=True, exist_ok=True)
    clone_dataset(source, target, originals)
    shutil.copy2(candidate, target/'opensfm/reconstruction.json')
    data = dataset.DataSet(str(target/'opensfm'))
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
    mission = json.loads((args.run/'mission.json').read_text())['mission']
    mission['execution']['threads'] = 8
    mission['execution']['min_free_gb'] = 50
    print('Rebuilt rectified geometry, NVM and sparse PLY; starting native fast products', flush=True)
    native(target, mission, 'fast')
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
        geometry_unchanged_during_products=True, fixed_camera_rectified_pixels_reused=True,
        rectified_poses_verified=True, ortho=str(ortho), ortho_sha256=sha(ortho),
        raster=dict(width=raster.RasterXSize,height=raster.RasterYSize,
                    geotransform=raster.GetGeoTransform(),projection=raster.GetProjection())))
    print('Completed fast ortho', ortho, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
