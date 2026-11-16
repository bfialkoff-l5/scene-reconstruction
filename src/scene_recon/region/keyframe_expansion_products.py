"""Native products and paired review for verified keyframe expansion.

Uses the unchanged bounded native depth recipe, fixed shared refined calibration,
SCAN XY and weak terrain Z. All products live in a new experiment directory.
"""
import argparse,json,shutil,os,time
from pathlib import Path
import numpy as np
from .keyframe_expansion import load,receipt
from .schema import atomic_json
from .scan_controls import sha


def exports(spec,root):
    from opensfm import dataset,undistort,io
    from opensfm.actions import export_visualsfm,export_ply
    from opensfm.actions.export_geocoords import _get_transformation
    from .scan_fast import apply_affine
    import pyproj
    cfg=load(spec);run=root/'selected-run';target=run/'sparse/odm_input';sfm=target/'opensfm'
    if (root/'exports.json').exists():print('Verified initial native exports',flush=True);return
    data=dataset.DataSet(str(sfm));rec=data.load_reconstruction()[0];rows=load(run/'rows.json');transform=load(cfg['transform']);origin=np.array(transform['mesh_to_global_utm_translation']);original=Path(cfg['baseline'])/'sparse/odm_input';photos0=load(original/'images.json');photoindex={p['filename']:p for p in photos0};template=photos0[0];photos=[];project=pyproj.Transformer.from_crs('EPSG:32636','EPSG:4326',always_xy=True)
    for r in rows:
        if r['name'] in photoindex:photo=photoindex[r['name']]
        else:
            longitude,latitude=project.transform(*r['center_utm'][:2]);photo=dict(template,filename=r['name'],latitude=latitude,longitude=longitude,altitude=r['center_utm'][2],gps_xy_stddev=.5,gps_z_stddev=.5)
        photos.append(photo)
    atomic_json(target/'images.json',photos);(target/'img_list.txt').write_text(''.join(p['filename']+'\n' for p in photos));geo=target/'odm_georeferencing';geo.mkdir(exist_ok=True);header=f'WGS84 UTM 36N\n{origin[0]:.0f} {origin[1]:.0f}\n';(geo/'odm_georeferencing_model_geo.txt').write_text(header);(geo/'coords.txt').write_text(header+''.join(' '.join(map(str,np.array(r['center_utm'])-origin))+'\n' for r in rows))
    enu=io.reconstructions_from_json(io.reconstructions_to_json([rec]))[0];affine=_get_transformation(data.load_reference(),pyproj.Proj(transform['crs']),origin[:2]);apply_affine(enu,np.linalg.inv(affine));data.save_reconstruction([enu],'reconstruction.topocentric.json')
    restored=data.load_reconstruction('reconstruction.topocentric.json')[0];apply_affine(restored,affine)
    for name in rec.shots:np.testing.assert_allclose(restored.shots[name].pose.get_origin(),rec.shots[name].pose.get_origin(),atol=1e-7,rtol=0)
    udata=data.undistorted_dataset();mapping=undistort.undistort_reconstruction(data.load_tracks_manager(),rec,data,udata);newrect=udata.load_undistorted_reconstruction()[0];oldrect=dataset.DataSet(cfg['fitted_dataset']).undistorted_dataset().load_undistorted_reconstruction()[0]
    if {k:list(v.get_parameters_values()) for k,v in newrect.cameras.items()}!={k:list(v.get_parameters_values()) for k,v in oldrect.cameras.items()}:raise ValueError('Cannot reuse rectified pixels for a changed camera')
    images=sfm/'undistorted/images';images.mkdir(exist_ok=True);reused=0;generated=0
    for name,subshots in mapping.items():
        for subshot in subshots:
            source=Path(cfg['fitted_dataset'])/'undistorted/images'/subshot.id;dest=images/subshot.id
            if source.exists() and not dest.exists():dest.symlink_to(source.resolve());reused+=1
        if not all((images/subshot.id).exists() for subshot in subshots):undistort.undistort_image_and_masks((rec.shots[name],subshots,data,udata,None));generated+=1
    undistort.dump_camera_mapping_cache(str(sfm/'camera_mappings.npz'));export_visualsfm.run_dataset(data,points=True,image_list=None);export_ply.run_dataset(data,no_cameras=True,no_points=False,depthmaps=False,point_num_views=True)
    receipt(root,'exports',dict(reused_rectified_images=reused,new_rectified_images=generated,rectified_calibration_verified=True,pose_coordinate_roundtrip_verified=True,shared_camera_count=len(rec.cameras),input_geometry_sha256=sha(sfm/'reconstruction.json')))


def bundle(spec,root):
    from .scan_bundle import run
    cfg=load(spec);runpath=root/'selected-run';baseline=runpath/'sparse/odm_input/opensfm/reconstruction.json';anchors=load(cfg['anchors']);old_hash=anchors['inputs']['geometry_sha256'];anchors['inputs']['geometry_sha256']=sha(baseline);anchors['keyframe_expansion_provenance']=dict(original_anchor_geometry_sha256=old_hash,source_sha256=sha(Path(cfg['anchors'])),coordinates_and_observations_unchanged=True)
    current=load(baseline)[0];missing=[a['point_id'] for a in anchors['anchors'] if a['point_id'] not in current['points']]
    if missing:raise ValueError('An established SCAN anchor was lost: '+str(missing[:10]))
    atomic_json(root/'anchors.json',anchors)
    args=argparse.Namespace(run=runpath,audit=Path(cfg['audit']),output=root/'bundle',mode='scan-xy',iterations=200,photo_weighting='uniform',camera_policy=None,warm_start=True,terrain_gpkg=Path('/terrain/israelDTM.gpkg'),terrain_sigma_z_m=10.,terrain_height_offset_m=0.,landmark_anchors=root/'anchors.json',anchor_representation='latent')
    run(args)
    result=load(root/'bundle/result.json')
    if not result['eligible_for_quality_screen']:raise ValueError('Joint geometry did not converge')
    receipt(root,'bundle-complete',dict(geometry_sha256=result['candidate_sha256'],solver=result['solver'],registered_images=result['registered_cameras'],shared_camera_unchanged=result['shared_camera_unchanged']))


def fast(spec,root):
    from .scan_fast import run
    args=argparse.Namespace(run=root/'selected-run',candidate=root/'bundle',output=root/'fast',boundary_source=Path(load(spec)['boundary']),export_fitted_graph=True)
    run(args)
    receipt(root,'fast-complete',dict(ortho=load(root/'fast/result.json')['ortho'],geometry_rebuilt_from_joint_bundle=True))


def dense(spec,root):
    from .odm import products,frozen,assert_frozen
    from .odm_delivery import package
    cfg=load(spec);source=root/'fast/odm_input';product=root/'products';product.mkdir(exist_ok=True);mission=load(root/'selected-run/mission.json')['mission'];ba=load(root/'bundle/result.json');hashes=frozen(source);solved=dict(dataset=str(source),frozen_sha256=hashes,metrics=dict(kind='Verified per-area keyframe expansion',registered_images=ba['registered_cameras'],joint_bundle=ba['after_image'],scan=ba['after_scan']),height_constraints=ba['settings']['terrain_height_prior'])
    if not (root/'depth-complete.json').exists():
        result=products(product,solved,mission,'depth');receipt(root,'depth-complete',result)
    if not (root/'dense-products-complete.json').exists():
        result=products(product,solved,mission,'dense-products');receipt(root,'dense-products-complete',result)
    (product/'inputs').mkdir(exist_ok=True)
    for name in ('frames.json','camera-seed.json'):shutil.copy2(root/'selected-run/inputs'/name,product/'inputs'/name)
    (product/'sparse').mkdir(exist_ok=True)
    if not (product/'sparse/odm_input').exists():(product/'sparse/odm_input').symlink_to(source,target_is_directory=True)
    atomic_json(product/'sparse/sparse-review.json',solved['metrics']);solved['dataset']=str(product/'sparse/odm_input')
    if not (root/'delivery-complete.json').exists():
        package(product,dict(dataset=str(source)),dict(dataset=str(product/'dense/odm_input')),solved,mission);receipt(root,'delivery-complete',dict(files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (product/'deliverables').iterdir() if p.is_file()}))
    assert_frozen(source,hashes);assert_frozen(product/'dense/odm_input',hashes)


def evaluate(spec,root):
    from .surface_check import run as check
    import subprocess,sys
    cfg=load(spec);new=root/'products/dense/odm_input';old=Path(cfg['fitted_dataset']).parent
    manifest=dict(controls=str(Path(cfg['audit'])/'controls.json.gz'),products=[dict(id='control',geometry=str(old/'opensfm/reconstruction.json'),mesh=str(old/'odm_meshing/odm_25dmesh.ply'),transform=cfg['transform']),dict(id='candidate',geometry=str(new/'opensfm/reconstruction.json'),mesh=str(new/'odm_meshing/odm_25dmesh.ply'),transform=str(root/'products/deliverables/transform.json'))],comparisons=[['control','candidate']]);atomic_json(root/'surface-inputs.json',manifest)
    check(argparse.Namespace(manifest=root/'surface-inputs.json',output=root/'surface-check.json'))
    productspec=load(cfg['windows']);productspec['products']=[next(p for p in productspec['products'] if p['id']=='reference'),dict(id='control',label='Current best: terrain prior DENSE',kind='dense',path=str(old/'odm_orthophoto/odm_orthophoto.tif')),dict(id='candidate',label='Verified keyframe expansion DENSE',kind='dense',path=str(new/'odm_orthophoto/odm_orthophoto.tif'))];atomic_json(root/'product-inputs.json',productspec)
    subprocess.run([sys.executable,'/experiment/scripts/review-ortho-products.py','--manifest',str(root/'product-inputs.json'),'--output',str(root/'review')],check=True,cwd=root)
    from .photo_surface_pair import run as photo_check
    for product in manifest['products']:
        folder=Path(product['geometry']).parent
        product.update(rectified=str(folder/'undistorted/reconstruction.json'),images=str(folder/'undistorted/images'))
    atomic_json(root/'photo-surface-inputs.json',manifest)
    photo_check(argparse.Namespace(manifest=root/'photo-surface-inputs.json',sample=Path(cfg['photo_sample']),output=root/'photo-surface-check.json'))
    receipt(root,'evaluation-complete',dict(surface=str(root/'surface-check.json'),review=str(root/'review/manifest.json'),accepted_reconstruction_untouched=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['exports','bundle','fast','dense','evaluate']);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();globals()[a.stage](a.spec,a.output)
if __name__=='__main__':main()
