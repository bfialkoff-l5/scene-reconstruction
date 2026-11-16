"""Render and evaluate a native image-refined surface without changing cameras."""
import argparse,json,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
from .schema import atomic_json
from .surface_reconstruction import identity
from .odm import frozen,assert_frozen,clone_dataset,command

def load(p):return json.loads(Path(p).read_text())
def execute(args,root,name,min_free_gib=35):
    if shutil.disk_usage(root).free<min_free_gib*2**30:raise RuntimeError(f'{min_free_gib}GiB free reserve required')
    atomic_json(root/(name+'-command.json'),args)
    with (root/(name+'.log')).open('a') as stream:subprocess.run(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)

def render(cfg,root):
    stage=cfg.get('surface_stage','refined')
    if stage not in ('graphcut','refined'):raise ValueError('Unsupported surface stage')
    receipt=root/'render-complete.json';original=load(root/('graphcut-complete.json' if stage=='graphcut' else 'refine-complete.json'))['mesh']
    if identity(original['path'])!=original:raise ValueError('Original refined surface changed')
    from .surface_aoi import run as bound
    mesh=bound(cfg,root,stage)['mesh']
    if identity(mesh['path'])!=mesh:raise ValueError('Refined surface changed')
    if receipt.exists():
        if load(receipt)['mesh']!=mesh:raise ValueError('Rendered surface differs')
        return
    source=Path(cfg['source_fast']);parent=Path(cfg['source_dense']);
    if not (root/'camera-check.json').exists():
        from .surface_camera_check import check
        native_cfg=load(root/'spec.json');check(root,parent/'opensfm/undistorted/reconstruction.json',native_cfg['native_working_folder'],[stage+'-aoi'])
    expected=frozen(source);assert_frozen(parent,expected);target=root/'render/odm_input';clone_dataset(source,target,expected)
    cached=target/'opensfm/undistorted/openmvs/scene_dense_dense_filtered.ply';cached.parent.mkdir(exist_ok=True,parents=True)
    if not cached.exists():cached.symlink_to((parent/'opensfm/undistorted/openmvs/scene_dense_dense_filtered.ply').resolve())
    folder=target/'odm_meshing';folder.mkdir(exist_ok=True)
    for name in ['odm_mesh.ply','odm_25dmesh.ply']:
        p=folder/name
        if not p.exists():p.symlink_to(Path(mesh['path']))
        if p.resolve()!=Path(mesh['path']).resolve():raise ValueError('Mesh handoff differs')
    # This cloud supplies unchanged georeferencing/boundary metadata only; it is
    # explicitly labeled input-filtered-cloud, never a newly estimated cloud.
    folder=target/'odm_filterpoints';folder.mkdir(exist_ok=True)
    for name in ['point_cloud.ply','point_cloud_stats.json']:
        p=folder/name
        if not p.exists():p.symlink_to((parent/'odm_filterpoints'/name).resolve())
    mission=load(cfg['mission'])['mission'];mission['execution'].update(threads=8,dense_threads=8,memory_gib=40,min_free_gb=35)
    args=command(target,mission,'dense-products');args[args.index('--rerun-from')+1]='mvs_texturing';args+=['--end-with','odm_orthophoto']
    os.environ.update(SCENE_RECON_GPS_DOP='0.5',SCENE_RECON_ROTATION_PRIORS=str(target/'rotation_priors.json'))
    execute(args,root,'render')
    text=(root/'render.log').read_text()
    if any(('running ' in line.lower()) and any(tool in line for tool in ['DensifyPointCloud','PoissonRecon','dem2mesh']) for line in text.splitlines()):raise ValueError('Rendering unexpectedly reran depth or meshing')
    assert_frozen(source,expected);assert_frozen(parent,expected);assert_frozen(target,expected)
    if identity(mesh['path'])!=mesh:raise ValueError('Texturing modified refined geometry')
    package(cfg,root,mesh,stage)

def package(cfg,root,mesh,stage):
    """Package actual native texture/ortho outputs with their source surface identity."""
    target=root/'render/odm_input';receipt=root/'render-complete.json'
    deliver=root/'deliverables';deliver.mkdir(exist_ok=True)
    for src,name in [(target/'odm_orthophoto/odm_orthophoto.tif','ortho.tif'),(target/'odm_georeferencing/odm_georeferenced_model.laz','input-filtered-cloud.laz'),(Path(mesh['path']),stage+'-mesh.ply')]:
        if not (deliver/name).exists():os.link(src.resolve(),deliver/name)
    shutil.copy2(cfg['transform'],deliver/'transform.json')
    from .odm_delivery import clean_obj
    native=target/'odm_texturing';model=native/'odm_textured_model_geo.obj';clean=root/'render/delivered-model.obj';clean_obj(model,clean)
    with zipfile.ZipFile(deliver/'mesh.pending.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(native.iterdir()):
            if p==model:z.write(clean,p.name)
            elif p.is_file() and p.suffix.lower() in ('.mtl','.png','.jpg','.jpeg','.tif'):z.write(p,p.name)
        z.write(deliver/'transform.json','transform.json')
    with zipfile.ZipFile(deliver/'mesh.pending.zip') as z:
        if z.testzip() is not None:raise ValueError('Corrupt mesh archive')
    (deliver/'mesh.pending.zip').replace(deliver/'mesh.zip')
    (deliver/'README.txt').write_text(f'ortho.tif and mesh.zip start from the SAME {stage} full 3D surface. Native texturing can retain different visible face subsets. Cameras/calibration unchanged. {stage}-mesh.ply is untextured local geometry; transform.json supplies UTM translation. input-filtered-cloud.laz is the REUSED previous native filtered cloud for provenance/boundary review; it is NOT the new surface or a new cloud. Original images and reconstruction remain unchanged. No independently surveyed height accuracy claim.\n')
    atomic_json(receipt,dict(mesh=mesh,surface_stage=stage,same_input_geometry_for_mesh_and_ortho=True,cloud_role='Reused input filtered cloud, not refined geometry',files={p.name:identity(p) for p in deliver.iterdir() if p.is_file()}))

def evaluate(cfg,root):
    from .surface_check import run as check
    from .photo_surface_pair import run as photo
    latest=Path(cfg['source_dense']);accepted=Path(cfg['accepted_dense']);geometry=str(latest/'opensfm/reconstruction.json');transform=cfg['transform'];products=[]
    stage=cfg.get('surface_stage','refined')
    for label,mesh,rec,tf in [('control',latest/'odm_meshing/odm_mesh.ply',geometry,transform),('graphcut',root/'graphcut-aoi.ply',geometry,transform),('candidate',root/(stage+'-aoi.ply'),geometry,transform),('accepted',accepted/'odm_meshing/odm_mesh.ply',str(accepted/'opensfm/reconstruction.json'),cfg['accepted_transform'])]:
        folder=Path(rec).parent;products.append(dict(id=label,mesh=str(mesh),geometry=rec,transform=tf,rectified=str(folder/'undistorted/reconstruction.json'),images=str(folder/'undistorted/images')))
    products=cfg.get('evaluation_products',products)
    manifest=dict(controls=cfg['controls'],products=products,comparisons=cfg.get('comparisons',[['control','graphcut'],['control','candidate'],['graphcut','candidate'],['accepted','candidate']]));atomic_json(root/'surface-inputs.json',manifest)
    if not (root/'surface-check.json').exists():check(argparse.Namespace(manifest=root/'surface-inputs.json',output=root/'surface-check.json'))
    atomic_json(root/'photo-surface-inputs.json',manifest)
    if not (root/'photo-surface-check.json').exists():photo(argparse.Namespace(manifest=root/'photo-surface-inputs.json',sample=Path(cfg['photo_sample']),output=root/'photo-surface-check.json'))
    windows=load(cfg['windows']);reference=next(p for p in windows['products'] if p['id']=='reference');windows['products']=cfg.get('ortho_products',[reference,dict(id='control',label='Accepted terrain-prior DENSE',kind='dense',path=str(accepted/'odm_orthophoto/odm_orthophoto.tif')),dict(id='previous',label='Previous expanded DENSE',kind='dense',path=str(latest/'odm_orthophoto/odm_orthophoto.tif')),dict(id='candidate',label='Graph-cut + photographic refinement',kind='dense',path=str(root/'deliverables/ortho.tif'))]);atomic_json(root/'ortho-inputs.json',windows)
    execute([sys.executable,cfg['review_script'],'--manifest',str(root/'ortho-inputs.json'),'--output',str(root/'review')],root,'bounded-review')
    atomic_json(root/'evaluation-complete.json',dict(surface=identity(root/'surface-check.json'),photo=identity(root/'photo-surface-check.json'),review=str(root/'review'),metrics_apply_to='Actual full3D surfaces; ortho rendered from the same refined surface',accepted_assets_unchanged=True))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['render','evaluate']);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();globals()[a.stage](load(a.spec),a.output)
if __name__=='__main__':main()
