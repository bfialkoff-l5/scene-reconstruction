"""Native external-cost texturing ablation, preserving the entire fitted surface."""
import argparse,json,re,shlex,shutil,subprocess,time,os
from pathlib import Path
from .surface_reconstruction import identity
from .surface_products import package
from .schema import atomic_json
from .odm import frozen,assert_frozen,clone_dataset
from .texture_costs import run as reweight

def run(cfg,root,costs_only=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);base=Path(cfg['texture_base']);source=base/'render/odm_input';fast=Path(cfg['source_fast']);target=root/'render/odm_input';expected=frozen(fast)
    source_mesh=identity(source/'odm_meshing/odm_mesh.ply');source_rec=identity(source/'opensfm/undistorted/reconstruction.json')
    if (root/'render-complete.json').exists():
        old=json.loads((root/'render-complete.json').read_text())
        if old['mesh']!=source_mesh:raise ValueError('Existing texture output belongs to another surface')
        assert_frozen(fast,expected);assert_frozen(target,expected);return
    clone_dataset(fast,target,expected)
    for folder in ['odm_georeferencing','odm_meshing']:
        (target/folder).mkdir(exist_ok=True)
        for p in (source/folder).iterdir():
            dst=target/folder/p.name
            if p.is_file() and not dst.exists():dst.symlink_to(p.resolve())
    for folder in ['odm_texturing','odm_texturing_25d','odm_orthophoto']:(target/folder).mkdir(exist_ok=True)
    text=re.sub(r'\x1b\[[0-9;]*m','',(base/'render.log').read_text())
    commands=[shlex.split(line.split('running ',1)[1]) for line in text.splitlines() if '[INFO]' in line and 'running ' in line]
    texture=[c for c in commands if c[0].endswith('/texrecon')]
    if len(texture)!=2:raise ValueError('Expected separate native full3D and nadir texture commands')
    scratch=Path(cfg['texture_scratch']);scratch.mkdir(parents=True,exist_ok=True)
    def execute(args,name):
        atomic_json(root/(name+'-command.json'),args)
        with (root/(name+'.log')).open('a') as stream:subprocess.run(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    for original in texture:
        folder='odm_texturing_25d' if '--nadir_mode' in original else 'odm_texturing';stage='nadir' if '--nadir_mode' in original else 'full3d';baseline=scratch/stage/'control';baseline.parent.mkdir(parents=True,exist_ok=True)
        if costs_only and stage!=costs_only:continue
        cmd=[c for c in original if c!='--no_intermediate_results'];cmd[3]=str(baseline)
        cmd=[('--num_threads=8' if c.startswith('--num_threads=') else c) for c in cmd]
        costs=Path(str(baseline)+'_data_costs.spt');native_receipt=root/(stage+'-native-costs.json')
        if native_receipt.exists():
            old=json.loads(native_receipt.read_text())
            if old['command']!=cmd or old['mesh']!=source_mesh or identity(costs)!=old['costs']:raise ValueError('Native cached costs changed')
        else:
            execute(cmd,stage+'-native');atomic_json(native_receipt,dict(command=cmd,costs=identity(costs),mesh=source_mesh))
        if costs_only:return
        config=dict(costs=str(costs),mesh=original[2],nvm=original[1],rectified=str(source/'opensfm/undistorted/reconstruction.json'),scratch=str(scratch/stage));atomic_json(root/(stage+'-quality-spec.json'),config);result=reweight(config,root/(stage+'-quality'))
        # Keep the small native face/view labeling for attribution; loading an
        # external SPT does not write another copy of the large cost matrix.
        weighted=[c for c in original if c!='--no_intermediate_results'];weighted[3]=str(target/folder/'odm_textured_model_geo');weighted+=['-D',result['output']['path']]
        receipt=root/(stage+'-texture-complete.json')
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['command']!=weighted or identity(old['obj']['path'])!=old['obj']:raise ValueError('Weighted texture output changed')
        else:
            execute(weighted,stage+'-weighted');labeling=Path(weighted[3]+'_labeling.vec')
            if labeling.stat().st_size!=result['faces']*8:raise ValueError('Unexpected native uint64 face-labeling size')
            atomic_json(receipt,dict(command=weighted,obj=identity(Path(weighted[3]+'.obj')),labeling=identity(labeling)))
    render=next(c for c in commands if c[0].endswith('/odm_orthophoto'));render=[v.replace(str(source),str(target)) for v in render]
    ortho=target/'odm_orthophoto/odm_orthophoto.tif';original=ortho.with_name('odm_orthophoto.original.tif')
    if not original.exists():
        execute(render,'ortho');ortho.replace(original)
    if not ortho.exists():
        warp=next(c for c in commands if Path(c[0]).name=='gdalwarp');warp=[v.replace(str(source),str(target)) for v in warp];warp[0]='/code/SuperBuild/install/bin/gdalwarp';execute(warp,'cutline')
    assert_frozen(fast,expected);assert_frozen(source,expected);assert_frozen(target,expected)
    if identity(source/'odm_meshing/odm_mesh.ply')!=source_mesh or identity(source/'opensfm/undistorted/reconstruction.json')!=source_rec:raise ValueError('Original texture geometry/cameras changed')
    package(cfg,root,source_mesh,'texture-policy')
    atomic_json(root/'texture-policy-complete.json',dict(source_mesh=source_mesh,source_rectified=source_rec,geometry_changed=False,policy='Nonphysical face/image projections excluded uniformly; valid native visibility/angular scores reweighted by relative projected resolution and local sharpness through SPT0.2; stock engine unchanged'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--costs-only',choices=['nadir','full3d']);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output,a.costs_only)
if __name__=='__main__':main()
