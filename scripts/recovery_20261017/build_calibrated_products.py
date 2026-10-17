"""Explicit capped recovery experiment; never invokes RefineMesh or unbounded ortho."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
from scene_recon.region import products as p

RUN=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017/calibrated-run')
TOOLS=Path(__file__).parent


def main():
    checkpoint=json.loads((RUN/'final-checkpoint.json').read_text())
    mission=json.loads((RUN/'mission-config.json').read_text())
    rows=json.loads((RUN/'rows.json').read_text())
    mission['execution']['threads']=12
    # Explicit separate bounded experiment. This does not impersonate a newly
    # validated full-region probe or silently reuse an old-camera depth map.
    mission['final_depth'].update(resolution_level=0,max_resolution=640,min_resolution=320)
    root,manifest=p.prepare_scene(RUN,checkpoint,rows,mission,'recovery-640')
    p.dump(RUN/'products-location.json',{'work':str(root),'camera_dependency':manifest['dependency_hash']})
    print('Prepared scene',root,flush=True)
    if not (root/'dense-completion.json').exists():
        dimensions=p.depth_dimensions(manifest['width'],manifest['height'],0,640,320)
        plan={'mode':'explicit_capped_recovery_comparison','container_memory_limit_gib':40,
            'effective_dimensions':dimensions,'resolution_level':0,'max_resolution':640,'min_resolution':320,
            'reference_only':{'old_camera_512_native_peak_gib':18.73,'same_camera_probe':False},
            'no_automatic_density_fallback':True,'fresh_depth_for_changed_camera':True}
        p.dump(root/'stereo-policy.json',plan)
        reserve=len(manifest['images'])*dimensions[0]*dimensions[1]*32+30*2**30
        if shutil.disk_usage(root).free < reserve: raise RuntimeError('Insufficient reserved NVMe disk')
        stats=p.execute(p.dense_arguments(root,mission['final_depth'],12,0,640,320),root/'dense.log')
        cloud=p.read_cloud(root/'dense.ply')
        maps=[p.dmap_header(f) for f in root.glob('depth*.dmap') if f.stem[5:].isdigit()]
        if not maps or any((d['w'],d['h'])!=dimensions for d in maps): raise RuntimeError('Depth dimensions mismatch')
        plan['actual_native_result']={**stats,'fused_points':len(cloud),'depth_maps':len(maps)}
        p.dump(root/'stereo-policy.json',plan)
        p.dump(root/'dense-completion.json',{'cloud_sha256':p.sha(root/'dense.ply'),'point_count':len(cloud),**stats})
    else:
        if p.sha(root/'dense.ply')!=json.loads((root/'dense-completion.json').read_text())['cloud_sha256']:
            raise RuntimeError('Dense resume hash mismatch')
        cloud=p.read_cloud(root/'dense.ply')
    deliver=RUN/'deliverables';deliver.mkdir(exist_ok=True)
    if not (root/'support.npz').exists():
        arrays,grid,summary=p.depth_support(root,manifest,RUN,mission,cloud)
    else:
        arrays=dict(np.load(root/'support.npz'));grid=p.aoi_grid(RUN,mission,manifest['world'])
        summary=json.loads((root/'support-summary.json').read_text())
    p.write_support_layers(deliver,arrays,grid)
    if not (deliver/'cloud.laz').exists():p.export_laz(root,manifest,deliver/'cloud.laz')
    # Independent terrain diagnostic only, after camera selection; no fitting.
    with (root/'terrain-diagnostic.log').open('w') as log:
        diagnostic=subprocess.run([sys.executable,str(TOOLS/'compare_terrain.py'),
            '--baseline','/opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v2-20261016/sparse/final-all-observation/reconstruction.json',
            '--candidate',checkpoint['reconstruction_path'],'--aoi',str(RUN/'aoi.json'),
            '--world',str(RUN/'world.json'),'--out',str(deliver/'terrain-diagnostic.json')],stdout=log,stderr=subprocess.STDOUT)
    p.dump(root/'terrain-diagnostic-status.json',{'returncode':diagnostic.returncode,'used_for_calibration_or_selection':False})
    from scipy.spatial.transform import Rotation
    nvm=[]
    for row in manifest['images']:
        q=Rotation.from_matrix(np.array(row['R'])).as_quat()[[3,0,1,2]]
        nvm.append(' '.join(map(str,[row['rectified_path'],row['K'][0][0],*q,*row['center'],0,0])))
    nvm_path=root/'views.nvm';nvm_path.write_text('NVM_V3\n\n'+str(len(nvm))+'\n'+'\n'.join(nvm)+'\n\n0\n\n0\n')
    full=root/'surface-3d';full.mkdir(exist_ok=True)
    mesh_mission=json.loads(json.dumps(mission))
    mesh_mission.setdefault('final_products',{}).update(mesh_projected_separation_px=6.,mesh_max_projected_separation_px=8.,mesh_memory_fraction=.8)
    plan=p.mesh_resource_plan(len(cloud),mesh_mission,available_bytes=30*2**30)
    p.dump(full/'memory-plan.json',plan)
    if not plan['within_budget']:raise RuntimeError('Native graph-cut estimate exceeds 24 GiB allowance inside 40 GiB container')
    if not (full/'mesh-completion.json').exists():
        stats=p.execute([p.BIN/'OpenMVS/ReconstructMesh','--input-file',root/'dense.mvs',
            '--output-file',full/'mesh.mvs','--working-folder',root,'--archive-type','1',
            '--max-threads',12,'--cuda-device','-2','--close-holes','0','--remove-spurious','0',
            '--remove-spikes','0','--smooth','0','--min-point-distance',plan['projected_separation_px'],
            '--target-face-num',2000000,'--crop-to-roi','0'],full/'reconstruct.log')
        vertices=p.read_cloud(full/'mesh.ply')
        if len(vertices)<3:raise RuntimeError('Empty mesh')
        p.dump(full/'mesh-completion.json',{'mesh_sha256':p.sha(full/'mesh.ply'),**stats})
    decision={'accepted':False,'chosen_surface':'mesh.ply','reason':'Optional RefineMesh omitted: previous measured peak 46.15 GiB exceeded safe host budget'}
    p.dump(full/'refinement-decision.json',decision)
    surfaces={}
    for method in ['3d','25d']:
        directory=root/f'surface-{method}';directory.mkdir(exist_ok=True)
        if method=='25d' and not (directory/'mesh-completion.json').exists():
            from opendm import mesh
            # Terrain alternative uses AOI+20m only; full measured LAZ/3D kept.
            bounds=np.array(json.loads((RUN/'aoi.json').read_text())['bounds_utm'])
            origin=np.array(manifest['world']['origin_utm'])
            inside=(cloud['x']>=bounds[0]-origin[0]-20)&(cloud['x']<=bounds[2]-origin[0]+20)&(cloud['y']>=bounds[1]-origin[1]-20)&(cloud['y']<=bounds[3]-origin[1]+20)
            subset=cloud[inside]
            mins=np.array([subset[n].min() for n in ['x','y','z']]);shift=np.maximum(0,10-mins);shift[2]=0
            p.write_points(directory/'positive-cloud.ply',subset,shift);del subset,inside
            mesh.create_25dmesh(str(directory/'positive-cloud.ply'),str(directory/'mesh.ply'),[.45,.66,.9],
                dsm_resolution=.3,depth=11,maxVertexCount=900000,samples=1,available_cores=12,method='gridded',smooth_dsm=True)
            vertices=p.read_cloud(directory/'mesh.ply',writable=True)
            for i,n in enumerate(['x','y','z']):vertices[n]-=shift[i]
            vertices.flush();del vertices
            p.dump(directory/'mesh-completion.json',{'AOI_buffer_m':20,'coordinates_restored':True,'mesh_sha256':p.sha(directory/'mesh.ply')})
        if not (directory/'asset-manifest.json').exists():
            args=[p.BIN/'texrecon',nvm_path,directory/'mesh.ply',directory/'model','-d','gmi','-o','gauss_clamping',
                '-t','none','--no_intermediate_results','--num_threads=12','--max_texture_size=4096','--skip_hole_filling']
            if method=='25d':args.append('--nadir_mode')
            p.execute(args,directory/'texture.log')
            p.dump(directory/'asset-manifest.json',p.validate_mesh_assets(directory/'model.obj'))
        subprocess.run([sys.executable,str(TOOLS/'tiled_ortho.py'),'--obj',str(directory/'model.obj'),
            '--scene-manifest',str(root/'scene-manifest.json'),'--aoi',str(RUN/'aoi.json'),
            '--support',str(root/'support.npz'),'--out',str(root/f'ortho-{method}-tiles')],check=True)
        shutil.copy2(root/f'ortho-{method}-tiles/ortho.tif',deliver/f'ortho_{method}.tif')
        surfaces[method]={'assets':json.loads((directory/'asset-manifest.json').read_text()),
            'mesh_memory_plan':plan if method=='3d' else None,'refinement_decision':decision if method=='3d' else None}
        print('Completed surface and ortho',method,flush=True)
    transform={**manifest['world'],'mesh_coordinates':'local XYZ metres','local_to_crs':'CRS_XYZ = mesh_XYZ + origin_utm'}
    p.dump(deliver/'transform.json',transform)
    with zipfile.ZipFile(deliver/'mesh.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for f in surfaces['3d']['assets']['files']:archive.write(f,Path(f).name)
        archive.write(deliver/'transform.json','transform.json')
        archive.writestr('README.txt','Import model.obj with adjacent textures and MTL. Local metre coordinates; apply origin_utm from transform.json.\n')
    p.dump(deliver/'camera.json',{'model':manifest['camera'],'rectified_K':manifest['rectified_K'],'physical_cameras':1,'pixel_domain':'raw distorted','scene_dependency':manifest['dependency_hash']})
    shutil.copy2(root/'stereo-policy.json',deliver/'stereo-policy.json')
    shutil.copy2(RUN/'calibration-comparison.json',deliver/'calibration-comparison.json')
    if (RUN/'scoped-review.json').exists():shutil.copy2(RUN/'scoped-review.json',deliver/'scoped-review.json')
    p.dump(deliver/'run.json',{'checkpoint':checkpoint,'mission':mission,'support':summary,'world':manifest['world'],
        'product_experiment_source_sha256':p.sha(Path(__file__)),'mesh_resource_policy':plan,'refinement':decision})
    p.report_assets(deliver,summary,surfaces,manifest,arrays,grid)
    with (deliver/'checksums.sha256').open('w') as stream:
        for f in sorted(deliver.iterdir()):
            if f.is_file() and f.name!='checksums.sha256':stream.write(f'{p.sha(f)}  {f.name}\n')
    p.dump(RUN/'products-complete.json',{'deliverables':str(deliver),'work':str(root),'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    print('All products complete',deliver,flush=True)

if __name__=='__main__':main()
