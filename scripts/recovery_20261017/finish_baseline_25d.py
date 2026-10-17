from pathlib import Path
import json
import subprocess
import sys
import numpy as np
from scene_recon.region import products as p
base=Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v2-20261016')
root=base/'products-work/final-all-observation-final-848915716ccbad5d'
out=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017/baseline-25d-v2')
out.mkdir(exist_ok=True)
if not (out/'mesh-completion.json').exists():
    from opendm import mesh
    cloud=p.read_cloud(root/'dense.ply')
    manifest=json.loads((root/'scene-manifest.json').read_text())
    bounds=json.loads((base/'aoi.json').read_text())['bounds_utm'];origin=manifest['world']['origin_utm']
    inside=(cloud['x']>=bounds[0]-origin[0]-20)&(cloud['x']<=bounds[2]-origin[0]+20)&(cloud['y']>=bounds[1]-origin[1]-20)&(cloud['y']<=bounds[3]-origin[1]+20)
    subset=cloud[inside];mins=np.array([subset[n].min() for n in ['x','y','z']]);shift=np.maximum(0,10-mins);shift[2]=0
    p.write_points(out/'positive-cloud.ply',subset,shift);del subset,inside,cloud
    mesh.create_25dmesh(str(out/'positive-cloud.ply'),str(out/'mesh.ply'),[.45,.66,.9],dsm_resolution=.3,
        depth=11,maxVertexCount=900000,samples=1,available_cores=6,method='gridded',smooth_dsm=True)
    vertices=p.read_cloud(out/'mesh.ply',writable=True)
    for i,n in enumerate(['x','y','z']):vertices[n]-=shift[i]
    vertices.flush();del vertices
    p.dump(out/'mesh-completion.json',{'same_baseline_cloud':True,'AOI_buffer_m':20,'max_vertices':900000,
        'coordinates_restored':True,'mesh_sha256':p.sha(out/'mesh.ply'),'original_25d_texture_failed_at_24g_container_cap':True})
if not (out/'asset-manifest.json').exists():
    p.execute([p.BIN/'texrecon',root/'views.nvm',out/'mesh.ply',out/'model',
        '-d','gmi','-o','gauss_clamping','-t','none','--no_intermediate_results','--num_threads=6',
        '--max_texture_size=4096','--skip_hole_filling','--nadir_mode'],out/'texture.log')
    p.dump(out/'asset-manifest.json',p.validate_mesh_assets(out/'model.obj'))
subprocess.run([sys.executable,str(Path(__file__).with_name('tiled_ortho.py')),'--obj',str(out/'model.obj'),
    '--scene-manifest',str(root/'scene-manifest.json'),'--aoi',str(base/'aoi.json'),
    '--support',str(root/'support.npz'),'--out',str(out/'ortho-tiles')],check=True)
print('Baseline 2.5D completed',flush=True)
