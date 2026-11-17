"""Optional native camera-aware surface reconstruction of an existing MVS scene.

Runs inside the pinned native engine. Source cameras, depth maps and accepted
products are read-only inputs. Native image evidence, not a point-cloud cleanup
or a scalar height correction, refines the delivered surface.
"""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
from .schema import atomic_json

ENGINE=Path('/code/SuperBuild/install/bin/OpenMVS')

def identity(path):
    p=Path(path);h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())

def run(stage,spec,root):
    cfg=json.loads(Path(spec).read_text());root=Path(root);root.mkdir(exist_ok=True,parents=True)
    source=Path(cfg['scene']);geometry=Path(cfg['geometry']);signature=dict(scene=identity(source),geometry=identity(geometry),config=cfg)
    receipt=root/(stage+'-complete.json')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['inputs']!=signature:raise ValueError('Completed surface inputs changed')
        if identity(old['mesh']['path'])!=old['mesh']:raise ValueError('Completed mesh changed')
        print('Verified completed',stage,flush=True);return
    if stage=='graphcut':
        output=root/'graphcut.mvs'
        constant=cfg.get('mesh_constant_weight',True)
        if type(constant) is not bool:raise ValueError('mesh_constant_weight must be a boolean')
        args=[str(ENGINE/'ReconstructMesh'),str(source),'--output-file',str(output),'--min-point-distance',str(cfg['min_point_distance_px']),'--constant-weight',str(int(constant)),'--target-face-num',str(cfg['target_faces']),'--crop-to-roi','0']
    else:
        previous=json.loads((root/'graphcut-complete.json').read_text())
        if previous['inputs']!=signature or identity(previous['mesh']['path'])!=previous['mesh']:raise ValueError('Unverified graph-cut input')
        output=root/'refined.mvs'
        args=[str(ENGINE/'RefineMesh'),str(root/'graphcut.mvs'),'--output-file',str(output),'--resolution-level',str(cfg['refine_resolution_level']),'--min-resolution','640','--max-views',str(cfg['refine_max_views']),'--scales','2','--reduce-memory','1','--decimate','1','--max-face-area','32','--cuda-device','-2']
    args+=['--archive-type','3','--max-threads',str(cfg['threads']),'--working-folder',cfg['native_working_folder']]
    atomic_json(root/(stage+'-command.json'),args);started=time.time()
    with (root/(stage+'.log')).open('a') as stream:
        stream.write('\nNative surface attempt '+str(started)+'\n');stream.flush();result=subprocess.run(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    atomic_json(root/(stage+'-exit.json'),dict(code=result.returncode,started=started,finished=time.time()))
    if result.returncode:raise RuntimeError(stage+' failed; inspect native log')
    mesh=output.with_suffix('.ply')
    if not mesh.exists() or mesh.stat().st_size<200:raise ValueError('Missing native output mesh')
    header=[]
    with mesh.open('rb') as stream:
        for _ in range(100):
            line=stream.readline().decode('ascii').strip();header.append(line)
            if line=='end_header':break
    faces=int(next(line.split()[-1] for line in header if line.startswith('element face ')))
    if faces<100:raise ValueError('Native surface is empty or degenerate')
    if identity(source)!=signature['scene'] or identity(geometry)!=signature['geometry']:raise ValueError('Read-only source changed during surface estimation')
    atomic_json(receipt,dict(inputs=signature,mesh=identity(mesh),faces=faces,elapsed_seconds=time.time()-started,stage=stage,native_scene=str(output),native_geometry_not_replaced=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['graphcut','refine']);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.stage,a.spec,a.output)
if __name__=='__main__':main()
