"""Reuse a completed native3D texture for an isolated stock orthophoto render.

Equivalent input choice to ODM use-3dmesh. Never reruns SfM, mesh or texturing;
records every input and reuses the same cutline, map origin and resolution.
"""
import argparse,json,re,shlex,subprocess,time
from pathlib import Path
from .surface_reconstruction import identity
from .schema import atomic_json

def run(cfg,root):
    root=Path(root);root.mkdir(exist_ok=True,parents=True);model=Path(cfg['model']);template=Path(cfg['template']);source=template/'render/odm_input';rec=source/'opensfm/undistorted/reconstruction.json';other=model.parents[1]/'opensfm/undistorted/reconstruction.json'
    if identity(rec)['sha256']!=identity(other)['sha256']:raise ValueError('Texture source and ortho template use different cameras')
    text=re.sub(r'\x1b\[[0-9;]*m','',(template/'render.log').read_text());commands=[shlex.split(x.split('running ',1)[1]) for x in text.splitlines() if '[INFO]' in x and 'running ' in x];render=next(c for c in commands if c[0].endswith('/odm_orthophoto'));warp=next(c for c in commands if Path(c[0]).name=='gdalwarp')
    original_source=source/'odm_orthophoto';output=root/'ortho.tif';raw=root/'ortho.original.tif';cutline=Path(warp[warp.index('-cutline')+1]);inputs=dict(model=identity(model),camera=identity(other),template_camera=identity(rec),cutline=identity(cutline),textures={str(p):identity(p) for p in sorted(model.parent.iterdir()) if p.suffix.lower() in ['.mtl','.png','.jpg','.jpeg']})
    for flag,value in [('-inputFiles',model),('-outputFile',raw),('-logFile',root/'ortho.log'),('-outputCornerFile',root/'corners.txt')]:render[render.index(flag)+1]=str(value)
    warp=[str(raw) if x==str(original_source/'odm_orthophoto.original.tif') else str(output) if x==str(original_source/'odm_orthophoto.tif') else x for x in warp];warp[0]='/code/SuperBuild/install/bin/gdalwarp';warp+=['-overwrite']
    for cmd in [render,warp]:
        for i,value in enumerate(cmd):
            if value.startswith('NUM_THREADS='):cmd[i]='NUM_THREADS=2'
            if value=='GDAL_CACHEMAX':cmd[i+1]='256'
    signature=dict(config=cfg,inputs=inputs,commands=[render,warp]);receipt=root/'render-complete.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['signature']!=signature or identity(output)!=old['ortho']:raise ValueError('Existing3Dtextureorthorenderchanged')
        return old
    atomic_json(root/'identity.json',signature);started=time.time()
    for name,cmd in [('render',render),('cutline',warp)]:
        stamp=root/(name+'-complete.json')
        if stamp.exists():
            old=json.loads(stamp.read_text())
            if old['command']!=cmd or identity(old['output']['path'])!=old['output']:raise ValueError('Completednativeorthostagechanged')
            continue
        with (root/(name+'.log')).open('a') as stream:subprocess.run(cmd,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
        atomic_json(stamp,dict(command=cmd,output=identity(raw if name=='render' else output)))
    if identity(model)!=inputs['model'] or identity(other)!=inputs['camera']:raise ValueError('Native model/camera changed during ortho rendering')
    for path,expected in inputs['textures'].items():
        if identity(path)!=expected:raise ValueError('Native baked texture changed')
    result=dict(signature=signature,ortho=identity(output),elapsed_seconds=time.time()-started,policy='Stock ODM use-3dmesh input choice on the new camera-aware surface; reuse completed full3D textures. Same resolution/cutline/origin/inpainting. Only cache/workers bounded; no source changes, warp fitting or new reconstruction.')
    atomic_json(receipt,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()
