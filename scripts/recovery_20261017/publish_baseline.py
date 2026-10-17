"""Publish recovered baseline assets separately from the immutable backup."""
import hashlib
import json
from pathlib import Path
import shutil
import time

import rasterio

ROOT=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017')
BACKUP=Path('/home/ubuntu/eitan-recovery/20261017/recovered-deliverables')
OUT=Path('/home/ubuntu/eitan-results/20261017-recovery/baseline')
SOURCES={'ortho_3d.tif':ROOT/'baseline-ortho-3d-v2/ortho.tif',
         'ortho_25d.tif':ROOT/'baseline-25d-v2/ortho-tiles/ortho.tif'}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    started=time.monotonic()
    while not all(p.exists() and json.loads((p.parent/'render.json').read_text())['status']=='complete' for p in SOURCES.values()):
        if time.monotonic()-started>3*3600:raise RuntimeError('Baseline render completion deadline exceeded')
        time.sleep(20)
    OUT.mkdir(parents=True,exist_ok=True)
    files={**SOURCES,**{n:BACKUP/n for n in ['cloud.laz','mesh.zip','transform.json','camera.json','source-assets.json']}}
    validations={}
    for name,source in files.items():
        target=OUT/name;temporary=OUT/(name+'.partial')
        shutil.copy2(source,temporary)
        expected=sha(source)
        if sha(temporary)!=expected:raise RuntimeError('Copy digest mismatch '+name)
        temporary.replace(target)
        validations[name]={'sha256':expected,'bytes':target.stat().st_size,'source':str(source)}
        if name.endswith('.tif'):
            with rasterio.open(target) as ds:
                assert ds.count==4 and ds.crs.to_epsg()==32636 and ds.width==21907 and ds.height==19120
                validations[name]['raster']={'width':ds.width,'height':ds.height,'crs':str(ds.crs),'resolution':ds.res,'bounds':list(ds.bounds),'overviews':ds.overviews(1)}
        print('Published',name,flush=True)
    (OUT/'README.txt').write_text('Recovered five-flight Eitan baseline, with completed bounded rendering.\n'
        'cloud.laz is already EPSG:32636. Mesh is local metres: add origin_utm in transform.json.\n'
        'ortho_3d.tif uses the saved graph-cut mesh; ortho_25d.tif uses a terrain-style alternative from the same dense reconstruction.\n'
        '5cm output pixels do not imply 5cm source accuracy. Height datum and global geometric deformation remain unverified.\n'
        'Raster alpha excludes cells without measured geometry. No scan corrections or external reference alignment were applied.\n'
        'Optional RefineMesh failed before recovery; saved original mesh is retained.\n')
    (OUT/'publication.json').write_text(json.dumps({'validated_files':validations,'geometry':'original recovered baseline; no new reconstruction','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2)+'\n')
    (OUT/'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='checksums.sha256'))
    print('Baseline publication complete',OUT,flush=True)

if __name__=='__main__':main()
