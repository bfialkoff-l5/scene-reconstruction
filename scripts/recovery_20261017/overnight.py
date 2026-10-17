"""Durable single-run orchestration; explicit gates, hard container memory limits."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import zipfile

BASE=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017')
RUN=BASE/'calibrated-run'
OUT=Path('/home/ubuntu/eitan-results/20261017-recovery/calibrated')
CONTAINER='eitan-calibrated-products-20261017'


def state(status,**values):
    target=BASE/'overnight-status.json';temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps({'status':status,'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**values},indent=2)+'\n');temporary.replace(target)
    print(status,values,flush=True)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    state('waiting_for_calibration_validation')
    started=time.monotonic()
    while not (RUN/'final-checkpoint.json').exists():
        comparison=RUN/'calibration-comparison.json'
        if comparison.exists():
            results=json.loads(comparison.read_text())
            candidate=next(r for r in results if r['stage']=='shared_full_brown')
            if not candidate['accepted'] and not (RUN/'scoped-review.json').exists():
                state('calibration_rejected_baseline_products_continue',reasons=candidate['reasons']);return
        if time.monotonic()-started>2*3600:raise RuntimeError('Calibration/refit completion deadline exceeded')
        time.sleep(15)
    results=json.loads((RUN/'calibration-comparison.json').read_text())
    control=next(r for r in results if r['stage']=='fixed_camera_control')
    candidate=next(r for r in results if r['stage']=='shared_full_brown')
    assert candidate['accepted'] or json.loads((RUN/'scoped-review.json').read_text())['accepted_for_frozen_aoi_comparison']
    # Isolate calibration gain from gains due only to conditioning/refitting.
    for key in ['median_raw_px','p90_raw_px']:
        if candidate['screen_after'][key]>=control['screen_after'][key]:
            state('calibration_did_not_beat_fixed_camera_control',metric=key);return
    state('waiting_for_terrain_texturing_before_dense')
    while not (BASE/'baseline-25d-v2/asset-manifest.json').exists():
        if time.monotonic()-started>2*3600:raise RuntimeError('Terrain texturing completion deadline exceeded')
        time.sleep(15)
    state('building_calibrated_products',memory_cap_gib=40)
    subprocess.run(['docker','start',CONTAINER],check=True)
    env={'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'12',
         'LD_PRELOAD':'/opt/dlami/nvme/eitan_recon/region-runtime/native-blas-276ed423a6f76f9591fc/libregion_blas_lp64.so',
         'REGION_BLAS_MANIFEST':'/opt/dlami/nvme/eitan_recon/region-runtime/native-blas-276ed423a6f76f9591fc/region-blas-manifest.json',
         'PYTHONPATH':'/workspace/calibration-recovery/src:/opt/dlami/nvme/eitan_recon/region-runtime/native-mask-overlay:/opt/dlami/nvme/eitan_recon/region-runtime/site:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages'}
    args=['docker','exec']
    for k,v in env.items():args+=['-e',k+'='+v]
    args+=[CONTAINER,'/code/venv/bin/python','/workspace/eitan-recovery-20261017/build_calibrated_products.py']
    with (BASE/'calibrated-products-console.log').open('w') as log:
        try:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=6*3600)
        except subprocess.TimeoutExpired:
            subprocess.run(['docker','stop','--time','10',CONTAINER],check=False)
            raise
    assert (RUN/'products-complete.json').exists()
    state('validating_and_publishing_calibrated_products')
    source=RUN/'deliverables'
    for line in (source/'checksums.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if sha(source/name)!=digest:raise RuntimeError('Product digest mismatch '+name)
    with zipfile.ZipFile(source/'mesh.zip') as archive:
        if archive.testzip() is not None:raise RuntimeError('Mesh archive CRC failure')
    OUT.mkdir(parents=True,exist_ok=True)
    for p in source.iterdir():
        if not p.is_file():continue
        temporary=OUT/(p.name+'.partial');shutil.copy2(p,temporary)
        if sha(temporary)!=sha(p):raise RuntimeError('Persistent product copy mismatch '+p.name)
        temporary.replace(OUT/p.name)
    state('complete',deliverables=str(OUT),baseline='/home/ubuntu/eitan-results/20261017-recovery/baseline')

if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',error=str(error));traceback.print_exc();raise
