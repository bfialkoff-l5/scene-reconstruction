"""Pinned LP64 BLAS bridge for native SuiteSparse; no engine/image modification."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROVIDER=Path('/code/venv/lib/python3.12/site-packages/scipy.libs/libscipy_openblas-68440149.so')
PROVIDER_SHA256='3e739a2435af49d2d938749f316aa338c65f41c9ae6615406e7cf83feb662f46'
SYMBOLS=['dgemm_','dsyrk_','dtrsm_']
IMAGE='opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def source_key():
    root=Path(__file__).parent;h=hashlib.sha256()
    for path in [root/'native_blas.py',root/'assets/blas_bridge.c',root/'assets/blas_cholmod_proof.c',
                 root/'native_ba.py',root/'native_proof.py',root/'sfm.py',root/'georeference.py']:
        h.update(path.name.encode()+b'\0'+path.read_bytes())
    return h.hexdigest()

def check_lp64(config):
    if 'OpenBLAS' not in config or 'USE64BITINT' in config or 'INTERFACE64' in config:
        raise ValueError('ILP64/unknown provider rejected: LP64 Fortran integers required')
    return True

def provider_identity(path=PROVIDER):
    path=Path(path)
    if path!=PROVIDER or 'numpy.libs' in str(path) or 'openblas64' in path.name:
        raise ValueError('Only the pinned SciPy LP64 provider is supported; NumPy ILP64 is incompatible')
    actual=sha(path)
    if actual!=PROVIDER_SHA256:raise ValueError('Pinned BLAS provider hash mismatch')
    lib=ctypes.CDLL(str(path));lib.scipy_openblas_get_config.restype=ctypes.c_char_p
    config=lib.scipy_openblas_get_config().decode();check_lp64(config)
    for symbol in SYMBOLS:getattr(lib,'scipy_'+symbol)
    return {'path':str(path),'sha256':actual,'config':config,'abi':'LP64; 32bit Fortran integers',
            'symbols':{name:'scipy_'+name for name in SYMBOLS},'threads':1}

def provenance():
    path=os.environ.get('REGION_BLAS_MANIFEST')
    if not path:raise RuntimeError('Pinned native BLAS manifest/preload is required for regional execution')
    path=Path(path);manifest=json.loads(path.read_text())
    if manifest.get('proof_passed') is not True or manifest.get('image_digest')!=IMAGE:
        raise RuntimeError('Native BLAS bridge lacks matching successful proof')
    if manifest.get('source_key')!=source_key():
        raise RuntimeError('Native BLAS numerical proof does not match executed source')
    if sha(manifest['shim_path'])!=manifest['shim_sha256'] or provider_identity()!=manifest['provider']:
        raise RuntimeError('Native BLAS bridge/provider identity changed')
    if os.environ.get('LD_PRELOAD')!=manifest['shim_path']:
        raise RuntimeError('Runtime preload does not match declared BLAS manifest')
    if os.environ.get('OPENBLAS_NUM_THREADS')!='1':raise RuntimeError('Native BLAS must use one thread')
    library=ctypes.CDLL(str(PROVIDER))
    library.scipy_openblas_get_num_threads.restype=ctypes.c_int
    actual_threads=library.scipy_openblas_get_num_threads()
    if actual_threads!=1:raise RuntimeError('Actual native BLAS provider must use one thread')
    return {'manifest_path':str(path),'manifest_sha256':sha(path),'shim_path':manifest['shim_path'],
            'shim_sha256':manifest['shim_sha256'],'provider':manifest['provider'],
            'proof_source_key':manifest['source_key'],'proof_passed':True,'actual_provider_threads':actual_threads,
            'ld_preload':os.environ['LD_PRELOAD']}

def _kernel_worker(output):
    import numpy as np
    ctypes.CDLL('/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0',mode=ctypes.RTLD_GLOBAL)
    lib=ctypes.CDLL(None);rng=np.random.default_rng(9124);n=768
    pointer=lambda a:a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    integer=lambda n:ctypes.byref(ctypes.c_int(n))
    scalar=lambda n:ctypes.byref(ctypes.c_double(n))
    results={};arrays={}
    A=np.asfortranarray(rng.normal(size=(n,n)));B=np.asfortranarray(rng.normal(size=(n,n)))
    for label in ['gemm','syrk','trsm']:
        durations=[]
        for repeat in range(3):
            C=np.asfortranarray(np.zeros((n,n)) if label!='trsm' else B.copy())
            triangular=np.asfortranarray(np.tril(A)/n+np.eye(n)*2)
            start=time.perf_counter()
            if label=='gemm':lib.dgemm_(b'N',b'N',integer(n),integer(n),integer(n),scalar(1.),pointer(A),integer(n),pointer(B),integer(n),scalar(0.),pointer(C),integer(n))
            elif label=='syrk':lib.dsyrk_(b'L',b'N',integer(n),integer(n),scalar(1.),pointer(A),integer(n),scalar(0.),pointer(C),integer(n))
            else:lib.dtrsm_(b'L',b'L',b'N',b'N',integer(n),integer(n),scalar(1.),pointer(triangular),integer(n),pointer(C),integer(n))
            durations.append(time.perf_counter()-start)
        if label=='gemm':expected=A@B;error=float(np.linalg.norm(C-expected)/np.linalg.norm(expected))
        elif label=='syrk':expected=np.tril(A@A.T);error=float(np.linalg.norm(np.tril(C)-expected)/np.linalg.norm(expected))
        else:error=float(np.linalg.norm(triangular@C-B)/np.linalg.norm(B))
        if not np.isfinite(C).all() or error>2e-12:raise RuntimeError(f'{label} native kernel verification failed: {error}')
        results[label]={'median_s':float(np.median(durations)),'reference_relative_error':error,'dimension':n}
        arrays[label]=C
    output=Path(output);np.savez(output.with_suffix('.npz'),**arrays);output.write_text(json.dumps(results,indent=2))

def build(output,mask_overlay):
    output=Path(output);mask_overlay=Path(mask_overlay);output.mkdir(parents=True,exist_ok=True)
    identity=source_key();manifest=output/'region-blas-manifest.json'
    provider=provider_identity()
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old.get('proof_passed') is not True or old.get('source_key')!=identity or old.get('provider')!=provider or sha(old['shim_path'])!=old['shim_sha256']:
            raise RuntimeError('Existing BLAS overlay identity/proof mismatch')
        return manifest
    assets=Path(__file__).with_name('assets');shim=output/'libregion_blas_lp64.so';cholmod=output/'cholmod-proof'
    commands=[['gcc','-std=c11','-O2','-shared','-fPIC',f'-DREGION_BLAS_PROVIDER="{PROVIDER}"',str(assets/'blas_bridge.c'),'-o',str(shim),'-ldl'],
              ['gcc','-O2','-I/usr/include/suitesparse',str(assets/'blas_cholmod_proof.c'),'-o',str(cholmod),'-lcholmod','-lm']]
    for i,command in enumerate(commands):
        with (output/f'compile-{i}.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    baseline=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
    baseline.pop('LD_PRELOAD',None);baseline.pop('REGION_BLAS_MANIFEST',None)
    proofs={};native_reports={};proof_commands={}
    for arm in ['reference','bridge']:
        env=dict(baseline)
        if arm=='bridge':env['LD_PRELOAD']=str(shim)
        armroot=output/arm;armroot.mkdir(exist_ok=True)
        kernel_command=[sys.executable,'-m','scene_recon.region.native_blas','--kernels',str(armroot/'kernels.json')]
        native_command=[sys.executable,'-m','scene_recon.region.native_proof','--output',str(armroot)]
        proof_commands[arm]={'kernels':kernel_command,'cholmod':[str(cholmod)],'native':native_command,
                             'environment':{key:env.get(key) for key in ['LD_PRELOAD','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONPATH']}}
        with (armroot/'kernels.log').open('w') as log:subprocess.run(kernel_command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        env['REGION_BLAS_TRACE_FILE']=str(armroot/'cholmod-calls.json')
        start=time.perf_counter();solution=subprocess.check_output([str(cholmod)],env=env,text=True)
        proofs[arm]={'cholmod':json.loads(solution),'cholmod_elapsed_s':time.perf_counter()-start,
                     'kernels':json.loads((armroot/'kernels.json').read_text())}
        env['REGION_BLAS_TRACE_FILE']=str(armroot/'native-calls.json')
        shutil.copyfile(mask_overlay/'native-mask-build.json',armroot/'native-mask-build.json')
        with (armroot/'native-proof.log').open('w') as log:
            subprocess.run(native_command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        native_reports[arm]=json.loads((armroot/'region-native-manifest.json').read_text())['proof']
    import numpy as np
    reference=np.load(output/'reference/kernels.npz');optimized=np.load(output/'bridge/kernels.npz')
    parity={}
    for name in reference.files:
        difference=float(np.linalg.norm(reference[name]-optimized[name])/max(np.linalg.norm(reference[name]),1e-30))
        if difference>2e-12:raise RuntimeError(f'{name} baseline/preload parity failed')
        parity[name]={'relative_difference':difference,'speedup':proofs['reference']['kernels'][name]['median_s']/proofs['bridge']['kernels'][name]['median_s']}
    def compare(a,b,path=''):
        if isinstance(a,dict):
            for key in a:
                if any(token in key.lower() for token in ['elapsed','seconds','duration','time','report']):continue
                compare(a[key],b[key],path+'/'+key)
        elif isinstance(a,list):
            if len(a)!=len(b):raise RuntimeError('Native proof shape mismatch')
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
        elif isinstance(a,bool):
            if a!=b:raise RuntimeError('Native boolean proof changed: '+path)
        elif isinstance(a,(int,float)):
            if not np.isclose(a,b,rtol=1e-5,atol=1e-6):raise RuntimeError(f'Native numerical proof changed {path}: {a} vs {b}')
    compare(native_reports['reference'],native_reports['bridge'])
    calls=json.loads((output/'bridge/cholmod-calls.json').read_text())
    if not all(calls.get(name,0)>0 for name in SYMBOLS):raise RuntimeError('Actual SuiteSparse factorization did not traverse all bridge symbols')
    if source_key()!=identity:raise RuntimeError('Numerical proof source changed during BLAS overlay build')
    result={'schema':'region-lp64-blas-v1','image_digest':IMAGE,'provider':provider,'shim_path':str(shim),
            'shim_sha256':sha(shim),'bridge_source_sha256':sha(assets/'blas_bridge.c'),'source_key':identity,
            'reference_blas':{'path':'/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0',
                              'sha256':sha('/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0')},
            'proof_passed':True,'kernel_parity':parity,'proofs':proofs,'cholmod_bridge_calls':calls,
            'native_proof_parity':{'passed':True,'relative_tolerance':1e-5,'absolute_tolerance':1e-6},
            'native_proof_hashes':{arm:sha(output/arm/'region-native-manifest.json') for arm in native_reports},
            'build_commands':commands,'proof_commands':proof_commands,
            'warning':'Kernel speedups do not establish whole-reconstruction speedup.'}
    manifest.write_text(json.dumps(result,indent=2)+'\n');return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--mask-overlay',type=Path);parser.add_argument('--kernels',type=Path)
    args=parser.parse_args()
    if args.kernels:_kernel_worker(args.kernels)
    else:print(build(args.output,args.mask_overlay))
