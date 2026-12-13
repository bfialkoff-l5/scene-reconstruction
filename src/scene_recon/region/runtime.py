"""Pinned native launcher; all bulk writes and caches stay on the requested output volume."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile

# Stock ODM GPU image (3.6.0-gpu never published; 3.6.1-gpu is the superseding release).
IMAGE = 'opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1'
NATIVE_BASE = '/code/SuperBuild/install/bin/opensfm'


def source_digest(root):
    root = Path(root)
    digest = hashlib.sha256()
    for prefix in ('src', 'scripts', 'docs/profiles'):
        for path in sorted((root / prefix).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                digest.update(str(path.relative_to(root)).encode() + b'\0')
                digest.update(path.read_bytes())
    return digest.hexdigest()


def launch(root, mission_path, run, *, resume=False, smoke=False, stop_after=None, detach=False, match_cache_run=None):
    root, mission_path, run = map(lambda p: Path(p).resolve(), (root, mission_path, run))
    mission = json.loads(mission_path.read_text())
    if mission.get('schema') == 'region-odm-v1':
        from .schema import load_mission
        mission = load_mission(mission_path, smoke=smoke)
    proven = mission.get('schema') == 'region-odm-v1'
    if proven and (match_cache_run is not None or stop_after in ('probe', 'refinement')):
        raise ValueError('The accepted ODM profile does not support match donors or the experimental growth stages')
    output_base = Path(mission['runtime_reference']['bulk_output_root']).parent
    runtime = output_base / 'region-runtime'
    # Runtime path is a deployment resource, never an experiment-data input.
    overlay = runtime / 'native-mask-overlay'
    native_manifest = overlay / 'region-native-manifest.json'
    if proven:
        (output_base / 'tmp').mkdir(parents=True, exist_ok=True)
    else:
        blas_manifest=ensure_runtime(root, output_base)
        blas=json.loads(blas_manifest.read_text())
    digest = source_digest(root)
    snapshot = output_base / 'source-snapshots' / digest
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='snapshot-', dir=snapshot.parent))
        try:
            for prefix in ('src', 'scripts', 'docs/profiles'):
                destination = temporary / prefix
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(root / prefix, destination, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            if source_digest(temporary) != digest:
                raise RuntimeError('Source changed while creating the execution snapshot; retry after edits finish')
            temporary.rename(snapshot)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    if source_digest(snapshot) != digest:
        raise RuntimeError('Saved execution source snapshot was modified')
    mounts = {snapshot: False, Path(mission['raw_root']).resolve(): False,
              output_base: True, mission_path.parent: False}
    if match_cache_run is not None:
        match_cache_run=Path(match_cache_run).resolve()
        if not match_cache_run.is_dir():raise ValueError('Match-cache donor must be an existing run directory')
        if not any(match_cache_run.is_relative_to(path) for path in mounts):mounts[match_cache_run]=False
    terrain = mission.get('terrain_retrieval_only')
    if terrain:
        mounts[Path(terrain).resolve().parent] = False
    if not run.is_relative_to(output_base):
        raise ValueError(f'Run directory must be under the bulk output volume: {output_base}')
    name = 'region-' + hashlib.sha256(str(run).encode()).hexdigest()[:16]
    if proven:
        existing = subprocess.run(['docker', 'inspect', '--format', '{{.State.Running}}', name], capture_output=True, text=True)
        if existing.returncode == 0:
            if not resume or existing.stdout.strip() == 'true':
                raise RuntimeError(f'Container {name} already exists; resume only after it has stopped')
            subprocess.run(['docker', 'rm', name], check=True)
    args = ['docker', 'run', '--name', name, '--gpus', 'all', '--init', '--log-driver', 'local', '--log-opt', 'max-size=10m', '--log-opt', 'max-file=3', '--user', f'{os.getuid()}:{os.getgid()}',
            '--cpus', str(mission.get('execution', {}).get('threads', 16)), '--shm-size', '8g',
            '--workdir', str(output_base), '--mount', f'type=bind,source={output_base / "tmp"},target=/tmp']
    if proven:
        args += ['--memory', f"{mission['execution']['memory_gib']}g",
                 '--memory-swap', f"{mission['execution']['memory_gib']}g"]
    args += ['-d'] if detach else ['--rm']
    for path, writable in mounts.items():
        args += ['--mount', f'type=bind,source={path},target={path}' + ('' if writable else ',readonly')]
    if proven:
        env = {
            'PYTHONPATH': f'{snapshot / "src"}:{NATIVE_BASE}:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',
            'REGION_IMAGE_DIGEST': IMAGE, 'REGION_SOURCE_DIGEST': digest,
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0',
            'OMP_NUM_THREADS': str(mission['execution']['threads']),
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'TMPDIR': str(output_base / 'tmp'),
        }
    else:
        env = {
            'PYTHONPATH': f'{snapshot / "src"}:{overlay}:{runtime / "site"}:{NATIVE_BASE}:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',
            'REGION_IMAGE_DIGEST': IMAGE,
            'REGION_SOURCE_DIGEST': digest,
            'REGION_NATIVE_MANIFEST': str(native_manifest),
            'REGION_BLAS_MANIFEST': str(blas_manifest),
            'LD_PRELOAD': blas['shim_path'],
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0',
            'OMP_NUM_THREADS': str(mission.get('execution', {}).get('threads', 16)),
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'HOME': str(output_base), 'TMPDIR': str(output_base / 'tmp'),
        }
    for key, value in env.items():
        args += ['-e', f'{key}={value}']
    args += ['--entrypoint', '/code/venv/bin/python', IMAGE, '-m', 'scene_recon.region.cli',
             '_worker', '--mission', str(mission_path), '--run', str(run)]
    if resume:
        args += ['--resume']
    if smoke:
        args += ['--smoke']
    if stop_after:
        args += ['--stop-after', stop_after]
    if match_cache_run is not None:
        args += ['--match-cache-run',str(match_cache_run)]
    print('Native container:', name, flush=True)
    subprocess.run(args, check=True)
    return name


def ensure_runtime(root, output_base):
    """Build/prove the small native overlay once; never rebuild the engine image."""
    runtime = output_base / 'region-runtime'
    overlay = runtime / 'native-mask-overlay'
    manifest = overlay / 'region-native-manifest.json'
    if manifest.is_file():
        if json.loads(manifest.read_text()).get('proof_passed') is not True:
            raise RuntimeError('Existing native runtime lacks a successful capability proof')
    runtime.mkdir(parents=True, exist_ok=True)
    (output_base / 'tmp').mkdir(exist_ok=True)
    (output_base / 'region-runs').mkdir(exist_ok=True)
    prefix = ['docker', 'run', '--rm', '--user', f'{os.getuid()}:{os.getgid()}', '--cpus', '3',
              '--mount', f'type=bind,source={root},target={root},readonly',
              '--mount', f'type=bind,source={output_base},target={output_base}',
              '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', f'TMPDIR={output_base / "tmp"}',
              '-e', f'HOME={output_base}']
    native_path = f'{root / "src"}:{NATIVE_BASE}:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages'
    if not manifest.is_file():
        print('Building the exact-mask native runtime on the bulk volume', flush=True)
        subprocess.run(prefix + ['-e', f'PYTHONPATH={native_path}', '--entrypoint', '/code/venv/bin/python', IMAGE,
                             '-m', 'scene_recon.region.native_mask_build', '--source', NATIVE_BASE + '/opensfm',
                             '--output', str(overlay), '--python', '/code/venv/bin/python',
                             '--prefix', '/code/SuperBuild/install', '--jobs', '3'], check=True)
        subprocess.run(prefix + ['-e', f'PYTHONPATH={overlay}:{native_path}', '--entrypoint', '/code/venv/bin/python', IMAGE,
                             '-m', 'scene_recon.region.native_proof', '--output', str(overlay)], check=True)
    from .native_blas import source_key
    blas_output=runtime/('native-blas-'+source_key()[:20])
    print('Validating the isolated pinned LP64 BLAS bridge',flush=True)
    subprocess.run(prefix+['-e',f'PYTHONPATH={root / "src"}:{overlay}:{runtime / "site"}:{native_path}',
                          '-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=2','-e','PYTHONHASHSEED=0',
                          '--entrypoint','/code/venv/bin/python',IMAGE,'-m','scene_recon.region.native_blas',
                          '--output',str(blas_output),'--mask-overlay',str(overlay)],check=True)
    return blas_output/'region-blas-manifest.json'
