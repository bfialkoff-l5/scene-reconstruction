"""Content-addressed raw input inventory and resource checks."""
from __future__ import annotations
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .schema import atomic_json


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(mission):
    root = Path(mission['raw_root'])
    flights = []
    for flight in mission['flight_ids']:
        folder = root / flight
        calibration = folder / 'intrinsicK.csv'
        if not calibration.is_file():
            raise ValueError(f'Missing raw camera calibration: {calibration}')
        streams = []
        for gt in sorted((folder / '_derived_v2').glob('gt_*.csv')):
            video = folder / (gt.stem.removeprefix('gt_') + '.mp4')
            if not video.is_file():
                raise ValueError(f'Pose CSV has no matching video: {gt}')
            paths = [gt, video]
            with gt.open(newline='') as source:
                records = csv.DictReader(source)
                fields = records.fieldnames
                count = sum(1 for _ in records)
            if not count:
                raise ValueError(f'Empty pose table: {gt}')
            streams.append({'stream': video.stem, 'video_path': str(video), 'gt_path': str(gt),
                            'pose_rows': count, 'fields': fields,
                            'files': [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in paths]})
        if not streams:
            raise ValueError(f'No video/GT streams in {folder}')
        flights.append({'flight': flight, 'streams': streams,
                        'calibration_path': str(calibration), 'calibration_sha256': sha256(calibration)})
    hashes = {f['calibration_sha256'] for f in flights}
    if len(hashes) != 1:
        raise ValueError('Raw camera seeds differ; one physical-camera model requires explicit reconciliation')
    terrain = Path(mission['terrain_retrieval_only'])
    if not terrain.is_file():
        raise ValueError(f'Missing retrieval terrain: {terrain}')
    return {'flights': flights, 'terrain': {'path': str(terrain), 'bytes': terrain.stat().st_size,
                                           'sha256': sha256(terrain)},
            'historical_reconstruction_inputs': [], 'absolute_height_datum': 'unverified'}


def check_resources(run, mission):
    usage = shutil.disk_usage(run)
    minimum = float(mission['execution']['min_free_gb']) * (1 << 30)
    if usage.free < minimum:
        raise RuntimeError(f'Insufficient output space: {usage.free / (1 << 30):.1f} GiB free; need {minimum / (1 << 30):.1f}')
    return {'output_volume_free_bytes': usage.free, 'output_volume_total_bytes': usage.total,
            'cpu_threads': mission['execution']['threads']}


def native_provenance():
    from .native_blas import provenance as blas_provenance
    path = Path(os.environ['REGION_NATIVE_MANIFEST'])
    native = json.loads(path.read_text())
    if native.get('proof_passed') is not True:
        raise RuntimeError('Native calibration capability proof has not passed')
    if sha256(native['module']) != native['module_sha256']:
        raise RuntimeError('Native bundle module differs from the proven runtime')
    return {'image_digest': os.environ['REGION_IMAGE_DIGEST'],
            'source_digest': os.environ['REGION_SOURCE_DIGEST'],
            'native_manifest': native, 'native_manifest_sha256': sha256(path),
            'solver_blas': blas_provenance(),
            'python': sys.version,
            'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'opencv-python-headless']
                         if _installed(name)}}


def _installed(name):
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False
