"""Isolated full3D texturing on explicit frozen geometry and camera exports.

Requires the explicitly built configurable-angle binary. Does not run SfM,
depth estimation, meshing, nadir texturing or orthophoto generation.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import time

import numpy as np

from .schema import atomic_json
from .surface_reconstruction import identity


BINARY = Path('/code/SuperBuild/install/bin/texrecon')


def run(config, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    base = Path(config['base'])
    scratch = Path(config['scratch'])
    scratch.mkdir(parents=True, exist_ok=True)
    angle = float(config['max_view_angle'])
    if not math.isfinite(angle) or not 0 < angle <= 90:
        raise ValueError('max_view_angle must be finite and in (0,90]')
    if identity(BINARY)['sha256'] != config['binary_sha256']:
        raise ValueError('Unexpected texture binary; use the recorded angle image')
    text = re.sub(r'\x1b\[[0-9;]*m', '', (base / 'render.log').read_text())
    commands = [shlex.split(line.split('running ', 1)[1]) for line in text.splitlines()
                if '[INFO]' in line and 'running ' in line]
    original = [c for c in commands if c[0].endswith('/texrecon') and '--nadir_mode' not in c]
    if len(original) != 1:
        raise ValueError('Expected one recorded full3D texture command')
    command = [v for v in original[0] if v != '--no_intermediate_results']
    if any(v.startswith('--skip_geometric_visibility_test') or v in ['-D', '-L'] for v in command):
        raise ValueError('Angle comparison requires native visibility and newly calculated costs')
    command[0] = str(BINARY)
    if config.get('surface_mesh'):command[2]=str(Path(config['surface_mesh']))
    if config.get('nvm'):
        if not config.get('rectified'):raise ValueError('An NVM override requires its explicit rectified reconstruction')
        command[1]=str(Path(config['nvm']))
    command[3] = str(scratch / 'odm_textured_model_geo')
    command = ['--num_threads=8' if v.startswith('--num_threads=') else v for v in command]
    command.append('--max_view_angle=' + format(angle, 'g'))
    source = base / 'render/odm_input'
    inputs = dict(config=config, mesh=identity(command[2]), nvm=identity(command[1]),
                  camera=identity(config.get('rectified',source / 'opensfm/undistorted/reconstruction.json')),
                  binary=identity(BINARY), algorithm=identity(__file__))
    receipt = root / 'texture-complete.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved['inputs'] != inputs or saved['command'] != command:
            raise ValueError('Completed texture-angle inputs changed')
        for name, expected in saved['files'].items():
            if identity(name) != expected:
                raise ValueError('Completed texture-angle output changed: ' + name)
        return saved
    atomic_json(root / 'command.json', command)
    started = time.time()
    with (root / 'texture.log').open('w') as stream:
        subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
    for key, path in [('mesh', command[2]), ('nvm', command[1]),
                      ('camera', config.get('rectified',source / 'opensfm/undistorted/reconstruction.json'))]:
        if identity(path) != inputs[key]:
            raise ValueError('Frozen input changed during texturing: ' + key)
    costs = Path(command[3] + '_data_costs.spt')
    with costs.open('rb') as stream:
        fields = stream.readline().split()
        offset = stream.tell()
    if fields[:2] != [b'SPT', b'0.2']:
        raise ValueError('Unexpected native cost format')
    faces, views, count = map(int, fields[2:])
    dtype = np.dtype([('face', '<u4'), ('view', '<u2'), ('cost', '<f4')])
    if costs.stat().st_size != offset + count * dtype.itemsize:
        raise ValueError('Incomplete native cost file')
    data = np.memmap(costs, mode='r', dtype=dtype, offset=offset, shape=(count,))
    seen = np.zeros(faces, bool)
    for start in range(0, count, 1000000):
        block = data[start:start + 1000000]
        if (block['face'] >= faces).any() or (block['view'] >= views).any():
            raise ValueError('Invalid native face/view indices')
        seen[block['face']] = True
    files = {str(p): identity(p) for p in scratch.iterdir()
             if p.is_file() and p.suffix in ['.obj', '.mtl', '.png', '.spt', '.vec']}
    if not Path(command[3] + '.obj').exists():
        raise ValueError('Native texture export missing')
    result = dict(inputs=inputs, command=command, files=files, faces=faces, views=views,
                  eligible_pairs=count, observed_faces=int(seen.sum()),
                  elapsed_seconds=time.time() - started,
                  policy=('Explicit frozen surface/camera exports and angle limit; ' if config.get('surface_mesh') or config.get('nvm') else 'Only explicit full3D angle limit changed; ')+'native visibility/backface, '
                         'GMI, photometric rejection and seams retained. Frozen geometry/camera. '
                         'No nadir-mode relaxation and no manual region edits.')
    atomic_json(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()), args.output)


if __name__ == '__main__':
    main()
