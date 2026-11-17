#!/usr/bin/env python3
"""Native integration test: grazing surface, visible wall, backfaces and occlusion."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    x, y = np.meshgrid(np.arange(512), np.arange(512))
    image = np.stack([(x * 7 + y * 3) % 240 + 10,
                      (x * 3 + y * 5) % 240 + 10,
                      (x * 5 + y * 7) % 240 + 10], axis=-1).astype('u1')
    Image.fromarray(image).save(root / 'pattern.png')
    vertices = np.array([[-1.5, -.5, 0], [-.5, -.5, 0], [-.5, .5, 0], [-1.5, .5, 0],
                         [.5, .5, .4], [1.5, .5, .4], [1.5, .5, 1.4], [.5, .5, 1.4],
                         [-2.5, .5, .4], [-2., .5, .4], [-2., .5, 1.4], [-2.5, .5, 1.4],
                         [.8, 1., .7], [1.2, 1., .7], [1.2, 1., 1.1], [.8, 1., 1.1]], '<f4')
    with (root / 'mesh.ply').open('wb') as stream:
        stream.write(b'ply\nformat binary_little_endian 1.0\nelement vertex 16\nproperty float32 x\nproperty float32 y\nproperty float32 z\nelement face 8\nproperty list uint8 uint32 vertex_indices\nend_header\n')
        vertices.tofile(stream)
        faces = np.zeros(8, dtype=[('n', 'u1'), ('i', '<u4', (3,))])
        faces['n'] = 3
        faces['i'] = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                      [8, 10, 9], [8, 11, 10], [12, 13, 14], [12, 14, 15]]
        faces.tofile(stream)
    center = np.array([0., -10., 2.])
    forward = np.array([0., 10., -1.5])
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    qx, qy, qz, qw = Rotation.from_matrix(np.array([right, down, forward])).as_quat()
    fields = [409.6, qw, qx, qy, qz, *center, 0., 0.]
    (root / 'scene.nvm').write_text('NVM_V3\n\n1\npattern.png ' +
                                  ' '.join(map(str, fields)) + '\n\n0\n')
    records = {}
    for name, option in [('default', []), ('explicit75', ['--max_view_angle=75']),
                         ('angle85', ['--max_view_angle=85'])]:
        command = [str(args.binary), str(root / 'scene.nvm'), str(root / 'mesh.ply'),
                   str(root / name), '--num_threads=1', '--skip_hole_filling', *option]
        with (root / (name + '.log')).open('w') as stream:
            subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
        costs = root / (name + '_data_costs.spt')
        with costs.open('rb') as stream:
            header = stream.readline().split()
            entries = np.frombuffer(stream.read(), dtype=[('face', '<u4'), ('view', '<u2'), ('cost', '<f4')])
        assert header[:2] == [b'SPT', b'0.2']
        assert int(header[4]) == len(entries)
        records[name] = dict(observed_faces=sorted(set(map(int, entries['face']))),
                             costs_sha256=hashlib.sha256(costs.read_bytes()).hexdigest(), command=command)
    assert records['default']['costs_sha256'] == records['explicit75']['costs_sha256']
    assert records['default']['observed_faces'] == [2, 3], records
    assert records['angle85']['observed_faces'] == [0, 1, 2, 3], records
    records['backfaces_and_occluded_faces_rejected'] = [4, 5, 6, 7]
    for value in ['0', '-1', '90.1', 'nan', 'inf', '85junk']:
        command = [str(args.binary), str(root / 'scene.nvm'), str(root / 'mesh.ply'),
                   str(root / 'invalid'), '--max_view_angle=' + value]
        result = subprocess.run(command, cwd=root, capture_output=True, text=True)
        assert result.returncode != 0, value
    records['invalid_values_rejected'] = ['0', '-1', '90.1', 'nan', 'inf', '85junk']
    (root / 'passed.json').write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
