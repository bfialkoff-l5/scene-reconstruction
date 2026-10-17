"""Recovery tile geometry must preserve area and interpolated attributes."""
import importlib.util
from pathlib import Path

import numpy as np

MODULE = Path(__file__).parents[1] / 'scripts/recovery_20261017/tiled_ortho.py'
spec = importlib.util.spec_from_file_location('recovery_tiling', MODULE)
tiling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tiling)


def area(poly):
    return abs(np.sum(poly[:, 0]*np.roll(poly[:, 1], -1)-poly[:, 1]*np.roll(poly[:, 0], -1)))/2


def test_adjacent_clips_preserve_surface_and_uv():
    xy = np.array([[-2., -1.], [3., -1.], [.5, 4.]])
    # Independent affine planes for height and both texture coordinates.
    attrs = np.c_[3*xy[:, 0]-2*xy[:, 1]+7, .1*xy[:, 0]+.2, .3*xy[:, 1]+.4]
    original = np.c_[xy, attrs]
    left = tiling.clip_polygon(original, [-3., -2., 0., 5.])
    right = tiling.clip_polygon(original, [0., -2., 4., 5.])
    np.testing.assert_allclose(area(left)+area(right), area(original), atol=1e-12)
    for clipped in [left, right]:
        np.testing.assert_allclose(clipped[:, 2], 3*clipped[:, 0]-2*clipped[:, 1]+7, atol=1e-12)
        np.testing.assert_allclose(clipped[:, 3], .1*clipped[:, 0]+.2, atol=1e-12)
        np.testing.assert_allclose(clipped[:, 4], .3*clipped[:, 1]+.4, atol=1e-12)
    np.testing.assert_allclose(original, np.c_[xy, attrs])
    assert len(tiling.clip_polygon(original, [10., 10., 11., 11.])) == 0


def test_tile_material_file_excludes_unused_groups(tmp_path):
    (tmp_path/'source.mtl').write_text('newmtl unused\nmap_Kd wrong.png\nnewmtl used\nmap_Kd right.png\n')
    data={'v':np.array([[0., 0., 2.], [1., 0., 2.], [0., 1., 2.]]),
          'vt':np.array([[0., 0.], [1., 0.], [0., 1.]]),
          'fv':np.array([[0, 1, 2]]),'ft':np.array([[0, 1, 2]]),
          'bbox':np.array([[0., 0., 1., 1.]]),'material':np.array([1])}
    meta={'materials':['unused', 'used'], 'libraries':['source.mtl']}
    path=tmp_path/'tile.obj'
    result=tiling.tile_mesh(path, [-1., -1., 2., 2.], data, meta)
    assert result['clipped_faces']==1
    assert 'mtllib tile.mtl' in path.read_text()
    assert path.with_suffix('.mtl').read_text()=='newmtl used\nmap_Kd right.png\n'
