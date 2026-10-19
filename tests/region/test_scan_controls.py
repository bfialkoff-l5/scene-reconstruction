import json
from pathlib import Path

import numpy as np

from scene_recon.region.scan_controls import (
    fit_horizontal, partition, perpendicular_residual, transform_rays,
)


def policy():
    return json.loads((Path(__file__).resolve().parents[2] / 'docs/profiles/scan-controls-v1.json').read_text())


def test_horizontal_evidence_does_not_depend_on_height():
    c = np.array([[0., 0., 100.], [15., 6., 200.]])
    d = np.array([[1., 2., -3.], [-2., 3., -4.]])
    xy = c[:, :2] + d[:, :2] * np.array([[20.], [30.]])
    assert np.max(np.abs(perpendicular_residual(xy, c, d))) < 1e-10
    c[:, 2] += 1234
    d[:, 2] *= -100
    assert np.max(np.abs(perpendicular_residual(xy, c, d))) < 1e-10


def test_known_horizontal_transform_is_recovered_and_preserves_geometry():
    rng = np.random.default_rng(23)
    c = rng.normal(size=(600, 3)) * [200, 200, 20]
    c[:, 2] += 150
    d = rng.normal(size=(600, 3)); d[:, 2] = -np.abs(d[:, 2])
    pivot = np.median(c[:, :2], axis=0)
    expected = np.array([8., -5., .03])
    tc, td = transform_rays(expected, c, d, pivot)
    xy = tc[:, :2] + td[:, :2] * rng.uniform(30, 100, (600, 1))
    p = policy();train = np.ones(600, dtype=bool)
    fitted, _, fc, fd = fit_horizontal(xy, c, d, train, p)
    assert fitted.success
    assert np.allclose(fitted.x, expected, atol=1e-7)
    assert np.max(np.abs(perpendicular_residual(xy, fc, fd))) < 1e-7
    assert np.allclose(np.linalg.norm(c[1:] - c[:-1], axis=1),
                       np.linalg.norm(fc[1:] - fc[:-1], axis=1), atol=1e-8)


def test_geographic_and_capture_holdouts_are_independent_and_repeatable():
    p = policy()
    for frame in range(50):
        split, cell = partition(p, 'eitan', 'flight', 'stream', frame, [664610., 3492910.])
        again = partition(p, 'eitan', 'flight', 'stream', frame, [664690., 3492990.])
        assert again == (split, cell)  # same map patch and same frame
    seen = {partition(p, 'eitan', 'flight', 'stream', frame, [x, y])[0]
            for frame in range(10) for x in range(664610, 665610, 100)
            for y in range(3492910, 3493910, 100)}
    assert seen == {'train', 'geographic_holdout', 'capture_holdout', 'both_holdout'}
