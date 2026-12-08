"""Run directly with Python; no model weights or OpenSfM required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from .common import atomic_npz, normalized_to_pixels, opensfm_points, read_pairs, validate_matches
except ImportError:
    from common import atomic_npz, normalized_to_pixels, opensfm_points, read_pairs, validate_matches


class ContractTests(unittest.TestCase):
    def test_half_pixel_round_trip(self):
        normalized = np.array([[-1 + 1/1920, -1 + 1/1080], [0, 0],
                               [1 - 1/1920, 1 - 1/1080]], dtype=np.float64)
        pixels = normalized_to_pixels(normalized, 1920, 1080)
        np.testing.assert_allclose(pixels, [[0, 0], [959.5, 539.5], [1919, 1079]], atol=1e-5)
        points = opensfm_points(pixels, 1920, 1080)
        np.testing.assert_allclose(points[:, :2], normalized * [0.5, 1080/3840], atol=1e-7)

    def test_pair_ids_and_safe_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "pairs.txt").write_text("b.png a.png\na.png b.png\n# comment\na.png c.png\n")
            self.assertEqual(read_pairs(folder / "pairs.txt"), [("a.png", "b.png"), ("a.png", "c.png")])
            atomic_npz(folder / "pair.npz", matches=np.array([[4, 9]], dtype=np.int32), fingerprint="pin")
            with np.load(folder / "pair.npz", allow_pickle=False) as artifact:
                np.testing.assert_array_equal(artifact["matches"], [[4, 9]])
                self.assertEqual(str(artifact["fingerprint"]), "pin")

    def test_invalid_indices_and_duplicates_rejected(self):
        validate_matches(np.array([[3, 1], [0, 4]]), 4, 5)
        for matches in [np.array([[4, 1]]), np.array([[0, -1]]),
                        np.array([[0, 0], [0, 1]]), np.array([[0., 0.]])]:
            with self.assertRaises(ValueError):
                validate_matches(matches, 4, 5)

    def test_explicit_bundle_observation_sigma(self):
        points = opensfm_points([[959.5, 539.5]], 1920, 1080, 5.5593417585)
        self.assertAlmostEqual(float(points[0, 2] * 1920), 5.5593417585, places=5)
        for sigma in [0, -1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                opensfm_points([[0, 0]], 1920, 1080, sigma)


if __name__ == "__main__":
    unittest.main()
