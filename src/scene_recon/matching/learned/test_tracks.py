import unittest

import numpy as np

try:
    from .build_tracks import ImageDisjointUnionFind
except ImportError:
    from build_tracks import ImageDisjointUnionFind


class ConflictAwareTests(unittest.TestCase):
    def test_weak_contradictory_bridge_preserves_strong_tracks(self):
        # Feature nodes: A0,B0,C0,A1,B1,C1. Strong edges make two correct
        # tracks; one weaker bridge would cause native UF to discard both.
        uf = ImageDisjointUnionFind(np.array([0, 1, 2, 0, 1, 2]))
        for edge in [(0, 1), (1, 2), (3, 4), (4, 5)]:
            self.assertEqual(uf.merge(*edge), "merged")
        self.assertEqual(uf.merge(2, 3), "conflict")
        self.assertNotEqual(uf.find(0), uf.find(3))
        self.assertEqual(int(uf.size[uf.find(0)]), 3)
        self.assertEqual(int(uf.size[uf.find(3)]), 3)
        self.assertEqual(uf.merge(0, 2), "cycle")
        self.assertEqual(int(uf.size[uf.find(0)]), 3)

    def test_disjoint_merges_and_image_invariant(self):
        uf = ImageDisjointUnionFind(np.array([0, 1, 2, 1]))
        self.assertEqual(uf.merge(0, 2), "merged")
        self.assertEqual(uf.merge(1, 3), "conflict")
        self.assertEqual(uf.merge(0, 1), "merged")
        self.assertEqual(uf.merge(2, 3), "conflict")
        root = uf.find(0)
        self.assertEqual(uf.images[root].bit_count(), int(uf.size[root]))


if __name__ == "__main__":
    unittest.main()
