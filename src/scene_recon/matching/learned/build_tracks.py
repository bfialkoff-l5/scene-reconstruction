"""Optional confidence-ordered, image-conflict-aware multiview track policy.

Native OpenSfM unions all edges then rejects entire components containing two
features from one image. This policy instead rejects the conflicting bridge at
merge time, preserving stronger consistent tracks. It uses no reference poses.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

try:
    from .common import feature_path, file_hash, opensfm_points, pair_path, read_pairs, validate_matches
except ImportError:
    from common import feature_path, file_hash, opensfm_points, pair_path, read_pairs, validate_matches


class ImageDisjointUnionFind:
    """Union-by-size with an image-occupancy bitset per component."""

    def __init__(self, image_ids):
        self.parent = np.arange(len(image_ids), dtype=np.int32)
        self.size = np.ones(len(image_ids), dtype=np.int32)
        masks = {int(image): 1 << int(image) for image in np.unique(image_ids)}
        self.images = [masks[int(image)] for image in image_ids]

    def find(self, node):
        node = int(node)
        while int(self.parent[node]) != node:
            self.parent[node] = self.parent[int(self.parent[node])]
            node = int(self.parent[node])
        return node

    def merge(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return "cycle"
        if self.images[a] & self.images[b]:
            return "conflict"
        if self.size[a] < self.size[b] or (self.size[a] == self.size[b] and a > b):
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.images[a] |= self.images[b]
        self.images[b] = 0
        return "merged"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    from opensfm import dataset, pymap
    start = time.monotonic()
    data = dataset.DataSet(str(args.dataset))
    if (args.dataset / "tracks.csv").exists() or (args.dataset / "reconstruction.json").exists():
        raise ValueError("Refusing to overwrite existing tracks or reconstruction")
    spec = json.loads((args.cache / "backend.json").read_text())
    pairs = read_pairs(args.pairs)
    names = sorted(data.images())
    if {name for pair in pairs for name in pair} != set(names):
        raise ValueError("Pair list must cover exactly the dataset images")
    features, offsets, colors, counts, source_hashes = {}, {}, {}, {}, {}
    image_ids = []
    node_count = 0
    for index, name in enumerate(names):
        saved = data.load_features(name)
        with np.load(feature_path(args.cache, name), allow_pickle=False) as neutral:
            if str(neutral["fingerprint"]) != spec["fingerprint"]:
                raise ValueError("Feature fingerprint mismatch")
            if file_hash(data._image_file(name)) != str(neutral["source_hash"]):
                raise ValueError("Source image changed")
            if len(saved.points) != len(neutral["keypoints"]):
                raise ValueError("Feature count mismatch")
            expected_xy = opensfm_points(neutral["keypoints"], int(neutral["width"]), int(neutral["height"]))[:, :2]
            if not np.array_equal(saved.points[:, :2], expected_xy) or not np.array_equal(saved.colors, neutral["colors"]):
                raise ValueError("Native feature IDs/coordinates/colors differ from neutral artifacts")
            source_hashes[name] = str(neutral["source_hash"])
        features[name], colors[name] = saved.points[:, :3], saved.colors
        counts[name], offsets[name] = len(saved.points), node_count
        node_count += len(saved.points)
        image_ids.extend([index] * len(saved.points))
    edges_a, edges_b, scores = [], [], []
    pair_count = 0
    for a, b in pairs:
        with np.load(pair_path(args.cache, a, b), allow_pickle=False) as raw:
            if str(raw["fingerprint"]) != spec["fingerprint"]:
                raise ValueError("Pair fingerprint mismatch")
            if str(raw["source_hash_a"]) != source_hashes[a] or str(raw["source_hash_b"]) != source_hashes[b]:
                raise ValueError("Pair cache image hashes differ from feature artifacts")
            raw_matches, raw_scores = raw["matches"], raw["scores"]
        with np.load(args.cache / "verified" / pair_path(args.cache, a, b).name, allow_pickle=False) as verified:
            matches = verified["matches"]
            if str(verified["pair_sha256"]) != file_hash(pair_path(args.cache, a, b)):
                raise ValueError("Verified cache belongs to different tentative matches")
            if json.loads(str(verified["settings"]))["fingerprint"] != spec["fingerprint"]:
                raise ValueError("Verified cache backend fingerprint differs")
        validate_matches(matches, counts[a], counts[b])
        if not len(matches):
            continue
        lookup_b = np.full(counts[a], -1, dtype=np.int32)
        lookup_score = np.zeros(counts[a], dtype=np.float32)
        lookup_b[raw_matches[:, 0]] = raw_matches[:, 1]
        lookup_score[raw_matches[:, 0]] = raw_scores
        if not np.array_equal(lookup_b[matches[:, 0]], matches[:, 1]):
            raise ValueError("Verified matches do not map to raw feature IDs")
        confidence = lookup_score[matches[:, 0]]
        if not np.isfinite(confidence).all():
            raise ValueError("Nonfinite match confidence")
        edges_a.append(matches[:, 0] + offsets[a])
        edges_b.append(matches[:, 1] + offsets[b])
        scores.append(confidence)
        pair_count += 1
    edges_a, edges_b, scores = np.concatenate(edges_a), np.concatenate(edges_b), np.concatenate(scores)
    order = np.lexsort((edges_b, edges_a, -scores))
    uf = ImageDisjointUnionFind(image_ids)
    decisions = {"merged": 0, "cycle": 0, "conflict": 0}
    decision_score_bins = {key: np.zeros(10, dtype=np.int64) for key in decisions}
    for index, edge in enumerate(order):
        outcome = uf.merge(edges_a[edge], edges_b[edge])
        decisions[outcome] += 1
        decision_score_bins[outcome][min(9, max(0, int(scores[edge] * 10)))] += 1
        if index % 1000000 == 0:
            print(json.dumps({"event": "track_edges", "processed": index, "total": len(order), "decisions": decisions}), flush=True)
    minimum_length = int(data.config["min_track_length"])
    roots = np.array([uf.find(node) for node in range(node_count)], dtype=np.int32)
    good_roots = sorted(int(root) for root in np.unique(roots) if uf.size[root] >= minimum_length)
    for root in good_roots:
        assert uf.images[root].bit_count() == uf.size[root], "Duplicate image in track"
    track_ids = {root: str(index) for index, root in enumerate(good_roots)}
    manager = pymap.TracksManager()
    observations = 0
    for name in names:
        for feature_id, (x, y, scale) in enumerate(features[name]):
            root = int(roots[offsets[name] + feature_id])
            if root not in track_ids:
                continue
            r, g, b = colors[name][feature_id]
            manager.add_observation(name, track_ids[root], pymap.Observation(float(x), float(y), float(scale),
                int(r), int(g), int(b), feature_id))
            observations += 1
    data.save_tracks_manager(manager)
    lengths, frequencies = np.unique([int(uf.size[root]) for root in good_roots], return_counts=True)
    report = {"policy": "confidence_image_disjoint_v1", "uses_reference_poses": False,
        "ordering": "descending raw LoMa confidence, ascending global feature IDs for ties",
        "backend": spec, "pairs_sha256": file_hash(args.pairs),
        "input_feature_nodes": node_count, "matched_feature_nodes": int(len(np.unique(np.concatenate([edges_a, edges_b])))),
        "input_edges": len(order), "nonempty_pairs": pair_count, "decisions": decisions,
        "input_confidence_quantiles": np.quantile(scores, [0, .1, .5, .9, .99, 1]).tolist(),
        "input_confidence_exactly_one": int(np.sum(scores == 1)),
        "input_unique_confidence_values": int(len(np.unique(scores))),
        "decision_confidence_bins_0_to_1_step_point1": {key: value.tolist() for key, value in decision_score_bins.items()},
        "minimum_track_length": minimum_length, "tracks": len(good_roots), "observations": observations,
        "track_length_histogram": {str(length): int(count) for length, count in zip(lengths, frequencies)},
        "seconds": time.monotonic() - start, "tracks_sha256": file_hash(args.dataset / "tracks.csv")}
    (args.dataset / "learned-tracks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "complete", "tracks": len(good_roots), "observations": observations, "decisions": decisions}), flush=True)


if __name__ == "__main__":
    main()
