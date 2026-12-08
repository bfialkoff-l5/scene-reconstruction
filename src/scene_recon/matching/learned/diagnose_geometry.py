"""Audit pairwise matches against an existing reconstruction, as diagnostic only.

Existing poses are not ground truth. Errors quantify disagreement with that
solution rather than independently establishing which correspondences are true.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from opensfm import io

try:
    from .common import feature_path, pair_path, read_pairs, opensfm_points
except ImportError:
    from common import feature_path, pair_path, read_pairs, opensfm_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruction = json.loads(args.reconstruction.read_text())[0]
    cameras = io.cameras_from_json(reconstruction["cameras"])
    poses, bearings = {}, {}
    pairs = read_pairs(args.pairs)
    for name in sorted({name for pair in pairs for name in pair}):
        if name not in reconstruction["shots"]:
            continue
        shot = reconstruction["shots"][name]
        poses[name] = (cv2.Rodrigues(np.array(shot["rotation"]))[0], np.array(shot["translation"]))
        with np.load(feature_path(args.cache, name), allow_pickle=False) as artifact:
            width, height = int(artifact["width"]), int(artifact["height"])
            points = opensfm_points(artifact["keypoints"], width, height)
        camera = cameras[shot["camera"]]
        bearings[name] = camera.pixel_bearing_many(points[:, :2].astype(np.float64))
    report = []
    counts = {str(threshold): 0 for threshold in [1, 2, 4, 8, 16, 32]}
    total = 0
    for a, b in pairs:
        if a not in poses or b not in poses:
            continue
        verified_file = args.cache / "verified" / pair_path(args.cache, a, b).name
        with np.load(verified_file, allow_pickle=False) as verified:
            matches = verified["matches"]
        if not len(matches):
            continue
        ra, ta = poses[a]
        rb, tb = poses[b]
        rotation = rb @ ra.T
        translation = tb - rotation @ ta
        tx, ty, tz = translation
        essential = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]]) @ rotation
        ba, bb = bearings[a][matches[:, 0]], bearings[b][matches[:, 1]]
        plane_b = ba @ essential.T
        plane_a = bb @ essential
        numerator = np.abs(np.sum(bb * plane_b, axis=1))
        norm_b, norm_a = np.linalg.norm(plane_b, axis=1), np.linalg.norm(plane_a, axis=1)
        # Max of both angular point-to-epipolar-plane distances, converted with
        # the existing camera's average pixel focal length for readable units.
        camera_json = reconstruction["cameras"][reconstruction["shots"][a]["camera"]]
        focal_pixels = .5 * (camera_json.get("focal_x", camera_json.get("focal", 1)) + camera_json.get("focal_y", camera_json.get("focal", 1))) * 1920
        error = np.arcsin(np.clip(numerator / np.maximum(np.minimum(norm_b, norm_a), 1e-12), 0, 1)) * focal_pixels
        with np.load(pair_path(args.cache, a, b), allow_pickle=False) as raw:
            confidence = np.zeros(len(bearings[a]), dtype=np.float32)
            confidence[raw["matches"][:, 0]] = raw["scores"]
        scores = confidence[matches[:, 0]]
        row = {"a": a, "b": b, "count": len(matches), "baseline_metres": float(np.linalg.norm(translation)),
               "error_pixels_quantiles": np.quantile(error, [.1, .5, .9, .99]).tolist(),
               "confidence_quantiles": np.quantile(scores, [.1, .5, .9]).tolist(),
               "within_pixels": {str(t): int(np.sum(error <= t)) for t in [1, 2, 4, 8, 16, 32]},
               "score_error_counts": {str(s): {str(t): int(np.sum((scores >= s) & (error <= t))) for t in [4, 8, 16]}
                                      for s in [.1, .2, .5, .8, .95]}}
        for threshold, count in row["within_pixels"].items():
            counts[threshold] += count
        total += len(matches)
        report.append(row)
    args.output.write_text(json.dumps({"warning": "Existing reconstruction is diagnostic, not ground truth", "total_matches": total,
        "within_pixels": counts, "pairs": report}, indent=2) + "\n")
    print(json.dumps({"total_matches": total, "within_pixels": counts, "pairs": len(report)}))


if __name__ == "__main__":
    main()
