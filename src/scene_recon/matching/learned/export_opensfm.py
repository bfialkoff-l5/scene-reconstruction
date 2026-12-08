"""Import neutral features/matches into a fresh OpenSfM dataset.

Run inside ODM's Python environment after extract_metadata and before
create_tracks. This does NOT invoke native detect_features or match_features.
Geometric verification uses OpenSfM's Brown-camera bearing RANSAC unchanged.
"""
import argparse
import json
import time
import multiprocessing
from pathlib import Path

import numpy as np

try:
    from .common import atomic_npz, feature_path, file_hash, opensfm_points, pair_path, read_pairs, validate_matches
except ImportError:
    from common import atomic_npz, feature_path, file_hash, opensfm_points, pair_path, read_pairs, validate_matches


_STATE = {}


def verify_pair(pair):
    """Fork workers inherit read-only points/cameras; each writes a distinct cache."""
    from opensfm import matching
    import cv2
    cv2.setNumThreads(1)
    a, b = pair
    state = _STATE
    start = time.monotonic()
    neutral_path = pair_path(state["cache"], a, b)
    neutral_sha256 = file_hash(neutral_path)
    with np.load(neutral_path, allow_pickle=False) as neutral:
        if str(neutral["fingerprint"]) != state["fingerprint"] or str(neutral["source_hash_a"]) != state["hashes"][a] or str(neutral["source_hash_b"]) != state["hashes"][b]:
            raise ValueError("Stale pair cache: " + a + " " + b)
        raw = neutral["matches"].astype(np.int32)
    validate_matches(raw, state["counts"][a], state["counts"][b])
    verified_path = state["cache"] / "verified" / pair_path(state["cache"], a, b).name
    if verified_path.exists():
        with np.load(verified_path, allow_pickle=False) as previous:
            if str(previous["settings"]) != state["settings"] or str(previous["pair_sha256"]) != neutral_sha256:
                raise ValueError("Verified cache settings changed")
            verified = previous["matches"].copy()
    else:
        verified = matching.robust_match(state["points"][a], state["points"][b], state["cameras"][a], state["cameras"][b], raw, state["config"])
        verified = np.asarray(verified, dtype=np.int32).reshape(-1, 2)
        if len(verified) < state["minimum_inliers"]:
            verified = np.empty((0, 2), dtype=np.int32)
        atomic_npz(verified_path, matches=verified, settings=state["settings"], pair_sha256=neutral_sha256)
    return a, b, verified, {"a": a, "b": b, "tentative": len(raw), "verified": len(verified), "seconds": time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--minimum-inliers", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--observation-sigma-pixels", type=float, required=True,
                        help="Explicit BA observation standard deviation; learned features have no detector scale")
    parser.add_argument("--verification-camera-models", type=Path,
                        help="Optional baseline cameras for geometric verification; BA cameras stay in dataset")
    args = parser.parse_args()
    from opensfm import dataset, features, io
    data = dataset.DataSet(str(args.dataset))
    # Prevent learned descriptors being quantized to uchar or RootSIFT-transformed.
    # Reconstruction uses tracks; SIFT here selects only float32 serialization.
    data.config.update(feature_type="SIFT", feature_root=False, sift_root=False)
    verification_camera_file = args.verification_camera_models or (args.dataset / "camera_models.json")
    cameras = io.cameras_from_json(json.loads(verification_camera_file.read_text()))
    spec = json.loads((args.cache / "backend.json").read_text())
    fingerprint = spec["fingerprint"]
    pairs = read_pairs(args.pairs)
    settings = json.dumps({"fingerprint": fingerprint, "minimum_inliers": args.minimum_inliers,
        "config": data.config, "camera_models_sha256": file_hash(args.dataset / "camera_models.json"),
        "verification_camera_models_sha256": file_hash(verification_camera_file),
        "observation_sigma_pixels": args.observation_sigma_pixels}, sort_keys=True)
    names = sorted({name for pair in pairs for name in pair})
    available = set(data.images())
    if set(names) != available:
        raise ValueError("Pair list must cover every dataset image exactly within its namespace")
    # Refuse to mix feature-ID namespaces with an existing reconstruction.
    if (args.dataset / "tracks.csv").exists() or (args.dataset / "reconstruction.json").exists():
        raise ValueError("Use a fresh dataset; tracks/reconstruction already exist")
    points = {}
    image_cameras = {}
    hashes = {}
    counts = {}
    for name in names:
        with np.load(feature_path(args.cache, name), allow_pickle=False) as neutral:
            if str(neutral["fingerprint"]) != fingerprint:
                raise ValueError("Feature fingerprint mismatch: " + name)
            hashes[name] = str(neutral["source_hash"])
            if file_hash(data._image_file(name)) != hashes[name]:
                raise ValueError("Source image differs from feature input: " + name)
            exif = data.load_exif(name)
            width, height = int(neutral["width"]), int(neutral["height"])
            if (width, height) != (exif["width"], exif["height"]):
                raise ValueError("Image dimensions differ from EXIF: " + name)
            point = opensfm_points(neutral["keypoints"], width, height, args.observation_sigma_pixels)
            data.save_features(name, features.FeaturesData(point,
                neutral["descriptors"].astype(np.float32), neutral["colors"].copy(), None))
            points[name] = point
            image_cameras[name] = cameras[exif["camera"]]
            counts[name] = len(point)
    by_image = {name: {} for name in names}
    reports = []
    _STATE.update(cache=args.cache, fingerprint=fingerprint, hashes=hashes, counts=counts,
        settings=settings, points=points, cameras=image_cameras, config=data.config,
        minimum_inliers=args.minimum_inliers)
    pool = multiprocessing.get_context("fork").Pool(args.workers) if args.workers > 1 else None
    results = pool.imap(verify_pair, pairs, chunksize=8) if pool else map(verify_pair, pairs)
    for index, (a, b, verified, pair_report) in enumerate(results):
        by_image[a][b] = verified
        reports.append(pair_report)
        if index % 100 == 0:
            print(json.dumps({"event": "verified", "index": index + 1, "total": len(pairs), **reports[-1]}), flush=True)
    if pool:
        pool.close()
        pool.join()
    for name, matches in by_image.items():
        data.save_matches(name, matches)
    report = {"backend": spec, "feature_counts": counts, "pairs": reports,
        "minimum_inliers": args.minimum_inliers, "serialization_feature_type": "SIFT-float32",
        "observation_sigma_pixels": args.observation_sigma_pixels,
        "verification_camera_models": str(verification_camera_file),
        "verification_camera_models_sha256": file_hash(verification_camera_file),
        "coordinate_convention": "OpenSfM-(pixel+.5-size/2)/max(size)",
        "config": data.config}
    (args.dataset / "learned-matching.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "complete", "pairs": len(pairs), "verified_pairs": sum(row["verified"] > 0 for row in reports), "inliers": sum(row["verified"] for row in reports)}), flush=True)


if __name__ == "__main__":
    main()
