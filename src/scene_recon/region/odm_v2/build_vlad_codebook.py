#!/usr/bin/env python3
"""
Build a deterministic per-run 64-center float32 SIFT-VLAD codebook (`sift_vlad_64.npz`)
sampled evenly across flights from OpenSfM's extracted SIFT/RootSIFT features.

Runs inside `opendronemap/odm:3.6.1-gpu` after `opensfm detect_features`.
"""
import argparse
import glob
import os
import time
from collections import defaultdict

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def parse_flight_key(filename: str) -> str:
    base = os.path.basename(filename)
    if "__" in base:
        return base.split("__")[0]
    parts = base.split("_")
    if len(parts) >= 3:
        return "_".join(parts[:3])
    return "all"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="/datasets/odm_input/opensfm/features")
    ap.add_argument("--output", default="/datasets/sift_vlad_64.npz")
    ap.add_argument("--clusters", type=int, default=64)
    ap.add_argument("--target-samples", type=int, default=320000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    feat_files = sorted(glob.glob(os.path.join(args.features_dir, "*.features.npz")))
    if not feat_files:
        raise RuntimeError(f"No .features.npz files found in {args.features_dir}")

    by_flight = defaultdict(list)
    for fp in feat_files:
        by_flight[parse_flight_key(fp)].append(fp)

    flights = sorted(by_flight.keys())
    rng = np.random.default_rng(args.seed)
    per_flight_target = max(5000, args.target_samples // max(1, len(flights)))

    sampled = []
    print(f"Building {args.clusters}-center float32 VLAD codebook from {len(feat_files)} feature files across {len(flights)} flight groups:")
    for fl in flights:
        fl_files = sorted(by_flight[fl])
        per_img = max(16, int(np.ceil(per_flight_target / len(fl_files))))
        fl_count = 0
        for fp in fl_files:
            with np.load(fp) as z:
                desc = z["descriptors"]
            if desc is None or len(desc) == 0:
                continue
            desc = np.asarray(desc, dtype=np.float32)
            n = desc.shape[0]
            if n > per_img:
                idx = rng.choice(n, size=per_img, replace=False)
                desc = desc[idx]
            sampled.append(desc)
            fl_count += desc.shape[0]
        print(f"  flight={fl}: {len(fl_files)} imgs -> {fl_count:,} descriptors sampled")

    X = np.vstack(sampled).astype(np.float32, copy=False)
    print(f"Total sampled descriptors: {X.shape} ({X.dtype}), range=[{X.min():.4f}, {X.max():.4f}]")

    kmeans = MiniBatchKMeans(
        n_clusters=args.clusters,
        random_state=args.seed,
        batch_size=8192,
        n_init=3,
        max_iter=200,
        verbose=0,
    )
    kmeans.fit(X)
    words = kmeans.cluster_centers_.astype(np.float32)
    frequencies = np.ones((args.clusters,), dtype=np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, words=words, frequencies=frequencies)
    print(
        f"Saved VLAD codebook to {args.output}: words={words.shape} ({words.dtype}), "
        f"frequencies={frequencies.shape} ({frequencies.dtype}) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
