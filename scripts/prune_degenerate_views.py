#!/usr/bin/env python3
"""Drop a degenerate camera sub-cluster from an OpenSfM reconstruction.

Incremental SfM can tack a whole flight segment on at a broken scale: every
point those cameras observe lands at ~0 depth (collapsed onto the camera). In
OpenMVS 2.2.0 (ODM gpu / 3.6.0) this yields neighbor-view scale factors in the
tens-of-thousands, corrupts the neighbor structure, and aborts dense matching
with a multi-terabyte OpenCV allocation ("strange values in the reconstruction").

We use the *undistorted* NVM (which carries observations) to:
  1. flag cameras whose observations are mostly at near-zero/behind depth, and
  2. flag points that would still be degenerate among the surviving cameras,
then rewrite undistorted/reconstruction.json (after a .bak) removing those shots
and points (points matched to the JSON by coordinate). Re-densify with
`--rerun-from openmvs` to re-export a clean scene.mvs.

Run against:  opensfm/undistorted/  (expects reconstruction.nvm + reconstruction.json)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path


def quat_row3(qw, qx, qy, qz):
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return (2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy))


def parse_nvm(path: Path):
    toks = path.read_text().split()
    i = 0
    assert toks[i] == "NVM_V3"; i += 1
    ncam = int(toks[i]); i += 1
    cams = []
    for _ in range(ncam):
        name = toks[i]
        qw, qx, qy, qz = map(float, toks[i + 2:i + 6])
        cx, cy, cz = map(float, toks[i + 6:i + 9])
        i += 11
        cams.append((name.split("/")[-1], quat_row3(qw, qx, qy, qz), (cx, cy, cz)))
    npts = int(toks[i]); i += 1
    points = []  # (coord, [cam_idx,...])
    for _ in range(npts):
        X = tuple(map(float, toks[i:i + 3])); i += 3; i += 3
        nm = int(toks[i]); i += 1
        obs = []
        for _ in range(nm):
            obs.append(int(toks[i])); i += 4
        points.append((X, obs))
    return cams, points


def depth(cam, X):
    _, r3, C = cam
    return r3[0] * (X[0] - C[0]) + r3[1] * (X[1] - C[1]) + r3[2] * (X[2] - C[2])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("undistorted_dir", type=Path, help="opensfm/undistorted directory")
    ap.add_argument("--bad-cam-frac", type=float, default=0.5, help="drop cameras with at least this fraction of near-zero/behind-depth observations")
    ap.add_argument("--near-depth", type=float, default=1.0, help="depth below this (scene units) counts as degenerate")
    ap.add_argument("--surv-min-depth", type=float, default=2.0, help="after camera removal, drop points whose min surviving depth is below this")
    ap.add_argument("--surv-max-ratio", type=float, default=20.0, help="after camera removal, drop points whose surviving depth ratio exceeds this")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    nvm = args.undistorted_dir / "reconstruction.nvm"
    rj = args.undistorted_dir / "reconstruction.json"
    cams, points = parse_nvm(nvm)

    tot = defaultdict(int); bad = defaultdict(int)
    for X, obs in points:
        for ci in obs:
            tot[ci] += 1
            if depth(cams[ci], X) < args.near_depth:
                bad[ci] += 1
    degen_cam = {ci for ci in tot if tot[ci] and bad[ci] / tot[ci] >= args.bad_cam_frac}
    degen_names = {cams[ci][0] for ci in degen_cam}
    print(f"cameras: {len(cams)}  degenerate (>= {args.bad_cam_frac:.0%} bad-depth obs): {len(degen_cam)}")

    # points still degenerate among surviving cameras -> drop by coordinate
    drop_coords = set()
    n_no_surv = 0
    for X, obs in points:
        surv = [depth(cams[ci], X) for ci in obs if ci not in degen_cam]
        pos = [d for d in surv if d > 1e-6]
        if not pos:
            n_no_surv += 1  # export will drop these anyway once cameras are gone
            continue
        if min(pos) < args.surv_min_depth or (max(pos) / min(pos)) > args.surv_max_ratio:
            drop_coords.add(tuple(round(v, 6) for v in X))
    print(f"points flagged degenerate among survivors (drop by coord): {len(drop_coords)}")
    print(f"points with no surviving observation (export drops naturally): {n_no_surv}")

    recs = json.loads(rj.read_text())
    rec = recs[0]
    shots = rec["shots"]; pts = rec["points"]
    keep_shots = {k: v for k, v in shots.items() if k not in degen_names}
    matched = 0
    keep_pts = {}
    for pid, p in pts.items():
        key = tuple(round(v, 6) for v in p["coordinates"])
        if key in drop_coords:
            matched += 1
            continue
        keep_pts[pid] = p
    print(f"shots: {len(shots)} -> {len(keep_shots)} (removed {len(shots) - len(keep_shots)})")
    print(f"points: {len(pts)} -> {len(keep_pts)} (coord-matched drops: {matched} of {len(drop_coords)} flagged)")

    if args.dry_run:
        print("\n[dry-run] no file written")
        return
    rec["shots"] = keep_shots
    rec["points"] = keep_pts
    backup = rj.with_suffix(rj.suffix + ".degenbak")
    if not backup.exists():
        shutil.copy2(rj, backup)
        print(f"backed up -> {backup}")
    rj.write_text(json.dumps(recs))
    print(f"wrote pruned reconstruction -> {rj}")


if __name__ == "__main__":
    main()
