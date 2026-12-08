#!/usr/bin/env python3
"""Strip far-outlier 3D points from an OpenSfM reconstruction.

A handful of degenerate triangulations (points millions of units from the
scene) make OpenMVS size a single depthmap into the terabyte range and abort
with an OpenCV OOM ("strange values in the reconstruction"). Lowering
--pc-quality cannot fix an overflow; the degenerate seeds must be removed.

This rewrites <reconstruction.json> in place (after a .bak backup), dropping any
point whose distance from the per-axis median exceeds --max-dist. Run it against
the *undistorted* reconstruction that feeds scene.mvs:

    opensfm/undistorted/reconstruction.json

then re-densify with `--rerun-from openmvs` (ODM wipes the openmvs dir and
re-exports a clean scene.mvs from the cleaned reconstruction).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def clean(path: Path, max_dist: float, dry_run: bool) -> None:
    recs = json.loads(path.read_text())
    total_removed = 0
    for rec in recs:
        pts = rec.get("points", {})
        if not pts:
            continue
        coords = [p["coordinates"] for p in pts.values()]
        med = [_median([c[a] for c in coords]) for a in range(3)]
        keep, drop = {}, []
        for pid, p in pts.items():
            d = math.dist(p["coordinates"], med)
            if d > max_dist:
                drop.append((d, pid, p["coordinates"]))
            else:
                keep[pid] = p
        drop.sort(reverse=True)
        total_removed += len(drop)
        print(f"reconstruction: {len(pts)} points, median={[round(x, 1) for x in med]}")
        print(f"  dropping {len(drop)} points beyond {max_dist} units from median:")
        for d, pid, c in drop[:25]:
            print(f"    {pid}: dist={d:.1f} coord={[round(x, 1) for x in c]}")
        if len(drop) > 25:
            print(f"    ... and {len(drop) - 25} more")
        rec["points"] = keep

    if dry_run:
        print(f"\n[dry-run] would remove {total_removed} points; no file written")
        return

    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"\nbacked up original -> {backup}")
    path.write_text(json.dumps(recs))
    print(f"wrote cleaned reconstruction ({total_removed} points removed) -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reconstruction", type=Path, help="path to (undistorted) reconstruction.json")
    ap.add_argument("--max-dist", type=float, default=1500.0, help="drop points farther than this from the per-axis median (default 1500)")
    ap.add_argument("--dry-run", action="store_true", help="report only, do not write")
    args = ap.parse_args()
    clean(args.reconstruction, args.max_dist, args.dry_run)


if __name__ == "__main__":
    main()
