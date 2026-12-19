#!/usr/bin/env python3
"""
Parallel post-detect_features keypoint ROI filter for OpenSfM `.features.npz`.

Why this exists:
  Stock `opendronemap/odm:3.6.1-gpu` patches `opensfm/masking.py:63` with
  `# ODM fork hack: we never mask features`, returning all True.
  Filtering `.features.npz` right after `2a_detect_features` (before VLAD64 and
  feature matching) drops propeller-blade corners (TL/TR 390x345 @ 1080p) and
  the top 12% horizon/sky grazing strip cleanly with zero container patches.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


def compute_keep_mask_for_normalized_points(
    points: np.ndarray,
    width: int,
    height: int,
    *,
    prop_tl_x: float = 390.0,
    prop_tl_y: float = 345.0,
    prop_tr_x: float = 390.0,
    prop_tr_y: float = 345.0,
    top_horizon_frac: float = 0.12,
    ref_width: float = 1920.0,
    ref_height: float = 1080.0,
) -> np.ndarray:
    """Return boolean mask of OpenSfM normalized feature points to KEEP."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros((0,), dtype=bool)
    w = float(width)
    h = float(height)
    scale = max(w, h)
    u = pts[:, 0] * scale + (w - 1.0) * 0.5
    v = pts[:, 1] * scale + (h - 1.0) * 0.5

    sx = w / float(ref_width)
    sy = h / float(ref_height)
    tl_x = float(prop_tl_x) * sx
    tl_y = float(prop_tl_y) * sy
    tr_x = float(prop_tr_x) * sx
    tr_y = float(prop_tr_y) * sy
    top_y = float(top_horizon_frac) * h

    in_top = v < top_y
    in_tl = (u < tl_x) & (v < tl_y)
    in_tr = (u > (w - tr_x)) & (v < tr_y)
    drop = in_top | in_tl | in_tr
    return ~drop


def _load_image_dims(osfm_dir: Path) -> tuple[dict[str, tuple[int, int]], tuple[int, int]]:
    """Read (width, height) per image from opensfm/exif/*.exif and camera_models.json."""
    default_wh = (1920, 1080)
    cam_path = osfm_dir / "camera_models.json"
    if cam_path.is_file():
        try:
            cams = json.loads(cam_path.read_text(encoding="utf-8"))
            if cams:
                c0 = next(iter(cams.values()))
                default_wh = (int(c0["width"]), int(c0["height"]))
        except Exception:
            pass
    dims: dict[str, tuple[int, int]] = {}
    exif_dir = osfm_dir / "exif"
    if exif_dir.is_dir():
        for p in exif_dir.glob("*.exif"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                im_name = p.name[: -len(".exif")]
                dims[im_name] = (int(d.get("width", default_wh[0])), int(d.get("height", default_wh[1])))
            except Exception:
                continue
    return dims, default_wh


def filter_one_feature_file(
    npz_path: Path,
    width: int,
    height: int,
    *,
    prop_tl_x: float = 390.0,
    prop_tl_y: float = 345.0,
    prop_tr_x: float = 390.0,
    prop_tr_y: float = 345.0,
    top_horizon_frac: float = 0.12,
    min_keep: int = 50,
) -> tuple[int, int]:
    """Filter a single OpenSfM `.features.npz` atomically in place. Returns (before, after)."""
    with np.load(npz_path, allow_pickle=False) as data:
        keys = list(data.files)
        if "points" not in keys:
            return 0, 0
        pts = data["points"]
        n_before = int(len(pts))
        if n_before == 0:
            return 0, 0
        keep = compute_keep_mask_for_normalized_points(
            pts,
            width,
            height,
            prop_tl_x=prop_tl_x,
            prop_tl_y=prop_tl_y,
            prop_tr_x=prop_tr_x,
            prop_tr_y=prop_tr_y,
            top_horizon_frac=top_horizon_frac,
        )
        n_after = int(np.count_nonzero(keep))
        if n_after == n_before or n_after < int(min_keep):
            return n_before, n_before
        out: dict[str, Any] = {}
        for k in keys:
            arr = data[k]
            if getattr(arr, "ndim", 0) >= 1 and arr.shape[0] == n_before:
                out[k] = arr[keep]
            else:
                out[k] = arr

    tmp = npz_path.with_name(npz_path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(npz_path)
    return n_before, n_after


def filter_opensfm_features_dir(
    osfm_dir: Path | str,
    *,
    prop_tl_x: float = 390.0,
    prop_tl_y: float = 345.0,
    prop_tr_x: float = 390.0,
    prop_tr_y: float = 345.0,
    top_horizon_frac: float = 0.12,
    threads: int = 16,
) -> dict[str, Any]:
    """Filter all `opensfm/features/*.features.npz` in parallel."""
    t0 = time.monotonic()
    osfm_p = Path(osfm_dir)
    feat_dir = osfm_p / "features"
    if not feat_dir.is_dir():
        raise FileNotFoundError(f"OpenSfM features dir not found: {feat_dir}")
    files = sorted(feat_dir.glob("*.features.npz"))
    dims, default_wh = _load_image_dims(osfm_p)

    def _work(p: Path) -> tuple[int, int]:
        im_name = p.name[: -len(".features.npz")]
        w, h = dims.get(im_name, default_wh)
        return filter_one_feature_file(
            p,
            w,
            h,
            prop_tl_x=prop_tl_x,
            prop_tl_y=prop_tl_y,
            prop_tr_x=prop_tr_x,
            prop_tr_y=prop_tr_y,
            top_horizon_frac=top_horizon_frac,
        )

    tot_before = 0
    tot_after = 0
    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as ex:
        for b, a in ex.map(_work, files):
            tot_before += b
            tot_after += a

    dropped = tot_before - tot_after
    pct = (100.0 * dropped / max(1, tot_before))
    summary = {
        "files_processed": len(files),
        "features_before": tot_before,
        "features_after": tot_after,
        "features_dropped": dropped,
        "dropped_pct": round(pct, 2),
        "prop_tl": [float(prop_tl_x), float(prop_tl_y)],
        "prop_tr": [float(prop_tr_x), float(prop_tr_y)],
        "top_horizon_frac": float(top_horizon_frac),
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    print(
        f"[feature_mask] Filtered {len(files):,} feature files in {summary['runtime_sec']:.2f}s: "
        f"{tot_before:,} -> {tot_after:,} (-{dropped:,}, -{pct:.2f}% propeller+top-{top_horizon_frac*100:.0f}%)",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-detect_features propeller + horizon ROI keypoint filter.")
    ap.add_argument("--opensfm-dir", type=Path, required=True)
    ap.add_argument("--prop-tl-x", type=float, default=390.0)
    ap.add_argument("--prop-tl-y", type=float, default=345.0)
    ap.add_argument("--prop-tr-x", type=float, default=390.0)
    ap.add_argument("--prop-tr-y", type=float, default=345.0)
    ap.add_argument("--top-horizon-frac", type=float, default=0.12)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    filter_opensfm_features_dir(
        args.opensfm_dir,
        prop_tl_x=args.prop_tl_x,
        prop_tl_y=args.prop_tl_y,
        prop_tr_x=args.prop_tr_x,
        prop_tr_y=args.prop_tr_y,
        top_horizon_frac=args.top_horizon_frac,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
