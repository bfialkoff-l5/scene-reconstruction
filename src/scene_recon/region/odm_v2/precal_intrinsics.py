#!/usr/bin/env python3
"""Internal single-pass camera intrinsics pre-pass (`2b5_precal_intrinsics`) for `region-odm-v2`.

Eliminates close-target lab focus breathing (typically 4–6% focal length bias) inside a
single `scene-recon-odm-v2` run without mutating raw inputs or re-extracting SIFT features:

  1. `select_precal_subset`: deterministically stratifies up to `max_images` evenly across
     flights and spatially/temporally along each flight for balanced cross-flight overlap
     and yaw diversity.
  2. `prepare_precal_workspace`: builds an isolated workspace by hardlinking ONLY the
     subset's raw PNGs, pre-extracted `opensfm/features/*.features.npz`, `opensfm/exif/*.exif`,
     `sift_vlad_64.npz`, and prebuilt C++ `.so` kernels, plus filtered `image_list.txt`,
     `geo.txt`, and `images.json`.
  3. `evaluate_precal_promotion`: enforces strict safety gates (registration fraction,
     zero negative depths, median reprojection error, focal & principal-point bounds) and
     decides whether to promote the infinity-focused Brown camera `K_precal` over the lab seed.
  4. `promote_precal_camera`: writes the accepted `K_precal` (with `*_prior` fields) into
     `<odm_input>/opensfm/camera_models*.json` and `<workspace>/cameras.precal.json` while
     keeping `cameras.lab_seed.json` and `cameras.seed_raw.json` completely untouched.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .pose_io import (
    brown_dict_to_pixel_params,
    clean_brown_camera_entry,
    load_geo_txt,
    parse_shot_filename,
)


def _link_or_copy(src: str | Path, dst: str | Path) -> str:
    """Hardlink `src` -> `dst` when on the same filesystem, else `shutil.copy2`."""
    src_s = str(src)
    dst_s = str(dst)
    os.makedirs(os.path.dirname(os.path.abspath(dst_s)), exist_ok=True)
    if os.path.exists(dst_s):
        os.unlink(dst_s)
    try:
        os.link(src_s, dst_s)
        return "linked"
    except OSError:
        shutil.copy2(src_s, dst_s)
        return "copied"


def _flight_key_and_frame(image_name: str) -> tuple[str, int]:
    """Parse `(flight_slug, frame_number)` with deterministic single-flight fallback."""
    base = os.path.basename(image_name)
    flight, _stream, frame_num = parse_shot_filename(base)
    return (flight if flight else "default"), frame_num


def _allocate_flight_quotas(flight_sizes: Mapping[str, int], max_images: int) -> dict[str, int]:
    """Water-filling balanced quota allocation across flights summing to `min(max_images, total)`."""
    flights = sorted(flight_sizes.keys())
    total = sum(flight_sizes[f] for f in flights)
    target = min(max(0, int(max_images)), total)
    quotas = {f: 0 for f in flights}
    remaining = target

    active = [f for f in flights if flight_sizes[f] > 0]
    while remaining > 0 and active:
        base_share = remaining // len(active)
        if base_share == 0:
            # Distribute leftover slots one-by-one in deterministic sorted flight order
            for f in active:
                if remaining <= 0:
                    break
                if quotas[f] < flight_sizes[f]:
                    quotas[f] += 1
                    remaining -= 1
            break

        next_active: list[str] = []
        progressed = False
        for f in active:
            cap = flight_sizes[f] - quotas[f]
            add = min(cap, base_share)
            quotas[f] += add
            remaining -= add
            if add > 0:
                progressed = True
            if quotas[f] < flight_sizes[f]:
                next_active.append(f)
        active = next_active
        if not progressed:
            break

    return quotas


def _compute_forward_footprints(
    ordered_by_flight: Mapping[str, Sequence[str]],
    geo_coords: Mapping[str, Sequence[float]] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Compute forward-shifted 2D ground-footprint proxies and unit heading vectors.

    Forward-looking oblique aerial cameras view ground patches ahead of the drone GPS
    along the local flight velocity vector, while nadir cameras view directly below.
    Using a bounded forward lookahead `L = min(90.0, 0.15 * site_span)` when `site_span > 150 m`
    aligns overlapping ground footprints across flights on oblique surveys while remaining
    well inside the footprint overlap of nadir surveys.
    """
    if not geo_coords:
        return {}, {}, 0.0

    raw_by_flight: dict[str, list[tuple[str, np.ndarray | None]]] = {}
    all_pts: list[np.ndarray] = []
    for fl in sorted(ordered_by_flight.keys()):
        entries: list[tuple[str, np.ndarray | None]] = []
        for nm in ordered_by_flight[fl]:
            c = geo_coords.get(nm)
            if c is None:
                c = geo_coords.get(os.path.basename(nm))
            if c is not None and len(c) >= 2:
                arr = np.asarray(c[:2], dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    entries.append((nm, arr))
                    all_pts.append(arr)
                    continue
            entries.append((nm, None))
        raw_by_flight[fl] = entries

    if not all_pts:
        return {}, {}, 0.0

    xy_all = np.asarray(all_pts, dtype=np.float64)
    site_span = float(math.hypot(float(np.ptp(xy_all[:, 0])), float(np.ptp(xy_all[:, 1]))))
    lookahead_m = min(90.0, 0.15 * site_span) if (len(ordered_by_flight) >= 2 and site_span > 150.0) else 0.0

    footprints: dict[str, np.ndarray] = {}
    headings: dict[str, np.ndarray] = {}
    for fl, entries in raw_by_flight.items():
        n = len(entries)
        for i, (nm, pt) in enumerate(entries):
            if pt is None:
                continue
            if n < 2:
                footprints[nm] = pt.copy()
                continue
            # Local tangent vector over +/-2 frames for noise-free heading
            p_prev = None
            for k in range(max(0, i - 2), i):
                if entries[k][1] is not None:
                    p_prev = entries[k][1]
                    break
            p_next = None
            for k in range(min(n - 1, i + 2), i, -1):
                if entries[k][1] is not None:
                    p_next = entries[k][1]
                    break
            p0 = p_prev if p_prev is not None else pt
            p1 = p_next if p_next is not None else pt
            v = p1 - p0
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-3:
                u = v / nrm
                headings[nm] = u
                footprints[nm] = pt + lookahead_m * u if lookahead_m > 0.0 else pt.copy()
            else:
                footprints[nm] = pt.copy()

    return footprints, headings, lookahead_m


def _find_multiflight_overlap_center(
    ordered_by_flight: Mapping[str, Sequence[str]],
    footprint_xy: Mapping[str, np.ndarray] | None,
    heading_xy: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Find the `(center_xy, heading_dir)` hotspot maximizing SIFT-compatible multi-flight overlap.

    On oblique multi-flight aerial surveys, SIFT cross-flight matching requires both
    overlapping ground footprints AND compatible viewing directions (within ~65 deg).
    A vectorized coarse grid search over `(E, N, compass_dir)` maximizing
    `(flights_covered, min_frames_per_flight, total_frames)` locates a shared ground
    corridor where all flights look at the same terrain from matchable viewing angles,
    guaranteeing single-component SfM connectivity with strong cross-flight tracks.
    """
    if not footprint_xy:
        return None, None

    flight_fps: list[np.ndarray] = []
    flight_dirs: list[np.ndarray] = []
    has_all_headings = bool(heading_xy)
    for fl in sorted(ordered_by_flight.keys()):
        pts = []
        dirs = []
        for nm in ordered_by_flight[fl]:
            if nm in footprint_xy:
                pts.append(footprint_xy[nm])
                if heading_xy and nm in heading_xy:
                    dirs.append(heading_xy[nm])
                else:
                    dirs.append(np.array([0.0, 0.0], dtype=np.float64))
                    has_all_headings = False
        if pts:
            flight_fps.append(np.asarray(pts, dtype=np.float64))
            flight_dirs.append(np.asarray(dirs, dtype=np.float64))

    if not flight_fps:
        return None, None
    all_xy = np.vstack(flight_fps)
    med_xy = np.median(all_xy, axis=0)
    if len(flight_fps) <= 1:
        return med_xy, None

    e_min, n_min = float(np.percentile(all_xy[:, 0], 10)), float(np.percentile(all_xy[:, 1], 10))
    e_max, n_max = float(np.percentile(all_xy[:, 0], 90)), float(np.percentile(all_xy[:, 1], 90))
    span = max(e_max - e_min, n_max - n_min)
    if span < 50.0:
        return med_xy, None

    grid_n = 17
    es = np.linspace(e_min, e_max, grid_n)
    ns = np.linspace(n_min, n_max, grid_n)
    ge, gn = np.meshgrid(es, ns)
    centers = np.column_stack([ge.ravel(), gn.ravel()])  # (M, 2)

    radius = max(110.0, min(150.0, 0.25 * span))
    r2 = radius * radius
    dist_med = np.linalg.norm(centers - med_xy[None, :], axis=1)

    # First try heading-aligned multi-flight overlap across 8 compass directions
    if has_all_headings:
        compass_dirs = [
            np.array([math.cos(a), math.sin(a)], dtype=np.float64)
            for a in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        ]
        # Precompute per-flight spatial mask (M, N_fi)
        near_masks = []
        for pts in flight_fps:
            de = centers[:, 0:1] - pts[None, :, 0]
            dn = centers[:, 1:2] - pts[None, :, 1]
            near_masks.append((de * de + dn * dn) <= r2)

        best_key: tuple[int, int, int, float] | None = None
        best_center: np.ndarray | None = None
        best_dir: np.ndarray | None = None
        for dvec in compass_dirs:
            counts = np.zeros((len(centers), len(flight_fps)), dtype=np.int32)
            for fi, (nmask, fdirs) in enumerate(zip(near_masks, flight_dirs)):
                aligned = (fdirs @ dvec) >= 0.4  # within ~66 deg
                counts[:, fi] = np.sum(nmask & aligned[None, :], axis=1)
            n_cov = np.sum(counts >= 4, axis=1)
            min_cnt = np.min(counts, axis=1)
            tot_cnt = np.sum(counts, axis=1)
            idx = max(
                range(len(centers)),
                key=lambda i: (int(n_cov[i]), int(min_cnt[i]), int(tot_cnt[i]), -float(dist_med[i])),
            )
            cand_key = (int(n_cov[idx]), int(min_cnt[idx]), int(tot_cnt[idx]), -float(dist_med[idx]))
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_center = centers[idx]
                best_dir = dvec

        # Use heading-aligned hotspot whenever it covers >= 2 flights with strong overlap
        if best_key is not None and best_key[0] >= min(2, len(flight_fps)) and best_key[2] >= 12:
            return best_center, best_dir

    # Fallback: purely spatial multi-flight overlap center (e.g. static/no-velocity or opposing-only)
    counts = np.zeros((len(centers), len(flight_fps)), dtype=np.int32)
    for fi, pts in enumerate(flight_fps):
        de = centers[:, 0:1] - pts[None, :, 0]
        dn = centers[:, 1:2] - pts[None, :, 1]
        counts[:, fi] = np.sum((de * de + dn * dn) <= r2, axis=1)

    n_covered = np.sum(counts > 0, axis=1)
    min_cnt = np.min(counts, axis=1)
    tot_cnt = np.sum(counts, axis=1)
    best_idx = max(
        range(len(centers)),
        key=lambda i: (int(n_covered[i]), int(min_cnt[i]), int(tot_cnt[i]), -float(dist_med[i])),
    )
    return centers[best_idx], None


def _build_flight_strided_windows(
    ordered_names: Sequence[str],
    geo_coords: Mapping[str, Sequence[float]] | None,
    quota: int,
    *,
    footprint_xy: Mapping[str, np.ndarray] | None = None,
    heading_xy: Mapping[str, np.ndarray] | None = None,
    max_step_m: float = 12.0,
    window_step_m: float = 12.0,
    force_window: bool = False,
) -> list[tuple[int, int, np.ndarray, np.ndarray]] | None:
    """Build gap-minimal overlap-safe strided candidate windows for one flight.

    Returns a list of `(start_idx, stride, mean_footprint_xy, mean_unit_heading)` tuples
    when uniform sampling across the entire flight would exceed `max_step_m` (or when
    `force_window=True`), or `None` when uniform sampling already maintains overlap-safe
    spacing.
    """
    n = len(ordered_names)
    if quota <= 1 or quota > n or not geo_coords:
        return None

    pts_xy: list[np.ndarray | None] = []
    valid_xy: list[np.ndarray] = []
    for name in ordered_names:
        c = geo_coords.get(name)
        if c is None:
            c = geo_coords.get(os.path.basename(name))
        if c is not None and len(c) >= 2:
            arr = np.asarray(c[:2], dtype=np.float64)
            if np.all(np.isfinite(arr)):
                pts_xy.append(arr)
                valid_xy.append(arr)
                continue
        pts_xy.append(None)

    if len(valid_xy) < max(2, n // 2):
        return None

    xy_arr = np.asarray(valid_xy, dtype=np.float64)
    step_dists = np.linalg.norm(np.diff(xy_arr, axis=0), axis=1)
    pos_steps = step_dists[step_dists > 1e-3]
    med_step = float(np.median(pos_steps)) if len(pos_steps) > 0 else 0.0
    uniform_step = med_step * float(n - 1) / float(quota - 1)
    if not force_window and (med_step <= 0.0 or uniform_step <= float(max_step_m)):
        return None

    max_allowed_stride = max(1, (n - 1) // max(1, quota - 1))
    safe_stride = (
        max(1, min(max_allowed_stride, int(math.floor(float(window_step_m) / med_step))))
        if med_step > 0.0
        else 1
    )
    span = (quota - 1) * safe_stride + 1
    if span > n:
        return None

    gap_thresh = max(35.0, 3.0 * float(max_step_m))
    all_candidates: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for start_idx in range(0, n - span + 1):
        idxs = range(start_idx, start_idx + span, safe_stride)
        n_gaps = 0
        prev_pt: np.ndarray | None = None
        fp_sum = np.zeros(2, dtype=np.float64)
        fp_cnt = 0
        dir_sum = np.zeros(2, dtype=np.float64)
        for idx in idxs:
            nm = ordered_names[idx]
            pt = pts_xy[idx]
            if pt is not None:
                if prev_pt is not None and float(np.linalg.norm(pt - prev_pt)) > gap_thresh:
                    n_gaps += 1
                prev_pt = pt
            fp_pt = footprint_xy[nm] if (footprint_xy and nm in footprint_xy) else pt
            if fp_pt is not None:
                fp_sum += fp_pt
                fp_cnt += 1
            if heading_xy and nm in heading_xy:
                dir_sum += heading_xy[nm]
        if fp_cnt == 0:
            continue
        mean_fp = fp_sum / float(fp_cnt)
        dir_norm = float(np.linalg.norm(dir_sum))
        mean_dir = (dir_sum / dir_norm) if dir_norm > 1e-6 else np.zeros(2, dtype=np.float64)
        all_candidates.append((n_gaps, start_idx, safe_stride, mean_fp, mean_dir))

    if not all_candidates:
        return None

    min_gaps = min(c[0] for c in all_candidates)
    return [(s, st, mfp, mdir) for g, s, st, mfp, mdir in all_candidates if g == min_gaps]


def _select_aligned_flight_windows(
    ordered_by_flight: Mapping[str, Sequence[str]],
    quotas: Mapping[str, int],
    geo_coords: Mapping[str, Sequence[float]] | None,
    footprint_xy: Mapping[str, np.ndarray] | None,
    heading_xy: Mapping[str, np.ndarray] | None,
    *,
    max_flights: int | None = None,
    max_step_m: float = 12.0,
    window_step_m: float = 12.0,
    heading_weight_m: float = 180.0,
) -> dict[str, list[str]]:
    """Jointly pick one gap-minimal strided window per flight maximizing shared overlap.

    For multi-flight oblique or nadir surveys where uniform flight-wide sampling would
    exceed `max_step_m`, jointly aligns gap-free strided windows around a common
    `(ground_footprint, viewing_heading)` anchor under a minimax + sum objective so
    selected flights bridge into one connected SfM component. When `max_flights` is
    smaller than the total number of flights (to prevent starving each flight below
    minimum SfM strip length), picks the `max_flights` most tightly overlapping flights.
    """
    cand_by_flight: dict[str, list[tuple[int, int, np.ndarray, np.ndarray]]] = {}
    for fl in sorted(ordered_by_flight.keys()):
        q = quotas.get(fl, 0)
        if q <= 0:
            continue
        cands = _build_flight_strided_windows(
            ordered_by_flight[fl],
            geo_coords,
            q,
            footprint_xy=footprint_xy,
            heading_xy=heading_xy,
            max_step_m=max_step_m,
            window_step_m=window_step_m,
            force_window=(max_flights is not None),
        )
        if cands:
            cand_by_flight[fl] = cands

    if len(cand_by_flight) < 2:
        return {}

    flights = sorted(cand_by_flight.keys())
    k_pick = len(flights) if max_flights is None else max(1, min(len(flights), int(max_flights)))
    centers_arr = {fl: np.asarray([c[2] for c in cand_by_flight[fl]], dtype=np.float64) for fl in flights}
    dirs_arr = {fl: np.asarray([c[3] for c in cand_by_flight[fl]], dtype=np.float64) for fl in flights}
    has_dir = {fl: np.linalg.norm(dirs_arr[fl], axis=1) > 1e-6 for fl in flights}

    best_obj: float | None = None
    best_indices: dict[str, int] = {}

    for afl in flights:
        a_cands = cand_by_flight[afl]
        # Deterministically cap anchor evaluations per flight for fast O(F^2 * W) runtime
        n_a = len(a_cands)
        if n_a <= 80:
            anchor_idxs = range(n_a)
        else:
            anchor_idxs = sorted({int(round(i)) for i in np.linspace(0, n_a - 1, 80)})

        a_centers = centers_arr[afl]
        a_dirs = dirs_arr[afl]
        a_has = has_dir[afl]

        for a_idx in anchor_idxs:
            ac = a_centers[a_idx]
            ad = a_dirs[a_idx]
            use_h = bool(a_has[a_idx])
            scored_flights: list[tuple[float, str, int]] = [(0.0, afl, a_idx)]

            for fl in flights:
                if fl == afl:
                    continue
                dists = np.linalg.norm(centers_arr[fl] - ac[None, :], axis=1)
                if use_h:
                    dots = dirs_arr[fl] @ ad
                    h_pen = np.where(has_dir[fl], float(heading_weight_m) * np.maximum(0.0, 1.0 - dots), 0.0)
                    total_c = dists + h_pen
                else:
                    total_c = dists
                j = int(np.argmin(total_c))
                scored_flights.append((float(total_c[j]), fl, j))

            scored_flights.sort(key=lambda x: (x[0], x[1]))
            top_k = scored_flights[:k_pick]
            cost_vals = [x[0] for x in top_k]
            obj = 0.5 * sum(cost_vals) + 0.5 * float(k_pick) * max(cost_vals)
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_indices = {fl: idx for _c, fl, idx in top_k}

    selected_by_flight: dict[str, list[str]] = {}
    for fl in sorted(best_indices.keys()):
        start_idx, stride, _mfp, _mdir = cand_by_flight[fl][best_indices[fl]]
        q = quotas[fl]
        nms = ordered_by_flight[fl]
        selected_by_flight[fl] = [nms[start_idx + j * stride] for j in range(q)]
    return selected_by_flight


def _sample_flight_evenly(
    ordered_names: Sequence[str],
    geo_coords: Mapping[str, Sequence[float]] | None,
    quota: int,
    *,
    footprint_xy: Mapping[str, np.ndarray] | None = None,
    heading_xy: Mapping[str, np.ndarray] | None = None,
    global_center_xy: np.ndarray | None = None,
    global_heading_dir: np.ndarray | None = None,
    max_step_m: float = 12.0,
    window_step_m: float = 12.0,
) -> list[str]:
    """Deterministically sample `quota` images from one flight with overlap-safe SfM spacing.

    When GPS coordinates are present and uniform sampling across the entire flight would
    space consecutive frames farther than `max_step_m` (which breaks incremental aerial SfM
    into disconnected fragments), selects the largest overlap-safe strided window
    (`step <= max_step_m`) whose ground footprints and viewing direction align closest to
    `(global_center_xy, global_heading_dir)` so every flight overlaps tightly inside a
    single connected SfM component. Otherwise samples evenly across the entire flight by
    frame rank + GPS arc length.
    """
    n = len(ordered_names)
    if quota <= 0 or n == 0:
        return []
    if quota >= n:
        return list(ordered_names)
    if quota == 1:
        return [ordered_names[n // 2]]

    # Parse available GPS XY coordinates along the flight
    pts_xy: list[np.ndarray | None] = []
    valid_xy: list[np.ndarray] = []
    if geo_coords:
        for name in ordered_names:
            c = geo_coords.get(name)
            if c is None:
                c = geo_coords.get(os.path.basename(name))
            if c is not None and len(c) >= 2:
                arr = np.asarray(c[:2], dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    pts_xy.append(arr)
                    valid_xy.append(arr)
                    continue
            pts_xy.append(None)

    # Check if uniform sampling across the whole flight would exceed overlap-safe spacing
    if len(valid_xy) >= max(2, n // 2):
        xy_arr = np.asarray(valid_xy, dtype=np.float64)
        step_dists = np.linalg.norm(np.diff(xy_arr, axis=0), axis=1)
        pos_steps = step_dists[step_dists > 1e-3]
        med_step = float(np.median(pos_steps)) if len(pos_steps) > 0 else 0.0
        uniform_step = med_step * float(n - 1) / float(quota - 1)
        if med_step > 0.0 and uniform_step > float(max_step_m):
            max_allowed_stride = max(1, (n - 1) // max(1, quota - 1))
            safe_stride = max(1, min(max_allowed_stride, int(math.floor(float(window_step_m) / med_step))))
            span = (quota - 1) * safe_stride + 1
            if span <= n:
                fp_pts = [
                    (footprint_xy[nm] if (footprint_xy and nm in footprint_xy) else pt)
                    for nm, pt in zip(ordered_names, pts_xy)
                ]
                valid_fp = np.asarray([p for p in fp_pts if p is not None], dtype=np.float64)
                ctr = global_center_xy if global_center_xy is not None else np.median(valid_fp, axis=0)
                costs = np.empty(n, dtype=np.float64)
                fallback_d = float(np.median(np.linalg.norm(valid_fp - ctr, axis=1)))
                for i, (nm, pt) in enumerate(zip(ordered_names, fp_pts)):
                    d = float(np.linalg.norm(pt - ctr)) if pt is not None else fallback_d
                    if global_heading_dir is not None and heading_xy and nm in heading_xy:
                        cos_sim = float(np.dot(heading_xy[nm], global_heading_dir))
                        d += 180.0 * max(0.0, 1.0 - cos_sim)
                    costs[i] = d
                gap_thresh = max(35.0, 3.0 * float(max_step_m))

                def _window_key(start_idx: int) -> tuple[int, float]:
                    idxs = range(start_idx, start_idx + span, safe_stride)
                    n_gaps = 0
                    prev_pt: np.ndarray | None = None
                    cost_sum = 0.0
                    cnt = 0
                    for idx in idxs:
                        pt = pts_xy[idx]
                        if pt is not None:
                            if prev_pt is not None and float(np.linalg.norm(pt - prev_pt)) > gap_thresh:
                                n_gaps += 1
                            prev_pt = pt
                        cost_sum += float(costs[idx])
                        cnt += 1
                    return (n_gaps, cost_sum / max(1, cnt))

                best_start = min(range(n - span + 1), key=_window_key)
                return [ordered_names[best_start + j * safe_stride] for j in range(quota)]

    rank_frac = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Combine normalized frame rank with normalized cumulative GPS arc length when available
    arc_frac: np.ndarray | None = None
    if len(valid_xy) >= 2:
        cum = np.zeros(n, dtype=np.float64)
        last_pt: np.ndarray | None = None
        for i, pt in enumerate(pts_xy):
            if i > 0:
                cum[i] = cum[i - 1]
            if pt is not None:
                if last_pt is not None:
                    cum[i] += float(np.linalg.norm(pt - last_pt))
                last_pt = pt
        if cum[-1] > 1e-3:
            arc_frac = cum / cum[-1]

    progress = 0.5 * (rank_frac + arc_frac) if arc_frac is not None else rank_frac
    targets = np.linspace(0.0, 1.0, quota, dtype=np.float64)

    chosen: list[int] = []
    used = np.zeros(n, dtype=bool)
    for t in targets:
        dists = np.abs(progress - t)
        dists[used] = np.inf
        idx = int(np.argmin(dists))
        used[idx] = True
        chosen.append(idx)

    chosen.sort()
    return [ordered_names[i] for i in chosen]


def summarize_precal_subset(
    image_names: Sequence[str],
    subset_images: Sequence[str],
) -> dict[str, Any]:
    """Compute flight stratification diagnostics for a selected pre-cal subset."""
    avail_counts: dict[str, int] = {}
    for nm in image_names:
        fl, _ = _flight_key_and_frame(nm)
        avail_counts[fl] = avail_counts.get(fl, 0) + 1

    sel_counts: dict[str, int] = {}
    for nm in subset_images:
        fl, _ = _flight_key_and_frame(nm)
        sel_counts[fl] = sel_counts.get(fl, 0) + 1

    return {
        "total_available": int(len(image_names)),
        "total_selected": int(len(subset_images)),
        "num_flights": int(len(sel_counts)),
        "per_flight_available": dict(sorted(avail_counts.items())),
        "per_flight_counts": dict(sorted(sel_counts.items())),
    }


def select_precal_subset(
    image_names: Sequence[str],
    geo_coords: Mapping[str, Sequence[float]] | None = None,
    max_images: int = 180,
    *,
    return_diagnostics: bool = False,
) -> list[str] | tuple[list[str], dict[str, Any]]:
    """Deterministically select up to `max_images` evenly stratified across flights.

    Parses `<flight_slug>__<stream>__<frame>.<ext>` (falling back to a single `"default"`
    flight if filenames do not match) and samples evenly along each flight by frame rank
    and cumulative GPS arc length so every flight contributes balanced overlap and yaw
    diversity.

    Returns the sorted `list[str]` of selected image basenames (or `(subset, diagnostics)`
    when `return_diagnostics=True`).
    """
    unique_names = sorted({os.path.basename(nm) for nm in image_names})
    if max_images <= 0:
        subset: list[str] = []
        diag = summarize_precal_subset(unique_names, subset)
        return (subset, diag) if return_diagnostics else subset

    by_flight: dict[str, list[tuple[int, str]]] = {}
    for nm in unique_names:
        fl, frame_num = _flight_key_and_frame(nm)
        sort_frame = frame_num if frame_num >= 0 else 10**12
        by_flight.setdefault(fl, []).append((sort_frame, nm))

    ordered_by_flight: dict[str, list[str]] = {}
    for fl, items in by_flight.items():
        items.sort(key=lambda x: (x[0], x[1]))
        ordered_by_flight[fl] = [nm for _, nm in items]

    if len(unique_names) <= max_images:
        subset = list(unique_names)
    else:
        n_flights = len(ordered_by_flight)
        min_images_per_flight = 20
        footprint_xy, heading_xy, _ = _compute_forward_footprints(ordered_by_flight, geo_coords)

        # When dividing `max_images` across all flights would starve every flight below
        # `min_images_per_flight` (e.g. 90 images / 5 flights = 18, or 180 / 12 flights = 15),
        # select the tightest overlapping K flights with ~30 contiguous frames each so the
        # pre-cal sub-graph forms one well-conditioned multi-flight SfM component.
        if (
            n_flights >= 2
            and geo_coords
            and (max_images // n_flights) < min_images_per_flight
            and max(len(v) for v in ordered_by_flight.values()) >= 25
        ):
            target_k = max(1, min(n_flights, max_images // 30))
            per_flight_q = max(1, max_images // target_k)
            cand_quotas = {
                fl: min(len(nms), per_flight_q) for fl, nms in ordered_by_flight.items()
            }
            aligned_by_flight = _select_aligned_flight_windows(
                ordered_by_flight,
                cand_quotas,
                geo_coords,
                footprint_xy,
                heading_xy,
                max_flights=target_k,
            )
            if aligned_by_flight and sum(len(v) for v in aligned_by_flight.values()) <= max_images:
                selected = [nm for fl in sorted(aligned_by_flight) for nm in aligned_by_flight[fl]]
                # Top up any remainder slots deterministically from selected flights if needed
                subset = sorted(selected)
            else:
                aligned_by_flight = {}
        else:
            aligned_by_flight = {}

        if not aligned_by_flight:
            quotas = _allocate_flight_quotas(
                {fl: len(nms) for fl, nms in ordered_by_flight.items()},
                max_images=max_images,
            )
            aligned_all = _select_aligned_flight_windows(
                ordered_by_flight, quotas, geo_coords, footprint_xy, heading_xy
            )
            global_center_xy, global_heading_dir = (
                (None, None)
                if len(aligned_all) == len(ordered_by_flight)
                else _find_multiflight_overlap_center(ordered_by_flight, footprint_xy, heading_xy)
            )
            selected = []
            for fl in sorted(ordered_by_flight.keys()):
                if fl in aligned_all:
                    selected.extend(aligned_all[fl])
                else:
                    selected.extend(
                        _sample_flight_evenly(
                            ordered_by_flight[fl],
                            geo_coords,
                            quotas[fl],
                            footprint_xy=footprint_xy,
                            heading_xy=heading_xy,
                            global_center_xy=global_center_xy,
                            global_heading_dir=global_heading_dir,
                        )
                    )
            subset = sorted(selected)

    diag = summarize_precal_subset(unique_names, subset)
    return (subset, diag) if return_diagnostics else subset


def prepare_precal_workspace(
    src_odm_input: str | Path,
    precal_workspace: str | Path,
    subset_images: Sequence[str],
) -> dict[str, Any]:
    """Build an isolated zero-re-extraction pre-cal workspace via hardlinks.

    Hardlinks ONLY `subset_images` raw images, their pre-extracted OpenSfM SIFT features
    (`<im>.features.npz`), EXIF metadata (`<im>.exif`), `sift_vlad_64.npz`, and prebuilt
    C++ `.so` kernels from `<src_workspace>/.tmp`, while writing filtered `image_list.txt`,
    `geo.txt`, and `images.json`.
    """
    src_odm = os.path.abspath(str(src_odm_input))
    src_ws = os.path.dirname(src_odm)
    src_osfm = os.path.join(src_odm, "opensfm")

    dst_ws = os.path.abspath(str(precal_workspace))
    dst_odm = os.path.join(dst_ws, "odm_input")
    dst_osfm = os.path.join(dst_odm, "opensfm")
    dst_imgs = os.path.join(dst_odm, "images")
    dst_feats = os.path.join(dst_osfm, "features")
    dst_exif = os.path.join(dst_osfm, "exif")
    dst_tmp = os.path.join(dst_ws, ".tmp")

    # Clean stale precal odm_input if reusing a directory
    if os.path.exists(dst_odm):
        shutil.rmtree(dst_odm)
    for d in (dst_imgs, dst_feats, dst_exif, dst_tmp):
        os.makedirs(d, exist_ok=True)

    subset_sorted = sorted({os.path.basename(nm) for nm in subset_images})
    subset_set = set(subset_sorted)

    stats: dict[str, int] = {
        "images_linked": 0,
        "images_copied": 0,
        "features_linked": 0,
        "features_copied": 0,
        "exif_linked": 0,
        "exif_copied": 0,
        "kernels_linked": 0,
        "kernels_copied": 0,
    }

    # 1. Hardlink subset images, features, and exif
    src_imgs_dir = os.path.join(src_odm, "images")
    src_feats_dir = os.path.join(src_osfm, "features")
    src_exif_dir = os.path.join(src_osfm, "exif")

    for im in subset_sorted:
        img_src = os.path.join(src_imgs_dir, im)
        if not os.path.isfile(img_src):
            raise FileNotFoundError(f"Missing subset image: {img_src}")
        mode = _link_or_copy(img_src, os.path.join(dst_imgs, im))
        stats[f"images_{mode}"] += 1

        feat_name = f"{im}.features.npz"
        feat_src = os.path.join(src_feats_dir, feat_name)
        if not os.path.isfile(feat_src):
            raise FileNotFoundError(f"Missing pre-extracted feature file: {feat_src}")
        mode = _link_or_copy(feat_src, os.path.join(dst_feats, feat_name))
        stats[f"features_{mode}"] += 1

        exif_name = f"{im}.exif"
        exif_src = os.path.join(src_exif_dir, exif_name)
        if not os.path.isfile(exif_src):
            raise FileNotFoundError(f"Missing EXIF file: {exif_src}")
        mode = _link_or_copy(exif_src, os.path.join(dst_exif, exif_name))
        stats[f"exif_{mode}"] += 1

    # 2. Filtered opensfm/image_list.txt (preserving container path prefix when available)
    src_img_list = os.path.join(src_osfm, "image_list.txt")
    dst_img_list = os.path.join(dst_osfm, "image_list.txt")
    kept_list_lines: list[str] = []
    if os.path.isfile(src_img_list):
        with open(src_img_list, "r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if s and os.path.basename(s) in subset_set:
                    kept_list_lines.append(s)
    if len(kept_list_lines) != len(subset_sorted):
        kept_list_lines = [f"/datasets/odm_input/images/{im}" for im in subset_sorted]
    with open(dst_img_list, "w", encoding="utf-8") as fh:
        fh.write("\n".join(kept_list_lines) + "\n")

    # 3. Filtered geo.txt
    src_geo = os.path.join(src_odm, "geo.txt")
    dst_geo = os.path.join(dst_odm, "geo.txt")
    geo_rows_kept = 0
    if os.path.isfile(src_geo):
        with open(src_geo, "r", encoding="utf-8") as fh:
            raw_lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
        out_geo_lines: list[str] = []
        if raw_lines:
            out_geo_lines.append(raw_lines[0])
            for ln in raw_lines[1:]:
                parts = ln.split()
                if parts and os.path.basename(parts[0]) in subset_set:
                    out_geo_lines.append(ln)
                    geo_rows_kept += 1
        with open(dst_geo, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out_geo_lines) + "\n")

    # 4. Filtered images.json (for check_sparse_gate.py total_images accuracy)
    src_images_json = os.path.join(src_odm, "images.json")
    dst_images_json = os.path.join(dst_odm, "images.json")
    if os.path.isfile(src_images_json):
        with open(src_images_json, "r", encoding="utf-8") as fh:
            photos = json.load(fh)
        filtered_photos = [
            p for p in photos if os.path.basename(str(p.get("filename", ""))) in subset_set
        ]
        with open(dst_images_json, "w", encoding="utf-8") as fh:
            json.dump(filtered_photos, fh, indent=2)
    else:
        with open(dst_images_json, "w", encoding="utf-8") as fh:
            json.dump([{"filename": im} for im in subset_sorted], fh, indent=2)

    # 5. Copy OpenSfM config, camera models, reference_lla, and ODM georef metadata
    for fname in (
        "config.yaml",
        "camera_models.json",
        "camera_models_overrides.json",
        "reference_lla.json",
    ):
        s_path = os.path.join(src_osfm, fname)
        if os.path.isfile(s_path):
            shutil.copy2(s_path, os.path.join(dst_osfm, fname))

    for rel_src, rel_dst in (
        (os.path.join(src_odm, "cameras.json"), os.path.join(dst_odm, "cameras.json")),
        (os.path.join(src_ws, "cameras.lab_seed.json"), os.path.join(dst_ws, "cameras.lab_seed.json")),
    ):
        if os.path.isfile(rel_src):
            shutil.copy2(rel_src, rel_dst)

    src_georef = os.path.join(src_odm, "odm_georeferencing")
    dst_georef = os.path.join(dst_odm, "odm_georeferencing")
    if os.path.isdir(src_georef):
        os.makedirs(dst_georef, exist_ok=True)
        for fname in ("coords.txt", "proj.txt"):
            s_path = os.path.join(src_georef, fname)
            if os.path.isfile(s_path):
                shutil.copy2(s_path, os.path.join(dst_georef, fname))

    # 6. Hardlink sift_vlad_64.npz (reuses 2b_build_vlad_codebook!)
    vlad_linked = False
    src_vlad = os.path.join(src_ws, "sift_vlad_64.npz")
    if os.path.isfile(src_vlad):
        _link_or_copy(src_vlad, os.path.join(dst_ws, "sift_vlad_64.npz"))
        vlad_linked = True

    # 7. Hardlink prebuilt C++ .so accelerator kernels from <src_workspace>/.tmp
    src_tmp = os.path.join(src_ws, ".tmp")
    if os.path.isdir(src_tmp):
        for fname in sorted(os.listdir(src_tmp)):
            if fname.endswith(".so"):
                s_so = os.path.join(src_tmp, fname)
                if os.path.isfile(s_so):
                    mode = _link_or_copy(s_so, os.path.join(dst_tmp, fname))
                    stats[f"kernels_{mode}"] += 1

    # Compute flight stratification diagnostics
    all_src_images = (
        sorted(f for f in os.listdir(src_imgs_dir) if os.path.isfile(os.path.join(src_imgs_dir, f)))
        if os.path.isdir(src_imgs_dir)
        else subset_sorted
    )
    subset_diag = summarize_precal_subset(all_src_images, subset_sorted)

    return {
        "precal_workspace": dst_ws,
        "precal_odm_input": dst_odm,
        "subset_size": len(subset_sorted),
        "geo_rows_kept": geo_rows_kept,
        "vlad_linked": vlad_linked,
        "subset_diagnostics": subset_diag,
        **stats,
    }


def _unwrap_camera_entry(cam_dict: Mapping[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Accept either `{cam_id: {...}}` or a single camera dict `{width, height, focal_x, ...}`."""
    if "width" in cam_dict and ("focal_x" in cam_dict or "focal" in cam_dict):
        return None, clean_brown_camera_entry(cam_dict)
    cid = next(iter(cam_dict.keys()))
    return str(cid), clean_brown_camera_entry(cam_dict[cid])


def evaluate_precal_promotion(
    seed_cam_dict: Mapping[str, Any],
    precal_cam_dict: Mapping[str, Any],
    gate_json: Mapping[str, Any],
    total_subset_images: int,
    min_reg_frac: float = 0.80,
    max_reproj_med_px: float = 1.0,
    max_dfx_pct: float = 12.0,
    max_dc_px: float = 120.0,
    promote_min_dfx_pct: float = 1.0,
    promote_min_dc_px: float = 5.0,
) -> dict[str, Any]:
    """Evaluate strict safety gates and decide whether `K_precal` replaces lab seed `K`."""
    _seed_cid, seed_clean = _unwrap_camera_entry(seed_cam_dict)
    _pre_cid, pre_clean = _unwrap_camera_entry(precal_cam_dict)

    seed_px = brown_dict_to_pixel_params(seed_clean)
    pre_px = brown_dict_to_pixel_params(pre_clean)

    dfx_px = pre_px["fx"] - seed_px["fx"]
    dfy_px = pre_px["fy"] - seed_px["fy"]
    dfx_pct = 100.0 * dfx_px / max(1e-9, seed_px["fx"])
    dfy_pct = 100.0 * dfy_px / max(1e-9, seed_px["fy"])
    dcx_px = pre_px["cx"] - seed_px["cx"]
    dcy_px = pre_px["cy"] - seed_px["cy"]

    deltas = {
        "dfx_px": round(float(dfx_px), 4),
        "dfx_pct": round(float(dfx_pct), 4),
        "dfy_px": round(float(dfy_px), 4),
        "dfy_pct": round(float(dfy_pct), 4),
        "dcx_px": round(float(dcx_px), 4),
        "dcy_px": round(float(dcy_px), 4),
        "dk1": round(float(pre_px["k1"] - seed_px["k1"]), 6),
        "dk2": round(float(pre_px["k2"] - seed_px["k2"]), 6),
        "dk3": round(float(pre_px["k3"] - seed_px["k3"]), 6),
        "dp1": round(float(pre_px["p1"] - seed_px["p1"]), 6),
        "dp2": round(float(pre_px["p2"] - seed_px["p2"]), 6),
    }

    registered_shots = int(gate_json.get("registered_shots", 0))
    denom = max(1, int(total_subset_images))
    reg_frac = float(registered_shots) / float(denom)

    reproj = gate_json.get("reprojection_px", {}) or {}
    neg_depth = int(reproj.get("neg_depth", -1))
    reproj_med_raw = reproj.get("median", float("nan"))
    reproj_med_px = float(reproj_med_raw) if reproj_med_raw is not None else float("nan")

    finite_cam = all(
        math.isfinite(float(pre_px[k]))
        for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2")
    ) and pre_px["fx"] > 0.0 and pre_px["fy"] > 0.0

    checks = {
        "registration_fraction": {
            "passed": reg_frac >= float(min_reg_frac),
            "value": round(reg_frac, 4),
            "registered_shots": registered_shots,
            "total_subset_images": int(total_subset_images),
            "threshold": f">= {min_reg_frac:.2f}",
        },
        "neg_depth": {
            "passed": neg_depth == 0,
            "value": neg_depth,
            "threshold": "== 0",
        },
        "reproj_med_px": {
            "passed": math.isfinite(reproj_med_px) and reproj_med_px <= float(max_reproj_med_px),
            "value": round(reproj_med_px, 4) if math.isfinite(reproj_med_px) else None,
            "threshold": f"<= {max_reproj_med_px:.2f} px",
        },
        "focal_delta_pct": {
            "passed": finite_cam and abs(dfx_pct) <= float(max_dfx_pct) and abs(dfy_pct) <= float(max_dfx_pct),
            "value_dfx_pct": round(abs(dfx_pct), 4),
            "value_dfy_pct": round(abs(dfy_pct), 4),
            "threshold": f"<= {max_dfx_pct:.1f}%",
        },
        "principal_point_delta_px": {
            "passed": finite_cam and abs(dcx_px) <= float(max_dc_px) and abs(dcy_px) <= float(max_dc_px),
            "value_dcx_px": round(abs(dcx_px), 4),
            "value_dcy_px": round(abs(dcy_px), 4),
            "threshold": f"<= {max_dc_px:.1f} px",
        },
    }

    failed_gates = [k for k, v in checks.items() if not v["passed"]]
    all_passed = len(failed_gates) == 0

    exceeds_promote_thresh = (
        abs(dfx_pct) >= float(promote_min_dfx_pct)
        or abs(dfy_pct) >= float(promote_min_dfx_pct)
        or max(abs(dcx_px), abs(dcy_px)) >= float(promote_min_dc_px)
    )

    if not all_passed:
        status = "rejected_gates"
        promoted = False
        reason = f"Safety gate(s) failed: {', '.join(failed_gates)}; keeping lab seed K."
    elif exceeds_promote_thresh:
        status = "promoted"
        promoted = True
        reason = (
            f"All safety gates passed and intrinsics shift exceeds promotion threshold "
            f"(dfx={dfx_pct:+.2f}%, dfy={dfy_pct:+.2f}%, dcx={dcx_px:+.2f}px, dcy={dcy_px:+.2f}px)."
        )
    else:
        status = "kept_seed_small_delta"
        promoted = False
        reason = (
            f"All safety gates passed but intrinsics delta below promotion threshold "
            f"(dfx={dfx_pct:+.2f}%, dfy={dfy_pct:+.2f}%, dcx={dcx_px:+.2f}px, dcy={dcy_px:+.2f}px); "
            f"keeping lab seed K."
        )

    return {
        "status": status,
        "promoted": promoted,
        "reason": reason,
        "gates": {
            "passed": all_passed,
            "failed_gates": failed_gates,
            "checks": checks,
        },
        "deltas": deltas,
        "seed_camera": {
            "brown": seed_clean,
            "px": seed_px,
        },
        "precal_camera": {
            "brown": pre_clean,
            "px": pre_px,
        },
    }


def _with_opensfm_priors(cameras_clean: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Augment clean Brown camera entries with OpenSfM `*_prior` fields."""
    out: dict[str, dict[str, Any]] = {}
    for cid, c in cameras_clean.items():
        d = clean_brown_camera_entry(c)
        for k in ("focal_x", "focal_y", "c_x", "c_y", "k1", "k2", "k3", "p1", "p2"):
            d[f"{k}_prior"] = d[k]
        out[cid] = d
    return out


def promote_precal_camera(
    odm_input: str | Path,
    precal_cam_dict: Mapping[str, Any],
) -> dict[str, str]:
    """Promote accepted `K_precal` into OpenSfM camera models before full Stage-2 matching.

    Writes:
      - `<odm_input>/opensfm/camera_models.json` (with `*_prior` fields)
      - `<odm_input>/opensfm/camera_models_overrides.json` (with `*_prior` fields)
      - `<workspace>/cameras.precal.json` (clean Brown dict)

    Preserves `<workspace>/cameras.lab_seed.json` and `<workspace>/cameras.seed_raw.json`
    completely untouched.
    """
    odm_dir = os.path.abspath(str(odm_input))
    workspace = os.path.dirname(odm_dir)
    osfm_dir = os.path.join(odm_dir, "opensfm")
    os.makedirs(osfm_dir, exist_ok=True)

    cid, clean_entry = _unwrap_camera_entry(precal_cam_dict)
    if cid is None:
        # Resolve canonical camera ID from existing OpenSfM metadata
        for cand in (
            os.path.join(osfm_dir, "camera_models.json"),
            os.path.join(odm_dir, "cameras.json"),
        ):
            if os.path.isfile(cand):
                with open(cand, "r", encoding="utf-8") as fh:
                    existing = json.load(fh)
                if existing:
                    cid = str(next(iter(existing.keys())))
                    break
        if cid is None:
            w, h = clean_entry["width"], clean_entry["height"]
            cid = f"v2   {w} {h} brown 0.85"

    cameras_clean = {cid: clean_entry}
    cameras_with_priors = _with_opensfm_priors(cameras_clean)

    cm_path = os.path.join(osfm_dir, "camera_models.json")
    cmo_path = os.path.join(osfm_dir, "camera_models_overrides.json")
    precal_root_path = os.path.join(workspace, "cameras.precal.json")

    for path, payload in (
        (cm_path, cameras_with_priors),
        (cmo_path, cameras_with_priors),
        (precal_root_path, cameras_clean),
    ):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return {
        "camera_models_json": cm_path,
        "camera_models_overrides_json": cmo_path,
        "cameras_precal_json": precal_root_path,
    }


__all__ = [
    "select_precal_subset",
    "summarize_precal_subset",
    "prepare_precal_workspace",
    "evaluate_precal_promotion",
    "promote_precal_camera",
    "load_geo_txt",
]
