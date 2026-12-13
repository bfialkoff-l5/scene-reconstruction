#!/usr/bin/env python3
"""
Strictly lossless accelerated wrapper for `opensfm reconstruct`.

Executes OpenSfM's exact `incremental_reconstruction` algorithm (zero changes to
bundle adjustment schedules, Ceres solvers, RANSAC thresholds, or triangulation math)
while eliminating five pure-implementation Python bottlenecks via surgically installed,
mathematically equivalent accelerators:

  1. `IncrementalErrorTable` for `remove_outliers` (`bundle_outlier_filtering_type: AUTO`):
     Replaces OpenSfM's O(N_shots * N_points) full-reconstruction Python scan on every
     single `local_bundle` with an incrementally maintained flat float64 `(N, 2)` buffer
     updated only for `bundled_points`, producing bit-for-bit identical median/MAD thresholds.
  2. Parallel C++17 + OpenMP `retriangulate` & `triangulate_shot_features` (`fast_triangulate`):
     Precomputes camera bearings via vectorized `camera.pixel_bearing_many` (auto-invalidated
     if camera parameters ever change), transforms bearings to world frame via BLAS matmul,
     and runs exact `TriangulateBearingsMidpoint` + LM `PointRefinement` + 11-try RANSAC
     across all CPU cores.
  3. Cached EXIF / rig assignments + cached camera bearings in `resect()`.
  4. Cached EXIF camera lookup in `_pair_reconstructability_arguments()` (eliminating
     2 * N_pairs redundant disk JSON reads).
  5. Vectorized uint8-mask `reconstructed_points_for_images()` (eliminating building a
     million-element Python string list on every shot).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

try:
    from .fast_triangulate import (
        exact_error_distribution,
        is_cpp_available,
        triangulate_tracks_batch,
        update_reproj_errors_brown,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from fast_triangulate import (
        exact_error_distribution,
        is_cpp_available,
        triangulate_tracks_batch,
        update_reproj_errors_brown,
    )

logger = logging.getLogger(__name__)


class IncrementalErrorTable:
    """Flat float64 `(N, 2)` reprojection-error table with O(1) swap-pop per-track updates.

    Computes the exact same `(robust_mean, robust_std)` and `AUTO` outlier threshold as
    OpenSfM's `reconstruction.get_error_distribution` and `get_actual_threshold`.
    """

    def __init__(self, initial_cap: int = 65536) -> None:
        self._cap = max(1024, int(initial_cap))
        self._errs = np.empty((self._cap, 2), dtype=np.float64)
        self._n = 0
        # track_id -> list of active row indices in self._errs
        self._track_slots: Dict[str, List[int]] = {}
        # slot index -> (track_id, position inside self._track_slots[track_id])
        self._slot_owner: List[Tuple[str, int]] = []
        self._recon_id: Optional[int] = None
        self.needs_full_rebuild: bool = True

    def _grow(self, needed: int) -> None:
        if needed <= self._cap:
            return
        new_cap = max(needed, self._cap * 2)
        new_arr = np.empty((new_cap, 2), dtype=np.float64)
        if self._n > 0:
            new_arr[: self._n] = self._errs[: self._n]
        self._errs = new_arr
        self._cap = new_cap

    def clear(self) -> None:
        self._n = 0
        self._track_slots.clear()
        self._slot_owner.clear()

    def rebuild_from_points(self, points: Dict[str, Any], recon_id: Optional[int] = None) -> None:
        """Full rebuild from `reconstruction.points` (called after global BA)."""
        self.clear()
        self._recon_id = recon_id
        # First pass: collect values into flat buffer
        for tid, lm in points.items():
            re = lm.reprojection_errors
            if not re:
                continue
            vals = list(re.values())
            k = len(vals)
            self._grow(self._n + k)
            slots = []
            base = self._n
            for j, e in enumerate(vals):
                idx = base + j
                self._errs[idx, 0] = e[0]
                self._errs[idx, 1] = e[1]
                self._slot_owner.append((tid, j))
                slots.append(idx)
            self._n += k
            self._track_slots[tid] = slots
        self.needs_full_rebuild = False

    def remove_track(self, tid: str) -> None:
        slots = self._track_slots.pop(tid, None)
        if not slots:
            return
        # Remove in descending index order so `last` can never belong to `tid` itself
        for s in sorted(slots, reverse=True):
            last = self._n - 1
            if s != last:
                self._errs[s, 0] = self._errs[last, 0]
                self._errs[s, 1] = self._errs[last, 1]
                last_tid, last_pos = self._slot_owner[last]
                self._slot_owner[s] = (last_tid, last_pos)
                self._track_slots[last_tid][last_pos] = s
            self._slot_owner.pop()
            self._n -= 1

    def update_track(self, tid: str, err_values: Iterable[Any]) -> None:
        """Replace stored errors for `tid` with `err_values` (in-place when length unchanged)."""
        vals = list(err_values)
        old_slots = self._track_slots.get(tid)
        if old_slots is not None and len(old_slots) == len(vals):
            for s, e in zip(old_slots, vals):
                self._errs[s, 0] = e[0]
                self._errs[s, 1] = e[1]
            return
        if old_slots is not None:
            self.remove_track(tid)
        if not vals:
            return
        k = len(vals)
        self._grow(self._n + k)
        slots = []
        base = self._n
        for j, e in enumerate(vals):
            idx = base + j
            self._errs[idx, 0] = e[0]
            self._errs[idx, 1] = e[1]
            self._slot_owner.append((tid, j))
            slots.append(idx)
        self._n += k
        self._track_slots[tid] = slots

    @property
    def num_errors(self) -> int:
        return self._n

    def get_error_distribution(self) -> Tuple[np.ndarray, float]:
        if self._n == 0:
            return np.array([0.0, 0.0], dtype=np.float64), 0.0
        return exact_error_distribution(self._errs, self._n)

    def get_actual_threshold(self, config: Dict[str, Any]) -> float:
        filter_type = config["bundle_outlier_filtering_type"]
        if filter_type == "FIXED":
            return float(config["bundle_outlier_fixed_threshold"])
        elif filter_type == "AUTO":
            mean, std = self.get_error_distribution()
            return float(config["bundle_outlier_auto_ratio"]) * math.hypot(
                float(mean[0]) + std, float(mean[1]) + std
            )
        else:
            return 1.0


class ShotCache:
    """Lazy per-shot cache of tracks, observations, integer track IDs, and camera bearings."""

    def __init__(self, tracks_manager: Any, data: Any) -> None:
        self.tracks_manager = tracks_manager
        self.data = data
        self.all_shot_ids: Set[str] = set(tracks_manager.get_shot_ids())

        # Assign compact integer IDs to every track in tracks_manager
        all_tracks = list(tracks_manager.get_track_ids())
        self.int_to_track: List[str] = all_tracks
        self.track_to_int: Dict[str, int] = {t: i for i, t in enumerate(all_tracks)}
        self.num_tracks: int = len(all_tracks)

        # Cached EXIF camera ids and rig assignments (eliminates repeated JSON disk loads)
        self._exif_cam_id: Dict[str, str] = {}
        self._rig_assignments_per_image: Optional[Dict[str, Any]] = None

        # Per-shot static track cache:
        #   shot_id -> (tids_str, tids_int_arr, pts_2d_arr, obs_objs, tid_to_local_idx)
        self._shot_obs: Dict[str, Tuple[List[str], np.ndarray, np.ndarray, List[Any], Dict[str, int]]] = {}

        # Per-shot camera-bearing cache keyed by (shot_id, cam_param_key):
        #   shot_id -> (cam_param_key, bearings_cam (K, 3) float64)
        self._shot_bearings: Dict[str, Tuple[Tuple[Any, ...], np.ndarray]] = {}

        # Reconstructed point mask for O(1) reconstructed_points_for_images
        self._mask_recon_id: Optional[int] = None
        self._recon_mask: np.ndarray = np.zeros(self.num_tracks, dtype=np.uint8)
        self._recon_mask_count: int = 0

    def get_exif_camera_id(self, shot_id: str) -> str:
        cid = self._exif_cam_id.get(shot_id)
        if cid is None:
            cid = self.data.load_exif(shot_id)["camera"]
            self._exif_cam_id[shot_id] = cid
        return cid

    def get_rig_assignments(self) -> Dict[str, Any]:
        if self._rig_assignments_per_image is None:
            from opensfm import rig

            self._rig_assignments_per_image = rig.rig_assignments_per_image(
                self.data.load_rig_assignments()
            )
        return self._rig_assignments_per_image

    def get_shot_obs(
        self, shot_id: str
    ) -> Tuple[List[str], np.ndarray, np.ndarray, List[Any], Dict[str, int]]:
        cached = self._shot_obs.get(shot_id)
        if cached is not None:
            return cached
        obs_dict = self.tracks_manager.get_shot_observations(shot_id)
        tids = list(obs_dict.keys())
        obs_objs = list(obs_dict.values())
        tids_int = np.fromiter((self.track_to_int[t] for t in tids), dtype=np.int32, count=len(tids))
        pts = np.empty((len(obs_objs), 2), dtype=np.float64)
        for i, o in enumerate(obs_objs):
            p = o.point
            pts[i, 0] = p[0]
            pts[i, 1] = p[1]
        tid_to_local = {t: i for i, t in enumerate(tids)}
        entry = (tids, tids_int, pts, obs_objs, tid_to_local)
        self._shot_obs[shot_id] = entry
        return entry

    def get_shot_bearings_cam(self, shot_id: str, camera: Any) -> np.ndarray:
        """Return `(K, 3)` float64 camera-frame bearings, cached & auto-invalidated on camera change."""
        cam_key = (camera.id, tuple(camera.get_parameters_values().tolist()))
        cached = self._shot_bearings.get(shot_id)
        if cached is not None and cached[0] == cam_key:
            return cached[1]
        _, _, pts, _, _ = self.get_shot_obs(shot_id)
        if len(pts) == 0:
            b = np.empty((0, 3), dtype=np.float64)
        else:
            b = np.asarray(camera.pixel_bearing_many(pts), dtype=np.float64)
        self._shot_bearings[shot_id] = (cam_key, b)
        return b

    def sync_recon_mask(self, reconstruction: Any) -> None:
        rid = id(reconstruction)
        n_pts = len(reconstruction.points)
        if self._mask_recon_id == rid and self._recon_mask_count == n_pts:
            return
        self._mask_recon_id = rid
        self._recon_mask.fill(0)
        t2i = self.track_to_int
        cnt = 0
        for tid in reconstruction.points:
            idx = t2i.get(tid)
            if idx is not None:
                self._recon_mask[idx] = 1
                cnt += 1
        self._recon_mask_count = cnt

    def mark_point_added(self, reconstruction: Any, tid: str) -> None:
        if self._mask_recon_id != id(reconstruction):
            return
        idx = self.track_to_int.get(tid)
        if idx is not None and self._recon_mask[idx] == 0:
            self._recon_mask[idx] = 1
            self._recon_mask_count += 1

    def mark_point_removed(self, reconstruction: Any, tid: str) -> None:
        if self._mask_recon_id != id(reconstruction):
            return
        idx = self.track_to_int.get(tid)
        if idx is not None and self._recon_mask[idx] == 1:
            self._recon_mask[idx] = 0
            self._recon_mask_count -= 1


class BrownFastOutlierEngine:
    """Zero-pybind11-dict-copy exact Brown reprojection error & outlier engine.

    Maintains flat contiguous arrays of bundled `(track, shot, uv, err)` slots in
    sync with `reconstruction` and computes exact Brown residuals + O(N) C++
    `std::nth_element` median/MAD thresholds in parallel OpenMP — matching OpenSfM's
    `lm.reprojection_errors` and `get_actual_threshold` to machine epsilon (~1e-15).
    """

    def __init__(self, initial_cap: int = 131072) -> None:
        self._cap = max(4096, int(initial_cap))
        self._n = 0
        self._obs_shot_idx = np.empty(self._cap, dtype=np.int32)
        self._obs_uv = np.empty((self._cap, 2), dtype=np.float64)
        self._errs = np.empty((self._cap, 2), dtype=np.float64)

        self._shot_to_idx: Dict[str, int] = {}
        self._idx_to_shot: List[str] = []

        # Active bundled slots (included in AUTO error distribution)
        self._track_slots: Dict[str, List[int]] = {}
        self._slot_owner: List[Tuple[str, int]] = []

        # Unbundled observations waiting for their first bundle
        self._pending_obs: Dict[str, List[Tuple[int, float, float]]] = {}
        self._recon_id: Optional[int] = None

    def reset(self, recon_id: Optional[int] = None) -> None:
        self._n = 0
        self._shot_to_idx.clear()
        self._idx_to_shot.clear()
        self._track_slots.clear()
        self._slot_owner.clear()
        self._pending_obs.clear()
        self._recon_id = recon_id

    def _grow(self, needed: int) -> None:
        if needed <= self._cap:
            return
        new_cap = max(needed, self._cap * 2)
        for attr, shape_tail, dtype in (
            ("_obs_shot_idx", (), np.int32),
            ("_obs_uv", (2,), np.float64),
            ("_errs", (2,), np.float64),
        ):
            old = getattr(self, attr)
            new = np.empty((new_cap,) + shape_tail, dtype=dtype)
            if self._n > 0:
                new[: self._n] = old[: self._n]
            setattr(self, attr, new)
        self._cap = new_cap

    def _get_shot_idx(self, shot_id: str) -> int:
        si = self._shot_to_idx.get(shot_id)
        if si is None:
            si = len(self._idx_to_shot)
            self._shot_to_idx[shot_id] = si
            self._idx_to_shot.append(shot_id)
        return si

    def record_pending_obs(self, recon_id: int, tid: str, shot_id: str, u: float, v: float) -> None:
        if self._recon_id != recon_id:
            self.reset(recon_id)
        si = self._get_shot_idx(shot_id)
        self._pending_obs.setdefault(tid, []).append((si, u, v))

    def _append_slots(self, tid: str, items: List[Tuple[int, float, float]]) -> None:
        if not items:
            return
        k = len(items)
        self._grow(self._n + k)
        slots = self._track_slots.get(tid)
        if slots is None:
            slots = []
            self._track_slots[tid] = slots
        base_pos = len(slots)
        base_idx = self._n
        for j, (si, u, v) in enumerate(items):
            idx = base_idx + j
            self._obs_shot_idx[idx] = si
            self._obs_uv[idx, 0] = u
            self._obs_uv[idx, 1] = v
            self._errs[idx, 0] = 0.0
            self._errs[idx, 1] = 0.0
            self._slot_owner.append((tid, base_pos + j))
            slots.append(idx)
        self._n += k

    def _remove_slots_desc(self, slots_to_remove: List[int]) -> None:
        """Remove an arbitrary set of slot indices via O(1) swap-pop in descending order."""
        if not slots_to_remove:
            return
        # Sort descending & deduplicate so `last` is never still pending removal
        unique_desc = sorted(set(slots_to_remove), reverse=True)
        for s in unique_desc:
            tid, pos = self._slot_owner[s]
            t_slots = self._track_slots[tid]
            # Remove `pos` from t_slots by swapping with last element of t_slots
            t_last_pos = len(t_slots) - 1
            if pos != t_last_pos:
                moved_slot = t_slots[t_last_pos]
                t_slots[pos] = moved_slot
                self._slot_owner[moved_slot] = (tid, pos)
            t_slots.pop()
            if not t_slots:
                del self._track_slots[tid]

            # Swap-pop slot `s` with global `last`
            last = self._n - 1
            if s != last:
                self._obs_shot_idx[s] = self._obs_shot_idx[last]
                self._obs_uv[s, 0] = self._obs_uv[last, 0]
                self._obs_uv[s, 1] = self._obs_uv[last, 1]
                self._errs[s, 0] = self._errs[last, 0]
                self._errs[s, 1] = self._errs[last, 1]
                ltid, lpos = self._slot_owner[last]
                self._slot_owner[s] = (ltid, lpos)
                self._track_slots[ltid][lpos] = s
            self._slot_owner.pop()
            self._n -= 1

    def remove_track(self, tid: str) -> None:
        self._pending_obs.pop(tid, None)
        slots = self._track_slots.get(tid)
        if slots:
            self._remove_slots_desc(list(slots))

    @staticmethod
    def is_supported(reconstruction: Any, config: Dict[str, Any]) -> bool:
        if config.get("bundle_outlier_filtering_type") not in ("AUTO", "FIXED"):
            return False
        if len(reconstruction.cameras) != 1:
            return False
        cam = next(iter(reconstruction.cameras.values()))
        if getattr(cam, "projection_type", "") != "brown":
            return False
        for rc in reconstruction.rig_cameras.values():
            p = rc.pose
            if np.linalg.norm(p.translation) > 1e-12 or np.linalg.norm(p.rotation) > 1e-12:
                return False
        return True

    def run_remove_outliers(
        self,
        reconstruction: Any,
        config: Dict[str, Any],
        cache: ShotCache,
        points: Optional[Iterable[str]] = None,
    ) -> int:
        rid = id(reconstruction)
        if self._recon_id != rid:
            self.reset(rid)

        rpts = reconstruction.points
        rshots = reconstruction.shots
        cam = next(iter(reconstruction.cameras.values()))
        cam_tuple = (
            float(cam.focal),
            float(cam.focal * cam.aspect_ratio),
            float(cam.principal_point[0]),
            float(cam.principal_point[1]),
            float(cam.k1),
            float(cam.k2),
            float(cam.k3),
            float(cam.p1),
            float(cam.p2),
        )
        n_threads = int(config.get("processes", 16))

        target_iter = list(rpts.keys()) if points is None else list(points)

        # Ensure every shot in reconstruction has an index & extract R, t arrays
        for sid in rshots:
            self._get_shot_idx(sid)
        n_shots = len(self._idx_to_shot)
        shot_R = np.zeros((n_shots, 3, 3), dtype=np.float64)
        shot_t = np.zeros((n_shots, 3), dtype=np.float64)
        for sid, sh in rshots.items():
            si = self._shot_to_idx[sid]
            shot_R[si] = sh.pose.get_rotation_matrix()
            shot_t[si] = sh.pose.translation

        # Promote pending observations (or bootstrap tracks) for target_iter into active slots
        valid_pids: List[str] = []
        pt_coords: List[Any] = []
        update_slots_l: List[int] = []
        obs_local_pt_l: List[int] = []

        for pid in target_iter:
            if pid not in rpts:
                self.remove_track(pid)
                continue
            lm = rpts[pid]
            pend = self._pending_obs.pop(pid, None)
            if pend:
                # Filter out any duplicate shot already in _track_slots[pid]
                existing = self._track_slots.get(pid)
                if existing:
                    ex_s = {int(self._obs_shot_idx[s]) for s in existing}
                    pend = [it for it in pend if it[0] not in ex_s]
                self._append_slots(pid, pend)
            slots = self._track_slots.get(pid)
            if not slots:
                # Unseen track (e.g., created by bootstrap_reconstruction): inspect once
                obs_items: List[Tuple[int, float, float]] = []
                for sh in lm.get_observations():
                    o = sh.get_landmark_observation(lm)
                    obs_items.append((self._get_shot_idx(sh.id), float(o.point[0]), float(o.point[1])))
                if obs_items:
                    self._append_slots(pid, obs_items)
                    slots = self._track_slots.get(pid)
            if not slots:
                continue
            lp = len(valid_pids)
            valid_pids.append(pid)
            pt_coords.append(lm.coordinates)
            update_slots_l.extend(slots)
            obs_local_pt_l.extend([lp] * len(slots))

        if update_slots_l:
            u_slots = np.asarray(update_slots_l, dtype=np.int32)
            u_lpt = np.asarray(obs_local_pt_l, dtype=np.int32)
            pt_xyz = np.asarray(pt_coords, dtype=np.float64)
            update_reproj_errors_brown(
                u_slots, u_lpt, self._obs_shot_idx, self._obs_uv,
                pt_xyz, shot_R, shot_t, cam_tuple, self._errs, num_threads=n_threads,
            )
        else:
            u_slots = np.empty(0, dtype=np.int32)

        # Compute exact threshold
        filter_type = config["bundle_outlier_filtering_type"]
        if filter_type == "AUTO":
            mean, std = exact_error_distribution(self._errs, self._n, num_threads=n_threads)
            threshold = float(config["bundle_outlier_auto_ratio"]) * math.hypot(
                float(mean[0]) + std, float(mean[1]) + std
            )
        else:
            threshold = float(config["bundle_outlier_fixed_threshold"])
        threshold_sqr = threshold * threshold

        # Vectorized outlier detection on updated slots ONLY
        outlier_slots: List[int] = []
        if len(u_slots) > 0:
            e_sub = self._errs[u_slots]
            err_sq = e_sub[:, 0] * e_sub[:, 0] + e_sub[:, 1] * e_sub[:, 1]
            bad_mask = err_sq > threshold_sqr
            if np.any(bad_mask):
                outlier_slots = u_slots[bad_mask].tolist()

        rmap = reconstruction.map
        touched_tracks: Set[str] = set()
        for slot in outlier_slots:
            tid, _ = self._slot_owner[slot]
            sid = self._idx_to_shot[int(self._obs_shot_idx[slot])]
            rmap.remove_observation(sid, tid)
            touched_tracks.add(tid)

        # Remove outlier slots from our flat table
        self._remove_slots_desc(outlier_slots)

        # Drop landmarks with < 2 remaining observations
        for tid in touched_tracks:
            if tid in rpts:
                lm = rpts[tid]
                if lm.number_of_observations() < 2:
                    rmap.remove_landmark(lm)
                    cache.mark_point_removed(reconstruction, tid)
                    self.remove_track(tid)

        return len(outlier_slots)


def _pack_and_triangulate(
    shot_ids_order: List[str],
    shot_origins: np.ndarray,
    tids_int_chunks: List[np.ndarray],
    sidx_chunks: List[np.ndarray],
    local_idx_chunks: List[np.ndarray],
    bw_chunks: List[np.ndarray],
    shot_obs_lists: List[List[Any]],
    int_to_track: List[str],
    reconstruction: Any,
    cache: ShotCache,
    config: Dict[str, Any],
    seed: int,
    brown_engine: Optional[BrownFastOutlierEngine] = None,
) -> int:
    """Group per-shot observations by track into CSR, run parallel C++ triangulation,
    and store valid landmarks & inlier observations in `reconstruction`.
    """
    if not tids_int_chunks:
        return 0

    all_tids = np.concatenate(tids_int_chunks)
    if len(all_tids) < 2:
        return 0
    all_sidx = np.concatenate(sidx_chunks)
    all_lidx = np.concatenate(local_idx_chunks)
    all_bw = np.concatenate(bw_chunks, axis=0)

    # Sort observations by track id to form contiguous CSR slices
    order = np.argsort(all_tids, kind="mergesort")
    s_tids = all_tids[order]
    s_sidx = all_sidx[order]
    s_lidx = all_lidx[order]
    s_bw = np.ascontiguousarray(all_bw[order], dtype=np.float64)

    # Identify unique track runs with >= 2 observations
    change = np.empty(len(s_tids) + 1, dtype=np.bool_)
    change[0] = True
    change[-1] = True
    change[1:-1] = s_tids[1:] != s_tids[:-1]
    boundaries = np.flatnonzero(change)
    run_lens = boundaries[1:] - boundaries[:-1]
    keep_runs = run_lens >= 2
    if not np.any(keep_runs):
        return 0

    starts = boundaries[:-1][keep_runs]
    ends = boundaries[1:][keep_runs]
    kept_track_ints = s_tids[starts]

    # If some tracks had < 2 obs, compact to only >= 2 obs tracks
    if not np.all(keep_runs):
        lens = ends - starts
        offsets = np.zeros(len(lens) + 1, dtype=np.int32)
        np.cumsum(lens, out=offsets[1:])
        total_m = int(offsets[-1])
        c_sidx = np.empty(total_m, dtype=np.int32)
        c_lidx = np.empty(total_m, dtype=np.int32)
        c_bw = np.empty((total_m, 3), dtype=np.float64)
        # Vectorized gather via repeat/arange
        starts_rep = np.repeat(starts, lens)
        in_run = np.arange(total_m, dtype=np.int64) - np.repeat(offsets[:-1].astype(np.int64), lens)
        gather_idx = starts_rep + in_run
        c_sidx[:] = s_sidx[gather_idx]
        c_lidx[:] = s_lidx[gather_idx]
        c_bw[:] = s_bw[gather_idx]
    else:
        offsets = boundaries.astype(np.int32)
        c_sidx = s_sidx.astype(np.int32, copy=False)
        c_lidx = s_lidx.astype(np.int32, copy=False)
        c_bw = s_bw

    out_valid, out_xyz, out_inliers = triangulate_tracks_batch(
        track_offsets=offsets,
        obs_shot_idx=c_sidx,
        obs_bearings_world=c_bw,
        shot_origins=shot_origins,
        reproj_threshold=float(config["triangulation_threshold"]),
        min_ray_angle_deg=float(config["triangulation_min_ray_angle"]),
        refinement_iterations=int(config["triangulation_refinement_iterations"]),
        mode=str(config["triangulation_type"]),
        seed=seed,
        num_threads=int(config.get("processes", 16)),
    )

    valid_idx = np.flatnonzero(out_valid)
    added = 0
    offsets_l = offsets.tolist()
    c_sidx_l = c_sidx.tolist()
    c_lidx_l = c_lidx.tolist()
    inliers_l = out_inliers.tolist()
    rid = id(reconstruction)

    for ti in valid_idx.tolist():
        tid_str = int_to_track[int(kept_track_ints[ti])]
        reconstruction.create_point(tid_str, out_xyz[ti])
        cache.mark_point_added(reconstruction, tid_str)
        lo = offsets_l[ti]
        hi = offsets_l[ti + 1]
        for k in range(lo, hi):
            if inliers_l[k]:
                si = c_sidx_l[k]
                li = c_lidx_l[k]
                obs_obj = shot_obs_lists[si][li]
                sid = shot_ids_order[si]
                reconstruction.add_observation(sid, tid_str, obs_obj)
                if brown_engine is not None:
                    p = obs_obj.point
                    brown_engine.record_pending_obs(rid, tid_str, sid, float(p[0]), float(p[1]))
        added += 1
    return added


def install_fast_reconstruct_hooks(data: Any, tracks_manager: Any) -> Dict[str, Any]:
    """Install strictly lossless accelerators on `opensfm.reconstruction` and return stats handle."""
    from opensfm import multiview, pygeometry, reconstruction as rec_mod

    cache = ShotCache(tracks_manager, data)
    err_table = IncrementalErrorTable()
    brown_engine = BrownFastOutlierEngine()
    use_cpp = is_cpp_available()
    stats = {
        "retriangulate_calls": 0,
        "retriangulate_sec": 0.0,
        "tri_shot_calls": 0,
        "tri_shot_sec": 0.0,
        "remove_outliers_calls": 0,
        "remove_outliers_sec": 0.0,
        "resect_calls": 0,
        "resect_sec": 0.0,
        "recon_pts_calls": 0,
        "recon_pts_sec": 0.0,
        "cpp_enabled": use_cpp,
    }
    seed_counter = [1000]

    orig_bundle = rec_mod.bundle
    orig_bundle_local = rec_mod.bundle_local
    orig_retriangulate = rec_mod.retriangulate
    orig_tri_shot = rec_mod.triangulate_shot_features

    # 1. Hook global `bundle` so err_table knows all errors changed
    def fast_bundle(reconstruction, camera_priors, rig_camera_priors, gcp, config):
        rep = orig_bundle(reconstruction, camera_priors, rig_camera_priors, gcp, config)
        err_table.needs_full_rebuild = True
        return rep

    # 2. Hook `bundle_local` (no extra work needed; bundled_points are passed straight to remove_outliers)
    def fast_bundle_local(reconstruction, camera_priors, rig_camera_priors, gcp, central_shot_id, config):
        return orig_bundle_local(
            reconstruction, camera_priors, rig_camera_priors, gcp, central_shot_id, config
        )

    # 3. Exact Incremental `remove_outliers` (C++ OpenMP Brown engine when supported; exact fallback otherwise)
    def fast_remove_outliers(reconstruction, config, points=None):
        t0 = time.perf_counter()
        stats["remove_outliers_calls"] += 1
        if use_cpp and BrownFastOutlierEngine.is_supported(reconstruction, config):
            n_out = brown_engine.run_remove_outliers(reconstruction, config, cache, points=points)
            rec_mod.logger.info("Removed outliers: {}".format(n_out))
            stats["remove_outliers_sec"] += time.perf_counter() - t0
            return n_out

        filter_type = config["bundle_outlier_filtering_type"]
        rid = id(reconstruction)
        rpts = reconstruction.points
        cached_re: Optional[List[Tuple[str, Dict[str, Any]]]] = None

        if filter_type == "AUTO":
            if err_table.needs_full_rebuild or err_table._recon_id != rid or points is None:
                # Single pass over reconstruction.points: populate err_table AND cache dicts for outlier scan
                err_table.clear()
                err_table._recon_id = rid
                cached_re = []
                for tid, lm in rpts.items():
                    re = lm.reprojection_errors
                    if not re:
                        continue
                    cached_re.append((tid, re))
                    vals = list(re.values())
                    k = len(vals)
                    err_table._grow(err_table._n + k)
                    slots = []
                    base = err_table._n
                    for j, e in enumerate(vals):
                        idx = base + j
                        err_table._errs[idx, 0] = e[0]
                        err_table._errs[idx, 1] = e[1]
                        err_table._slot_owner.append((tid, j))
                        slots.append(idx)
                    err_table._n += k
                    err_table._track_slots[tid] = slots
                err_table.needs_full_rebuild = False
                if points is not None:
                    # Restrict outlier scan to requested `points` subset
                    pts_set = set(points)
                    cached_re = [(tid, re) for tid, re in cached_re if tid in pts_set]
            else:
                # Local BA only modified reprojection_errors of `points` (`bundled_points`)!
                cached_re = []
                for pid in points:
                    if pid in rpts:
                        re = rpts[pid].reprojection_errors
                        if re:
                            cached_re.append((pid, re))
                            err_table.update_track(pid, re.values())
                        else:
                            err_table.remove_track(pid)
                    else:
                        err_table.remove_track(pid)
            threshold_sqr = err_table.get_actual_threshold(config) ** 2
        elif filter_type == "FIXED":
            threshold_sqr = float(config["bundle_outlier_fixed_threshold"]) ** 2
        else:
            threshold_sqr = 1.0

        outliers = []
        if cached_re is not None:
            for point_id, re in cached_re:
                for shot_id, error in re.items():
                    if error[0] * error[0] + error[1] * error[1] > threshold_sqr:
                        outliers.append((point_id, shot_id))
        else:
            target_points = rpts if points is None else points
            for point_id in target_points:
                for shot_id, error in rpts[point_id].reprojection_errors.items():
                    if error[0] * error[0] + error[1] * error[1] > threshold_sqr:
                        outliers.append((point_id, shot_id))

        track_ids = set()
        rmap = reconstruction.map
        for track, shot_id in outliers:
            rmap.remove_observation(shot_id, track)
            track_ids.add(track)

        for track in track_ids:
            if track in rpts:
                lm = rpts[track]
                if lm.number_of_observations() < 2:
                    rmap.remove_landmark(lm)
                    cache.mark_point_removed(reconstruction, track)
                    if filter_type == "AUTO":
                        err_table.remove_track(track)
                elif filter_type == "AUTO":
                    err_table.update_track(track, lm.reprojection_errors.values())

        rec_mod.logger.info("Removed outliers: {}".format(len(outliers)))
        stats["remove_outliers_sec"] += time.perf_counter() - t0
        return len(outliers)

    # 4. Exact Parallel C++ `retriangulate`
    def fast_retriangulate(tm, reconstruction, config):
        if not use_cpp or config.get("triangulation_type") not in ("ROBUST", "FULL"):
            res = orig_retriangulate(tm, reconstruction, config)
            err_table.needs_full_rebuild = True
            return res

        t0 = time.perf_counter()
        stats["retriangulate_calls"] += 1
        chrono = rec_mod.Chronometer()
        report: Dict[str, Any] = {"num_points_before": len(reconstruction.points)}

        reconstruction.points = {}
        err_table.needs_full_rebuild = True
        brown_engine.reset(id(reconstruction))
        cache._mask_recon_id = id(reconstruction)
        cache._recon_mask.fill(0)
        cache._recon_mask_count = 0

        recon_shots = [im for im in reconstruction.shots.keys() if im in cache.all_shot_ids]
        n_shots = len(recon_shots)
        if n_shots >= 2:
            shot_origins = np.empty((n_shots, 3), dtype=np.float64)
            tids_chunks: List[np.ndarray] = []
            sidx_chunks: List[np.ndarray] = []
            lidx_chunks: List[np.ndarray] = []
            bw_chunks: List[np.ndarray] = []
            obs_lists: List[List[Any]] = []

            for si, sid in enumerate(recon_shots):
                shot = reconstruction.shots[sid]
                shot_origins[si] = shot.pose.get_origin()
                R_inv = shot.pose.get_rotation_matrix().T
                _, tids_int, _, obs_objs, _ = cache.get_shot_obs(sid)
                b_cam = cache.get_shot_bearings_cam(sid, shot.camera)
                obs_lists.append(obs_objs)
                if len(tids_int) == 0:
                    continue
                tids_chunks.append(tids_int)
                sidx_chunks.append(np.full(len(tids_int), si, dtype=np.int32))
                lidx_chunks.append(np.arange(len(tids_int), dtype=np.int32))
                bw_chunks.append(b_cam @ R_inv.T)

            seed_counter[0] += 1
            _pack_and_triangulate(
                shot_ids_order=recon_shots,
                shot_origins=shot_origins,
                tids_int_chunks=tids_chunks,
                sidx_chunks=sidx_chunks,
                local_idx_chunks=lidx_chunks,
                bw_chunks=bw_chunks,
                shot_obs_lists=obs_lists,
                int_to_track=cache.int_to_track,
                reconstruction=reconstruction,
                cache=cache,
                config=config,
                seed=seed_counter[0],
                brown_engine=brown_engine,
            )

        report["num_points_after"] = len(reconstruction.points)
        chrono.lap("retriangulate")
        report["wall_time"] = chrono.total_time()
        stats["retriangulate_sec"] += time.perf_counter() - t0
        return report

    # 5. Exact Parallel C++ `triangulate_shot_features`
    def fast_triangulate_shot_features(tm, reconstruction, shot_ids, config):
        if not use_cpp or config.get("triangulation_type") not in ("ROBUST", "FULL"):
            orig_tri_shot(tm, reconstruction, shot_ids, config)
            return

        t0 = time.perf_counter()
        stats["tri_shot_calls"] += 1
        cache.sync_recon_mask(reconstruction)

        # Collect candidate track ints seen by new shot_ids that are NOT yet reconstructed
        cand_track_ints: Set[int] = set()
        rpts = reconstruction.points
        for s in shot_ids:
            if s not in cache.all_shot_ids:
                continue
            tids_str, tids_int, _, _, _ = cache.get_shot_obs(s)
            for tid_s, tid_i in zip(tids_str, tids_int.tolist()):
                if tid_s not in rpts:
                    cand_track_ints.add(tid_i)

        if not cand_track_ints:
            stats["tri_shot_sec"] += time.perf_counter() - t0
            return

        # Mark candidate tracks in a compact lookup mask so we can filter per-shot in C/NumPy
        cand_mask = np.zeros(cache.num_tracks, dtype=np.bool_)
        cand_arr = np.fromiter(cand_track_ints, dtype=np.int32, count=len(cand_track_ints))
        cand_mask[cand_arr] = True

        recon_shots = [im for im in reconstruction.shots.keys() if im in cache.all_shot_ids]
        shot_origins_list: List[np.ndarray] = []
        active_shots: List[str] = []
        tids_chunks: List[np.ndarray] = []
        sidx_chunks: List[np.ndarray] = []
        lidx_chunks: List[np.ndarray] = []
        bw_chunks: List[np.ndarray] = []
        obs_lists: List[List[Any]] = []

        for sid in recon_shots:
            _, tids_int, _, obs_objs, _ = cache.get_shot_obs(sid)
            if len(tids_int) == 0:
                continue
            sel = np.flatnonzero(cand_mask[tids_int])
            if len(sel) == 0:
                continue
            si = len(active_shots)
            active_shots.append(sid)
            shot = reconstruction.shots[sid]
            shot_origins_list.append(shot.pose.get_origin())
            R_inv = shot.pose.get_rotation_matrix().T
            b_cam = cache.get_shot_bearings_cam(sid, shot.camera)
            obs_lists.append(obs_objs)
            tids_chunks.append(tids_int[sel])
            sidx_chunks.append(np.full(len(sel), si, dtype=np.int32))
            lidx_chunks.append(sel.astype(np.int32))
            bw_chunks.append(b_cam[sel] @ R_inv.T)

        if len(active_shots) >= 2:
            shot_origins = np.asarray(shot_origins_list, dtype=np.float64)
            seed_counter[0] += 1
            _pack_and_triangulate(
                shot_ids_order=active_shots,
                shot_origins=shot_origins,
                tids_int_chunks=tids_chunks,
                sidx_chunks=sidx_chunks,
                local_idx_chunks=lidx_chunks,
                bw_chunks=bw_chunks,
                shot_obs_lists=obs_lists,
                int_to_track=cache.int_to_track,
                reconstruction=reconstruction,
                cache=cache,
                config=config,
                seed=seed_counter[0],
                brown_engine=brown_engine,
            )
        stats["tri_shot_sec"] += time.perf_counter() - t0

    # 6. Fast `reconstructed_points_for_images` via uint8 mask
    def fast_reconstructed_points_for_images(tm, reconstruction, images):
        t0 = time.perf_counter()
        stats["recon_pts_calls"] += 1
        cache.sync_recon_mask(reconstruction)
        mask = cache._recon_mask
        rshots = reconstruction.shots
        res: List[Tuple[str, int]] = []
        for im in images:
            if im in rshots or im not in cache.all_shot_ids:
                continue
            _, tids_int, _, _, _ = cache.get_shot_obs(im)
            cnt = int(mask[tids_int].sum()) if len(tids_int) > 0 else 0
            if cnt > 0:
                res.append((im, cnt))
        res.sort(key=lambda x: -x[1])
        stats["recon_pts_sec"] += time.perf_counter() - t0
        return res

    # 7. Fast `resect` with cached EXIF, rig assignments, and camera bearings
    def fast_resect(data_arg, tm, reconstruction, shot_id, threshold, min_inliers):
        t0 = time.perf_counter()
        stats["resect_calls"] += 1
        rig_assignments = cache.get_rig_assignments()
        camera = reconstruction.cameras[cache.get_exif_camera_id(shot_id)]

        cache.sync_recon_mask(reconstruction)
        tids_str, tids_int, _, _, _ = cache.get_shot_obs(shot_id)
        sel = np.flatnonzero(cache._recon_mask[tids_int])
        if len(sel) < 5:
            stats["resect_sec"] += time.perf_counter() - t0
            return False, set(), {"num_common_points": int(len(sel))}

        b_cam = cache.get_shot_bearings_cam(shot_id, camera)
        bs = np.ascontiguousarray(b_cam[sel], dtype=np.float64)
        rpts = reconstruction.points
        ids = [tids_str[i] for i in sel.tolist()]
        Xs = np.array([rpts[t].coordinates for t in ids], dtype=np.float64)

        T = multiview.absolute_pose_ransac(bs, Xs, threshold, 1000, 0.999)
        R = T[:, :3]
        t = T[:, 3]

        reprojected_bs = R.T.dot((Xs - t).T).T
        reprojected_bs /= np.linalg.norm(reprojected_bs, axis=1)[:, np.newaxis]

        inliers = np.linalg.norm(reprojected_bs - bs, axis=1) < threshold
        ninliers = int(np.sum(inliers))

        rec_mod.logger.info("{} resection inliers: {} / {}".format(shot_id, ninliers, len(bs)))
        report: Dict[str, Any] = {
            "num_common_points": len(bs),
            "num_inliers": ninliers,
        }
        if ninliers >= min_inliers:
            R = T[:, :3].T
            t = -R.dot(T[:, 3])
            assert shot_id not in reconstruction.shots

            new_shots = rec_mod.add_shot(
                data_arg, reconstruction, rig_assignments, shot_id, pygeometry.Pose(R, t)
            )
            if shot_id in rig_assignments:
                rec_mod.triangulate_shot_features(tm, reconstruction, new_shots, data_arg.config)
            _, _, pts_2d, obs_objs, _ = cache.get_shot_obs(shot_id)
            sel_l = sel.tolist()
            rid = id(reconstruction)
            for i, succeed in enumerate(inliers):
                if succeed:
                    li = sel_l[i]
                    reconstruction.add_observation(shot_id, ids[i], obs_objs[li])
                    brown_engine.record_pending_obs(
                        rid, ids[i], shot_id, float(pts_2d[li, 0]), float(pts_2d[li, 1])
                    )
            report["shots"] = list(new_shots)
            stats["resect_sec"] += time.perf_counter() - t0
            return True, new_shots, report
        else:
            stats["resect_sec"] += time.perf_counter() - t0
            return False, set(), report

    # 8. Cached EXIF lookup in `_pair_reconstructability_arguments`
    def fast_pair_reconstructability_arguments(track_dict, cameras, data_arg):
        threshold = 4 * data_arg.config["five_point_algo_threshold"]
        args = []
        for (im1, im2), (_, p1, p2) in track_dict.items():
            camera1 = cameras[cache.get_exif_camera_id(im1)]
            camera2 = cameras[cache.get_exif_camera_id(im2)]
            args.append((im1, im2, p1, p2, camera1, camera2, threshold))
        return args

    rec_mod.bundle = fast_bundle
    rec_mod.bundle_local = fast_bundle_local
    rec_mod.remove_outliers = fast_remove_outliers
    rec_mod.retriangulate = fast_retriangulate
    rec_mod.triangulate_shot_features = fast_triangulate_shot_features
    rec_mod.reconstructed_points_for_images = fast_reconstructed_points_for_images
    rec_mod.resect = fast_resect
    rec_mod._pair_reconstructability_arguments = fast_pair_reconstructability_arguments
    return stats


def run_fast_reconstruct(opensfm_dir: str) -> Dict[str, Any]:
    from opensfm import dataset, io, reconstruction

    t0 = time.perf_counter()
    data = dataset.DataSet(opensfm_dir)
    tracks_manager = data.load_tracks_manager()
    stats = install_fast_reconstruct_hooks(data, tracks_manager)

    algorithm = data.config.get("reconstruction_algorithm", "incremental")
    if algorithm == "incremental":
        report, reconstructions = reconstruction.incremental_reconstruction(data, tracks_manager)
    elif algorithm == "triangulation":
        report, reconstructions = reconstruction.triangulation_reconstruction(data, tracks_manager)
    elif algorithm == "planar":
        report, reconstructions = reconstruction.planar_reconstruction(data, tracks_manager)
    else:
        raise RuntimeError(f"Unsupported algorithm for reconstruction {algorithm}")

    data.save_reconstruction(reconstructions)
    data.save_report(io.json_dumps(report), "reconstruction.json")
    total_sec = time.perf_counter() - t0
    stats["total_sec"] = total_sec
    logger.info(
        "fast_reconstruct done in %.2fs | retri=%d (%.2fs), tri_shot=%d (%.2fs), "
        "remove_outliers=%d (%.2fs), resect=%d (%.2fs), recon_pts=%d (%.2fs), cpp=%s",
        total_sec,
        stats["retriangulate_calls"],
        stats["retriangulate_sec"],
        stats["tri_shot_calls"],
        stats["tri_shot_sec"],
        stats["remove_outliers_calls"],
        stats["remove_outliers_sec"],
        stats["resect_calls"],
        stats["resect_sec"],
        stats["recon_pts_calls"],
        stats["recon_pts_sec"],
        stats["cpp_enabled"],
    )
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description="Lossless accelerated OpenSfM reconstruct")
    ap.add_argument("--opensfm-dir", required=True)
    args = ap.parse_args()
    run_fast_reconstruct(args.opensfm_dir)


if __name__ == "__main__":
    main()
