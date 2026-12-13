#!/usr/bin/env python3
"""
Site-agnostic, strictly from-scratch Roll-Flip & Misorientation Repair for aerial SfM.

Detects orientation outliers relative to the reconstruction's dominant pose (works for
near-nadir and oblique Avatar flights), plus sequential flight-trajectory discontinuities
(>30 deg) with +/-5 frame dilation:
  1. Keep the clean core whose R[1,2]/R[2,2] stay within +/-0.30 / +/-0.20 of the medians
     (no absolute nadir-only gates) and have no sequential jumps.
  2. Re-triangulate ONLY physical ground 3D points (pt_z < cam_z_med - 10 m) across the clean core.
  3. Iteratively re-resect dropped/unregistered images via P3P RANSAC (`osfm_rec.resect`)
     enforcing consistency with the clean-core medians and gps_err < 25 m, with sky-point
     pruning and periodic fast global BA every 120 added shots.
  4. Save the cleaned topocentric reconstruction to `reconstruction.initial.topo.json`
     and `reconstruction.json`, ready for unmodified Stage 3 `run_selfcal_full_ba.py`.
  Short-circuits when no outliers are found, or when relative gates would drop every shot.
"""
import argparse
import json
import logging
import math
import os
import shutil
import time
from collections import defaultdict

import numpy as np
from opensfm import dataset, io, pybundle, reconstruction as osfm_rec, types

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("repair_rolled")


def triangulate_linear(rays_origins):
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for C, d in rays_origins:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    if np.linalg.cond(A) > 1e7:
        return None
    return np.linalg.solve(A, b)


def shot_r12_r22(shot):
    R = shot.pose.get_rotation_matrix()
    return float(R[1, 2]), float(R[2, 2])


def rot_angle_deg(R1, R2) -> float:
    tr = float(np.trace(R1 @ R2.T))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))


def parse_flight_and_frame(sid: str):
    parts = sid.split("_")
    fl = parts[3] if len(parts) > 3 else "F0"
    tail = sid.split("__")[-1].split(".")[0]
    try:
        fnum = int(tail)
    except ValueError:
        fnum = -1
    return fl, fnum


def violates_neighbor_continuity(rc, im: str, R_cand, max_dt: int = 40, max_ang_deg: float = 22.0, max_dr22: float = 0.15) -> bool:
    fl_c, fn_c = parse_flight_and_frame(im)
    if fn_c < 0:
        return False
    best_prev = None
    best_next = None
    for sid, s in rc.shots.items():
        if sid == im:
            continue
        fl, fn = parse_flight_and_frame(sid)
        if fl != fl_c or fn < 0:
            continue
        dt = fn - fn_c
        if -max_dt <= dt < 0:
            if best_prev is None or dt > best_prev[0]:
                best_prev = (dt, s)
        elif 0 < dt <= max_dt:
            if best_next is None or dt < best_next[0]:
                best_next = (dt, s)
    for nb in (best_prev, best_next):
        if nb is None:
            continue
        R_nb = nb[1].pose.get_rotation_matrix()
        ang = rot_angle_deg(R_cand, R_nb)
        dr22 = abs(float(R_cand[2, 2]) - float(R_nb[2, 2]))
        if ang > max_ang_deg or dr22 > max_dr22:
            return True
    return False


def shot_gps_err(shot) -> float:
    if not shot.metadata.gps_position.has_value:
        return 0.0
    return float(np.linalg.norm(shot.pose.get_origin() - np.array(shot.metadata.gps_position.value, dtype=np.float64)))


def prune_sky_points(rc, max_pt_z: float) -> int:
    bad = [pid for pid, pt in rc.points.items() if pt.coordinates[2] >= max_pt_z or not np.all(np.isfinite(pt.coordinates))]
    for pid in bad:
        rc.remove_point(pid)
    return len(bad)


def fast_global_ba(rc, tm, cid, cam_locked, max_pt_z, gps_sd=1.5, max_pts=80000, max_iters=25, threads=16, seed=42):
    rng = np.random.default_rng(seed)
    scale = float(max(cam_locked.width, cam_locked.height))
    pids = list(rc.points.keys())
    if len(pids) > max_pts:
        pids = list(rng.choice(pids, size=max_pts, replace=False))

    ba = pybundle.BundleAdjuster()
    ba.add_camera(cid, cam_locked, cam_locked, True)
    added_rc = set()
    for sid, s in rc.shots.items():
        if s.rig_camera_id not in added_rc:
            ba.add_rig_camera(s.rig_camera_id, s.rig_camera.pose, s.rig_camera.pose, True)
            added_rc.add(s.rig_camera_id)
        ba.add_rig_instance(s.rig_instance_id, s.pose, {sid: cid}, {sid: s.rig_camera_id}, False)
        if s.metadata.gps_position.has_value:
            ba.add_rig_instance_position_prior(
                s.rig_instance_id, s.metadata.gps_position.value, [gps_sd, gps_sd, gps_sd], "gps"
            )

    n_pts = 0
    n_obs = 0
    opt_pids = []
    for pid in pids:
        X = np.array(rc.points[pid].coordinates, dtype=np.float64)
        if X[2] >= max_pt_z or not np.all(np.isfinite(X)):
            continue
        good = []
        for sid, o in tm.get_track_observations(pid).items():
            if sid not in rc.shots:
                continue
            s = rc.shots[sid]
            Xc = s.pose.transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = cam_locked.project(Xc)
            if math.hypot(pr[0] - o.point[0], pr[1] - o.point[1]) * scale < 5.0:
                good.append((sid, o.point))
        if len(good) >= 2:
            ba.add_point(pid, X, False)
            for sid, pt2d in good:
                ba.add_point_projection_observation(sid, pid, pt2d, 0.004)
            opt_pids.append(pid)
            n_pts += 1
            n_obs += len(good)

    ba.set_num_threads(threads)
    ba.set_max_num_iterations(max_iters)
    ba.set_linear_solver_type("SPARSE_SCHUR")
    ba.set_point_projection_loss_function("SoftLOneLoss", 1.0)
    t_b = time.time()
    ba.run()
    for sid, s in rc.shots.items():
        s.pose = ba.get_rig_instance_pose(s.rig_instance_id)
    for pid in opt_pids:
        rc.points[pid].coordinates = ba.get_point(pid).p
    n_sky = prune_sky_points(rc, max_pt_z)
    logger.info(
        "  [Frontier BA] shots=%d pts=%d obs=%d in %.1fs (pruned_sky=%d) | %s",
        len(rc.shots), n_pts, n_obs, time.time() - t_b, n_sky, ba.brief_report().strip(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opensfm-dir", default="/datasets/odm_input/opensfm")
    ap.add_argument(
        "--input-recon",
        default="",
        help="Optional input reconstruction JSON (defaults to reconstruction.selfcal.topo.json if present, else reconstruction.json)",
    )
    ap.add_argument("--gps-sd", type=float, default=1.5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    osfm_dir = os.path.abspath(args.opensfm_dir)
    data = dataset.DataSet(osfm_dir)
    tm = data.load_tracks_manager()
    tm_shots = set(tm.get_shot_ids())
    all_images = list(data.images())

    if args.input_recon:
        src_path = args.input_recon
    else:
        cand = os.path.join(osfm_dir, "reconstruction.selfcal.topo.json")
        src_path = cand if os.path.exists(cand) else os.path.join(osfm_dir, "reconstruction.json")
    with open(src_path, "r") as fp:
        r0 = io.reconstructions_from_json(json.load(fp))[0]

    cid = list(r0.cameras.keys())[0]
    cam1 = r0.cameras[cid]
    width, height = int(cam1.width), int(cam1.height)
    scale = float(max(width, height))

    cam_z_med = float(np.median([s.pose.get_origin()[2] for s in r0.shots.values()]))
    max_pt_z = cam_z_med - 10.0

    # 1. Site-agnostic outlier detection relative to the dominant reconstruction pose.
    # Absolute R[1,2] < -0.2 / R[2,2] < 0 assumes near-nadir mapping frames; oblique
    # Avatar flights (Eitan/Bislah) often have R[1,2] > 0 and R[2,2] > 0 while still
    # being consistently right-side-up. Flag only shots that deviate from the median.
    by_fl = defaultdict(list)
    R_map = {}
    for sid, s in r0.shots.items():
        fl = sid.split("_")[3] if len(sid.split("_")) > 3 else "F0"
        by_fl[fl].append(sid)
        R_map[sid] = s.pose.get_rotation_matrix()

    r12_med = float(np.median([R[1, 2] for R in R_map.values()]))
    r22_med = float(np.median([R[2, 2] for R in R_map.values()]))
    r12_lo = r12_med - 0.30
    r12_hi = r12_med + 0.30
    r22_lo = r22_med - 0.20
    r22_hi = r22_med + 0.20
    logger.info(
        "Dominant orientation: R[1,2]_med=%.3f in [%.3f, %.3f], R[2,2]_med=%.3f in [%.3f, %.3f] | cam_z_med=%.1fm",
        r12_med, r12_lo, r12_hi, r22_med, r22_lo, r22_hi, cam_z_med,
    )

    bad = set()
    for sid, R in R_map.items():
        r12 = float(R[1, 2])
        r22 = float(R[2, 2])
        if r12 < r12_lo or r12 > r12_hi or r22 < r22_lo or r22 > r22_hi:
            bad.add(sid)

    for fl, sids in by_fl.items():
        sids.sort()
        n = len(sids)
        fnums = [parse_flight_and_frame(s)[1] for s in sids]
        seq_bad = set()
        jumps = []
        for i, sid in enumerate(sids):
            if sid in bad:
                seq_bad.add(i)
            if i > 0:
                ang_axis = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(R_map[sids[i]][2], R_map[sids[i - 1]][2]))))))
                ang_so3 = rot_angle_deg(R_map[sids[i]], R_map[sids[i - 1]])
                dr22 = abs(float(R_map[sids[i]][2, 2]) - float(R_map[sids[i - 1]][2, 2]))
                dt = fnums[i] - fnums[i - 1] if (fnums[i] >= 0 and fnums[i - 1] >= 0) else 9999
                if ang_axis > 30.0:
                    seq_bad.add(i)
                    seq_bad.add(i - 1)
                if dt <= 40 and (ang_so3 > 25.0 or (ang_so3 > 16.0 and dr22 > 0.12)):
                    jumps.append(i)
                    logger.info(
                        "  [SO3 Jump] F%s %s -> %s (dt=%d): ang=%.1fdeg dR22=%.3f",
                        fl, sids[i - 1][-10:], sids[i][-10:], dt, ang_so3, dr22,
                    )
        # Bridge tilted plateaus between close SO(3) jumps (<=25 indices apart) + +/-2 dilation
        for k, j in enumerate(jumps):
            for d in range(-2, 3):
                if 0 <= j + d < n:
                    bad.add(sids[j + d])
            if k + 1 < len(jumps) and jumps[k + 1] - j <= 25:
                for idx in range(j, jumps[k + 1] + 1):
                    bad.add(sids[idx])
        for idx in list(seq_bad):
            for d in range(-5, 6):
                if 0 <= idx + d < n:
                    bad.add(sids[idx + d])

    if not bad:
        logger.info("No rolled/flipped or sequentially discontinuous shots detected across %d shots; no repair needed.", len(r0.shots))
        return

    # Build clean reconstruction `rc` with ONLY clean right-side-up shots
    rc = types.Reconstruction()
    rc.reference = r0.reference
    rc.add_camera(cam1)
    poses1 = {}
    shot_R_T = {}
    shot_C = {}
    for sid, s in r0.shots.items():
        if sid in bad:
            continue
        p = s.pose
        poses1[sid] = p
        shot_R_T[sid] = p.get_rotation_matrix().T
        shot_C[sid] = p.get_origin()
        ns = rc.create_shot(sid, cid, p)
        ns.metadata = s.metadata

    logger.info("Kept %d clean right-side-up shots; dropped %d rolled/discontinuous shots for fresh re-resection", len(rc.shots), len(bad))
    if not rc.shots:
        logger.warning(
            "Roll repair would drop all %d shots under relative orientation gates; keeping original reconstruction.",
            len(r0.shots),
        )
        return

    # 2. Re-triangulate ONLY ground points (< max_pt_z) across the clean right-side-up shots
    t2 = time.time()
    all_tracks = tm.get_track_ids()
    cos_min_ang = math.cos(math.radians(1.0))
    n_tri = 0
    for pid in all_tracks:
        obs_dict = tm.get_track_observations(pid)
        rays = []
        sids_pts = []
        for sid, o in obs_dict.items():
            if sid in poses1:
                b_cam = cam1.pixel_bearing(o.point)
                rays.append((shot_C[sid], shot_R_T[sid] @ b_cam))
                sids_pts.append((sid, o.point))
        if len(rays) < 2:
            continue
        X = triangulate_linear(rays)
        if X is None or not np.all(np.isfinite(X)) or X[2] >= max_pt_z:
            continue
        good = []
        dirs = []
        for sid, pt2d in sids_pts:
            Xc = poses1[sid].transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = cam1.project(Xc)
            if math.hypot(pr[0] - pt2d[0], pr[1] - pt2d[1]) * scale < 3.5:
                good.append((sid, pt2d))
                v = X - shot_C[sid]
                vn = np.linalg.norm(v)
                if vn > 1e-6:
                    dirs.append(v / vn)
        if len(good) < 2 or len(dirs) < 2:
            continue
        ok_ang = False
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                if float(np.dot(dirs[i], dirs[j])) < cos_min_ang:
                    ok_ang = True
                    break
            if ok_ang:
                break
        if not ok_ang:
            continue
        pt = rc.create_point(pid, X)
        obs0 = obs_dict[good[0][0]]
        pt.color = [int(c) for c in obs0.color]
        for sid, _ in good:
            rc.add_observation(sid, pid, obs_dict[sid])
        n_tri += 1
    logger.info("[Clean Triangulate] Triangulated %d ground 3D pts in %.1fs", n_tri, time.time() - t2)

    # 3. Re-resect remaining images, accepting only poses consistent with the clean-core medians.
    resect_thresh = float(data.config.get("resection_threshold", 0.004))
    resect_min = int(data.config.get("resection_min_inliers", 10))
    core_r12 = [shot_r12_r22(s)[0] for s in rc.shots.values()]
    core_r22 = [shot_r12_r22(s)[1] for s in rc.shots.values()]
    accept_r12_med = float(np.median(core_r12))
    accept_r22_med = float(np.median(core_r22))
    accept_r12_lo, accept_r12_hi = accept_r12_med - 0.35, accept_r12_med + 0.35
    accept_r22_lo, accept_r22_hi = accept_r22_med - 0.25, accept_r22_med + 0.25
    added_since_ba = 0
    rnd = 0
    while True:
        rnd += 1
        remaining = [im for im in all_images if im not in rc.shots and im in tm_shots]
        if not remaining:
            break
        scored = []
        for im in remaining:
            n_vis = sum(1 for tid in tm.get_shot_observations(im) if tid in rc.points)
            if n_vis >= resect_min:
                scored.append((n_vis, im))
        scored.sort(reverse=True)
        if not scored:
            break

        batch = scored[:args.batch_size]
        added_batch = []
        rej_flip = 0
        rej_roll = 0
        rej_gps = 0
        rej_cont = 0
        for n_vis, im in batch:
            ok, _, _ = osfm_rec.resect(data, tm, rc, im, resect_thresh, resect_min)
            if not ok:
                continue
            s = rc.shots[im]
            r12, r22 = shot_r12_r22(s)
            if r22 < accept_r22_lo or r22 > accept_r22_hi:
                rc.remove_shot(im)
                rej_flip += 1
                continue
            if r12 < accept_r12_lo or r12 > accept_r12_hi:
                rc.remove_shot(im)
                rej_roll += 1
                continue
            if shot_gps_err(s) > 25.0:
                rc.remove_shot(im)
                rej_gps += 1
                continue
            if violates_neighbor_continuity(rc, im, s.pose.get_rotation_matrix()):
                rc.remove_shot(im)
                rej_cont += 1
                continue
            added_batch.append(im)

        logger.info(
            "[Repair Round %d] tried=%d added=%d (rej_flip=%d rej_roll=%d rej_gps=%d rej_cont=%d) -> total=%d/%d shots",
            rnd, len(batch), len(added_batch), rej_flip, rej_roll, rej_gps, rej_cont, len(rc.shots), len(all_images),
        )
        if not added_batch:
            break

        osfm_rec.triangulate_shot_features(tm, rc, set(added_batch), data.config)
        prune_sky_points(rc, max_pt_z)
        added_since_ba += len(added_batch)

        if added_since_ba >= 120:
            fast_global_ba(rc, tm, cid, cam1, max_pt_z, gps_sd=args.gps_sd, threads=args.threads, seed=args.seed + rnd)
            added_since_ba = 0

    if added_since_ba > 0:
        fast_global_ba(rc, tm, cid, cam1, max_pt_z, gps_sd=args.gps_sd, threads=args.threads, seed=args.seed + 999)

    r12s = [shot_r12_r22(s)[0] for s in rc.shots.values()]
    r22s = [shot_r12_r22(s)[1] for s in rc.shots.values()]
    ges = [shot_gps_err(s) for s in rc.shots.values()]
    if not r12s:
        logger.warning("Repair produced an empty reconstruction; keeping original.")
        return
    logger.info(
        "[FINAL ORIENTATION-CONSISTENT RECON] shots=%d/%d pts=%d | "
        "R12 outliers vs med=%.3f: %d | R22 outliers vs med=%.3f: %d | "
        "R12=[%.3f,%.3f,%.3f] R22=[%.3f,%.3f,%.3f] | gps3D med=%.2fm p90=%.2fm max=%.2fm",
        len(rc.shots), len(all_images), len(rc.points),
        float(np.median(r12s)), sum(abs(x - float(np.median(r12s))) > 0.35 for x in r12s),
        float(np.median(r22s)), sum(abs(x - float(np.median(r22s))) > 0.25 for x in r22s),
        min(r12s), float(np.median(r12s)), max(r12s),
        min(r22s), float(np.median(r22s)), max(r22s),
        float(np.median(ges)), float(np.percentile(ges, 90)), max(ges),
    )

    init_topo = os.path.join(osfm_dir, "reconstruction.initial.topo.json")
    out_json = io.reconstructions_to_json([rc])
    with open(init_topo, "w") as fp:
        json.dump(out_json, fp)
    shutil.copy2(init_topo, os.path.join(osfm_dir, "reconstruction.json"))
    logger.info("Saved 0-flip 0-roll topocentric recon in %.1fs total.", time.time() - t0)


if __name__ == "__main__":
    main()
