#!/usr/bin/env python3
"""
Reusable, site-agnostic Two-Stage Full-Graph Self-Calibrated Brown Camera BA:
  Stage 1: Optimize Brown camera + all poses on up to 80k high-degree (>=6 obs) clean tracks
           via ITERATIVE_SCHUR, SoftLOneLoss(1.0), gps_sd=1.5m, camera prior SD
           (0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5, 0.5).
  Stage 2: Re-triangulate ALL tracks with converged Brown camera & poses, filter
           (depth > 1.0 m, reproj < 3.5 px, max_ray_angle >= 1.0 deg), and run full-graph
           SPARSE_SCHUR BA on ALL clean points + poses (camera locked to Stage-1 converged Brown K,
           gps_sd_s2 = gps_sd / sqrt(n_s2_obs / n_s1_obs)).
  Final:   Filter (depth > 1.0 m, reproj < 3.0 px, max_ray_angle >= 1.0 deg, >= 2 obs),
           save topocentric reconstruction to `reconstruction.selfcal.topo.json` and copy to
           `reconstruction.json`, and update `camera_models.json`, `camera_models_overrides.json`,
           `cameras.selfcal.json`, and `cameras.json`.

Runs inside `opendronemap/odm:3.6.1-gpu`.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
from opensfm import dataset, io, pybundle, types


def triangulate_linear(rays_origins):
    """Linear least-squares midpoint triangulation of (C_i, d_i) rays."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for C, d in rays_origins:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    if np.linalg.cond(A) > 1e7:
        return None
    return np.linalg.solve(A, b)


def cam_summary_str(cam, width: int, height: int) -> str:
    scale = float(max(width, height))
    cx0 = (width - 1.0) * 0.5
    cy0 = (height - 1.0) * 0.5
    fx = cam.focal * scale
    fy = cam.focal * cam.aspect_ratio * scale
    cx = cam.principal_point[0] * scale + cx0
    cy = cam.principal_point[1] * scale + cy0
    return (
        f"fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} "
        f"k1={cam.k1:.6f} k2={cam.k2:.6f} k3={cam.k3:.6f} p1={cam.p1:.6f} p2={cam.p2:.6f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opensfm-dir", default="/datasets/odm_input/opensfm")
    ap.add_argument("--input-recon", default="", help="Defaults to <opensfm-dir>/reconstruction.initial.topo.json or reconstruction.json")
    ap.add_argument("--width", type=int, default=0, help="0 = auto from camera")
    ap.add_argument("--height", type=int, default=0, help="0 = auto from camera")
    ap.add_argument("--gps-sd", type=float, default=1.5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-stage1-tracks", type=int, default=80000)
    ap.add_argument("--min-stage1-obs", type=int, default=6)
    ap.add_argument("--stage1-max-iters", type=int, default=80)
    ap.add_argument("--stage2-max-iters", type=int, default=25)
    ap.add_argument("--cameras-selfcal-out", default="/datasets/odm_input/cameras.selfcal.json")
    ap.add_argument("--cameras-main-out", default="/datasets/odm_input/cameras.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    osfm_dir = os.path.abspath(args.opensfm_dir)
    data = dataset.DataSet(osfm_dir)
    tm = data.load_tracks_manager()

    # Preserve initial topocentric incremental reconstruction for idempotency.
    # Prefer reconstruction.json when it has more shots than a stale initial.topo backup
    # (e.g. after re-running reconstruct without deleting the backup).
    init_topo_backup = os.path.join(osfm_dir, "reconstruction.initial.topo.json")
    recon_json = os.path.join(osfm_dir, "reconstruction.json")
    if args.input_recon:
        src_topo = args.input_recon
    elif os.path.exists(init_topo_backup) and os.path.exists(recon_json):
        with open(init_topo_backup) as fp:
            backup_shots = max((len(r.get("shots", {})) for r in json.load(fp)), default=0)
        with open(recon_json) as fp:
            current_shots = max((len(r.get("shots", {})) for r in json.load(fp)), default=0)
        if current_shots > backup_shots:
            src_topo = recon_json
            shutil.copy2(src_topo, init_topo_backup)
            print(f"Refreshed initial topocentric recon from reconstruction.json ({current_shots} > {backup_shots} shots)")
        else:
            src_topo = init_topo_backup
    elif os.path.exists(init_topo_backup):
        src_topo = init_topo_backup
    else:
        src_topo = recon_json
        shutil.copy2(src_topo, init_topo_backup)
        print(f"Backed up initial topocentric recon -> {init_topo_backup}")

    with open(src_topo, "r") as fp:
        recons = io.reconstructions_from_json(json.load(fp))
    if not recons:
        raise RuntimeError(f"No reconstructions in {src_topo}")
    # Select largest component (OpenSfM sorts largest first, but enforce explicitly)
    recons.sort(key=lambda r: len(r.shots), reverse=True)
    r0 = recons[0]
    if len(recons) > 1:
        print(f"WARNING: {len(recons)} sub-reconstructions found; sizes={[len(r.shots) for r in recons]}. Optimizing main component ({len(r0.shots)} shots).")

    cid = list(r0.cameras.keys())[0]
    cam0 = r0.cameras[cid]
    width = args.width if args.width > 0 else int(cam0.width)
    height = args.height if args.height > 0 else int(cam0.height)
    scale = float(max(width, height))

    print(f"Loaded {src_topo}: {len(r0.shots)} shots, {len(r0.points):,} pts in {time.time() - t0:.1f}s")
    print(f"Initial lab cam ({width}x{height}): {cam_summary_str(cam0, width, height)}")

    # =========================================================================
    # STAGE 1: Self-calibrate Brown camera + all poses on <=80k high-degree tracks
    # =========================================================================
    rng = np.random.default_rng(args.seed)
    pids_hi = [pid for pid in r0.points if len(tm.get_track_observations(pid)) >= args.min_stage1_obs]
    if len(pids_hi) > args.max_stage1_tracks:
        pids_hi = list(rng.choice(pids_hi, size=args.max_stage1_tracks, replace=False))
    print(f"\n[Stage 1] Filtering clean inliers on {len(pids_hi):,} tracks (>={args.min_stage1_obs} obs)...")

    s1_obs = {}
    n_s1_obs = 0
    for pid in pids_hi:
        X = np.array(r0.points[pid].coordinates, dtype=np.float64)
        good = []
        for sid, o in tm.get_track_observations(pid).items():
            if sid not in r0.shots:
                continue
            shot = r0.shots[sid]
            Xc = shot.pose.transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = shot.camera.project(Xc)
            if math.hypot(pr[0] - o.point[0], pr[1] - o.point[1]) * scale < 5.0:
                good.append((sid, o.point))
        if len(good) >= 3:
            s1_obs[pid] = good
            n_s1_obs += len(good)
    print(f"[Stage 1] Graph: {len(r0.shots)} shots, {len(s1_obs):,} pts, {n_s1_obs:,} obs")

    ba1 = pybundle.BundleAdjuster()
    ba1.add_camera(cid, cam0, cam0, False)  # OPTIMIZE CAMERA
    added_rc = set()
    for sid, shot in r0.shots.items():
        if shot.rig_camera_id not in added_rc:
            ba1.add_rig_camera(shot.rig_camera_id, shot.rig_camera.pose, shot.rig_camera.pose, True)
            added_rc.add(shot.rig_camera_id)
        ba1.add_rig_instance(shot.rig_instance_id, shot.pose, {sid: cid}, {sid: shot.rig_camera_id}, False)
        if shot.metadata.gps_position.has_value:
            gps = shot.metadata.gps_position.value
            ba1.add_rig_instance_position_prior(shot.rig_instance_id, gps, [args.gps_sd, args.gps_sd, args.gps_sd], "gps")
    for pid, good in s1_obs.items():
        ba1.add_point(pid, r0.points[pid].coordinates, False)
        for sid, pt2d in good:
            ba1.add_point_projection_observation(sid, pid, pt2d, 0.004)

    ba1.set_num_threads(args.threads)
    ba1.set_max_num_iterations(args.stage1_max_iters)
    ba1.set_linear_solver_type("ITERATIVE_SCHUR")
    ba1.set_point_projection_loss_function("SoftLOneLoss", 1.0)
    ba1.set_internal_parameters_prior_sd(0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5, 0.5)

    t1 = time.time()
    ba1.run()
    rep1 = ba1.brief_report().strip()
    print(f"[Stage 1] BA done in {time.time() - t1:.1f}s!")
    print(" ", rep1)

    cam1 = ba1.get_camera(cid)
    print(f"[Stage 1] Converged Brown cam: {cam_summary_str(cam1, width, height)}")

    # Extract updated shot poses from Stage 1
    poses1 = {}
    shot_R_T = {}
    shot_C = {}
    for sid, shot in r0.shots.items():
        p = ba1.get_rig_instance_pose(shot.rig_instance_id)
        poses1[sid] = p
        shot_R_T[sid] = p.get_rotation_matrix().T
        shot_C[sid] = p.get_origin()

    # =========================================================================
    # STAGE 2: Re-triangulate ALL tracks with converged Brown camera & poses,
    #          filter clean inliers, and run full-graph SPARSE_SCHUR BA!
    # =========================================================================
    print(f"\n[Stage 2] Re-triangulating all {len(r0.points):,} tracks with converged Brown cam...")
    t2 = time.time()
    s2_pts = {}
    s2_obs = {}
    n_s2_obs = 0
    cos_min_ang = math.cos(math.radians(1.0))  # 1.0 deg min ray angle

    for pid in r0.points:
        obs_dict = tm.get_track_observations(pid)
        rays = []
        sids_pts = []
        for sid, o in obs_dict.items():
            if sid not in poses1:
                continue
            b_cam = cam1.pixel_bearing(o.point)
            d = shot_R_T[sid] @ b_cam
            rays.append((shot_C[sid], d))
            sids_pts.append((sid, o.point))
        if len(rays) < 2:
            continue
        X = triangulate_linear(rays)
        if X is None or not np.all(np.isfinite(X)):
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
        s2_pts[pid] = X
        s2_obs[pid] = good
        n_s2_obs += len(good)

    print(f"[Stage 2] Re-triangulated {len(s2_pts):,} clean 3D pts ({n_s2_obs:,} obs) in {time.time() - t2:.1f}s")

    # Scale gps_sd by 1/sqrt(n_s2_obs / n_s1_obs) so visual-to-GPS weight matches Stage 1
    gps_sd_s2 = args.gps_sd / math.sqrt(max(1.0, n_s2_obs / max(1, n_s1_obs)))
    print(f"[Stage 2] Running full-graph SPARSE_SCHUR BA (gps_sd={gps_sd_s2:.3f}m, matched weight to Stage 1)...")
    ba2 = pybundle.BundleAdjuster()
    ba2.add_camera(cid, cam1, cam1, True)  # Camera locked to Stage-1 converged Brown K
    added_rc = set()
    for sid, shot in r0.shots.items():
        if shot.rig_camera_id not in added_rc:
            ba2.add_rig_camera(shot.rig_camera_id, shot.rig_camera.pose, shot.rig_camera.pose, True)
            added_rc.add(shot.rig_camera_id)
        ba2.add_rig_instance(shot.rig_instance_id, poses1[sid], {sid: cid}, {sid: shot.rig_camera_id}, False)
        if shot.metadata.gps_position.has_value:
            gps = shot.metadata.gps_position.value
            ba2.add_rig_instance_position_prior(shot.rig_instance_id, gps, [gps_sd_s2, gps_sd_s2, gps_sd_s2], "gps")
    for pid, X in s2_pts.items():
        ba2.add_point(pid, X, False)
        for sid, pt2d in s2_obs[pid]:
            ba2.add_point_projection_observation(sid, pid, pt2d, 0.004)

    ba2.set_num_threads(args.threads)
    ba2.set_max_num_iterations(args.stage2_max_iters)
    ba2.set_linear_solver_type("SPARSE_SCHUR")
    ba2.set_point_projection_loss_function("SoftLOneLoss", 1.0)
    t3 = time.time()
    ba2.run()
    rep2 = ba2.brief_report().strip()
    print(f"[Stage 2] Full BA done in {time.time() - t3:.1f}s!")
    print(" ", rep2)

    # Final clean topocentric reconstruction (< 3.0 px & >= 1.0 deg ray angle)
    r_out = types.Reconstruction()
    r_out.reference = r0.reference
    r_out.add_camera(cam1)
    for rcid, rc in r0.rig_cameras.items():
        r_out.add_rig_camera(rc)
    for sid, shot in r0.shots.items():
        pose_f = ba2.get_rig_instance_pose(shot.rig_instance_id)
        s_new = r_out.create_shot(sid, cid, pose_f)
        s_new.metadata = shot.metadata
        s_new.metadata.gps_accuracy.value = args.gps_sd

    kept_pts = 0
    reerrs = []
    for pid in s2_pts:
        X = np.array(ba2.get_point(pid).p, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            continue
        good_n = 0
        dirs = []
        pt_errs = []
        for sid, pt2d in s2_obs[pid]:
            pose_f = r_out.shots[sid].pose
            Xc = pose_f.transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = cam1.project(Xc)
            e = math.hypot(pr[0] - pt2d[0], pr[1] - pt2d[1]) * scale
            if e < 3.0:
                good_n += 1
                pt_errs.append(e)
                v = X - pose_f.get_origin()
                vn = np.linalg.norm(v)
                if vn > 1e-6:
                    dirs.append(v / vn)
        if good_n < 2 or len(dirs) < 2:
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
        pt_obj = r_out.create_point(pid, X)
        pt_obj.color = r0.points[pid].color
        kept_pts += 1
        if kept_pts <= 150000:
            reerrs.extend(pt_errs)

    reerrs = np.array(reerrs, dtype=np.float64)
    print(
        f"\n[Final Clean Topocentric Recon] {len(r_out.shots)} shots, {kept_pts:,} pts | "
        f"reproj med={np.median(reerrs):.3f}px p90={np.percentile(reerrs, 90):.3f}px"
    )

    topo_path = os.path.join(osfm_dir, "reconstruction.selfcal.topo.json")
    with open(topo_path, "w") as fp:
        json.dump(io.reconstructions_to_json([r_out]), fp)
    shutil.copy2(topo_path, os.path.join(osfm_dir, "reconstruction.json"))
    print(f"Wrote {topo_path} and copied to opensfm/reconstruction.json")

    cam_dict = {
        cid: {
            "projection_type": "brown",
            "width": width,
            "height": height,
            "focal_x": float(cam1.focal),
            "focal_y": float(cam1.focal * cam1.aspect_ratio),
            "c_x": float(cam1.principal_point[0]),
            "c_y": float(cam1.principal_point[1]),
            "k1": float(cam1.k1),
            "k2": float(cam1.k2),
            "p1": float(cam1.p1),
            "p2": float(cam1.p2),
            "k3": float(cam1.k3),
        }
    }
    cam_dict_prior = {
        cid: {
            **cam_dict[cid],
            "focal_x_prior": float(cam1.focal),
            "focal_y_prior": float(cam1.focal * cam1.aspect_ratio),
            "c_x_prior": float(cam1.principal_point[0]),
            "c_y_prior": float(cam1.principal_point[1]),
            "k1_prior": float(cam1.k1),
            "k2_prior": float(cam1.k2),
            "p1_prior": float(cam1.p1),
            "p2_prior": float(cam1.p2),
            "k3_prior": float(cam1.k3),
        }
    }
    targets = [
        (os.path.join(osfm_dir, "camera_models.json"), cam_dict_prior),
        (os.path.join(osfm_dir, "camera_models_overrides.json"), cam_dict_prior),
        (args.cameras_selfcal_out, cam_dict),
        (args.cameras_main_out, cam_dict),
    ]
    for p, d in targets:
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        with open(p, "w") as fp:
            json.dump(d, fp, indent=2)

    meta_out = os.path.join(osfm_dir, "selfcal_ba_summary.json")
    with open(meta_out, "w") as fp:
        json.dump(
            {
                "shots": len(r_out.shots),
                "initial_points": len(r0.points),
                "stage1_points": len(s1_obs),
                "stage1_obs": n_s1_obs,
                "stage1_report": rep1,
                "stage2_points_input": len(s2_pts),
                "stage2_obs": n_s2_obs,
                "stage2_report": rep2,
                "final_points": kept_pts,
                "gps_sd_stage1_m": args.gps_sd,
                "gps_sd_stage2_m": round(gps_sd_s2, 4),
                "reproj_sample_med_px": round(float(np.median(reerrs)), 4),
                "reproj_sample_p90_px": round(float(np.percentile(reerrs, 90)), 4),
                "converged_camera": cam_dict[cid],
                "elapsed_sec": round(time.time() - t0, 2),
            },
            fp,
            indent=2,
        )
    print(f"Updated camera models & wrote summary to {meta_out}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
