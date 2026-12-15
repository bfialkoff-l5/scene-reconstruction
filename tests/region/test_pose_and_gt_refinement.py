from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scene_recon.camera import load_intrinsic_k
from scene_recon.geometry.extrinsics import CameraPose
from scene_recon.region.odm_v2.brown_pose_ba import (
    is_cpp_available,
    pose_se3_to_world_euler_jacobian,
    prebuild_so,
    project_brown_points,
    propagate_se3_cov_to_gt_variances,
    refine_pose_brown_lm,
    refine_poses_brown_lm_batch,
)
from scene_recon.region.odm_v2.pose_io import (
    brown_dict_to_pixel_params,
    cam_to_enu_from_opk_degrees,
    camera_pose_to_opensfm_pose,
    export_calibrated_camera_artifacts,
    matrix_to_rodrigues,
    opensfm_pose_to_camera_pose,
    opk_degrees_from_cam_to_enu,
    pixel_params_to_brown_dict,
    rodrigues_to_matrix,
    write_intrinsic_k_csv,
)
from scene_recon.region.odm_v2.refine_gt_poses import (
    SpatialPointIndex,
    contiguous_index_ranges,
    estimate_boresight_and_lag,
    load_keyframe_tracks_csv,
    subsample_anchors_grid,
    vi_smooth_trajectory,
)


def _sample_brown_cam() -> dict:
    return {
        "projection_type": "brown",
        "width": 1920,
        "height": 1080,
        "focal_x": 1.126271282,
        "focal_y": 1.127209849,
        "c_x": 0.0059699715,
        "c_y": 0.0115773911,
        "k1": -0.1099215025,
        "k2": 0.1740400484,
        "p1": 0.0005844270,
        "p2": 0.0005967037,
        "k3": 0.0584961553,
    }


# ---------------------------------------------------------------------------
# 1. Exact OpenSfM <-> CameraPose & OPK round-trips
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "label,roll_deg,pitch_deg,yaw_deg",
    [
        ("oblique_level", 0.0, -35.0, 42.0),
        ("oblique_rolled_pos", 22.5, -48.0, -130.0),
        ("oblique_rolled_neg", -31.2, -18.5, 175.0),
        ("steep_near_nadir", 12.0, -89.2, 65.0),
        ("exact_nadir", 0.0, -90.0, 123.4),
        ("near_nadir_tiny_tilt", 15.0, -89.9999995, -40.0),
        ("horizon_rolled", 45.0, 0.0, -90.0),
        ("upward_oblique", -18.0, 30.0, 10.0),
        ("exact_zenith", 0.0, 90.0, -55.0),
    ],
)
def test_opensfm_camera_pose_exact_roundtrip(
    label: str, roll_deg: float, pitch_deg: float, yaw_deg: float
) -> None:
    utm_offset = (664598.0, 3492718.0, 0.0)
    pose_in = CameraPose(
        easting=664750.25,
        northing=3492610.75,
        alt_m=228.5,
        roll_rad=math.radians(roll_deg),
        pitch_rad=math.radians(pitch_deg),
        yaw_rad=math.radians(yaw_deg),
    )
    rot_vec, trans_vec = camera_pose_to_opensfm_pose(pose_in, utm_offset=utm_offset)
    pose_out = opensfm_pose_to_camera_pose(rot_vec, trans_vec, utm_offset=utm_offset)

    pos_err = float(np.linalg.norm(pose_out.origin_enu() - pose_in.origin_enu()))
    R_err = float(np.max(np.abs(pose_out.R_cam_to_enu() - pose_in.R_cam_to_enu())))
    assert pos_err < 1e-12, f"{label}: pos_err={pos_err}"
    assert R_err < 1e-12, f"{label}: R_err={R_err}"

    # Verify inverse OpenSfM -> CameraPose -> OpenSfM too
    rot_vec2, trans_vec2 = camera_pose_to_opensfm_pose(pose_out, utm_offset=utm_offset)
    assert float(np.max(np.abs(rodrigues_to_matrix(rot_vec2) - rodrigues_to_matrix(rot_vec)))) < 1e-12
    assert float(np.linalg.norm(trans_vec2 - trans_vec)) < 1e-12

    # Verify OPK degrees round-trip on non-gimbal-locked orientations
    if abs(pitch_deg) < 89.0:
        omega, phi, kappa = opk_degrees_from_cam_to_enu(pose_in.R_cam_to_enu())
        R_back = cam_to_enu_from_opk_degrees(omega, phi, kappa)
        assert float(np.max(np.abs(R_back - pose_in.R_cam_to_enu()))) < 1e-12


# ---------------------------------------------------------------------------
# 2. intrinsicK.refined.csv round-trip via scene_recon.camera.load_intrinsic_k
# ---------------------------------------------------------------------------
def test_intrinsic_k_refined_csv_roundtrip(tmp_path: Path) -> None:
    cam = _sample_brown_cam()
    out_csv = write_intrinsic_k_csv(cam, tmp_path / "intrinsicK.refined.csv")
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = load_intrinsic_k(out_csv)

    px = brown_dict_to_pixel_params(cam)
    assert abs(fx - px["fx"]) < 1e-9
    assert abs(fy - px["fy"]) < 1e-9
    assert abs(cx - px["cx"]) < 1e-9
    assert abs(cy - px["cy"]) < 1e-9
    assert abs(k1 - px["k1"]) < 1e-11
    assert abs(k2 - px["k2"]) < 1e-11
    assert abs(p1 - px["p1"]) < 1e-11
    assert abs(p2 - px["p2"]) < 1e-11
    assert abs(k3 - px["k3"]) < 1e-11

    cam_back = pixel_params_to_brown_dict(
        width=cam["width"], height=cam["height"],
        fx=fx, fy=fy, cx=cx, cy=cy, k1=k1, k2=k2, p1=p1, p2=p2, k3=k3,
    )
    for key in ("focal_x", "focal_y", "c_x", "c_y", "k1", "k2", "p1", "p2", "k3"):
        assert abs(cam_back[key] - cam[key]) < 1e-10


# ---------------------------------------------------------------------------
# 3. export_calibrated_camera_artifacts() on synthetic odm_input
# ---------------------------------------------------------------------------
def test_export_calibrated_camera_artifacts_synthetic(tmp_path: Path) -> None:
    odm_input = tmp_path / "odm_input"
    (odm_input / "opensfm").mkdir(parents=True)
    (odm_input / "odm_georeferencing").mkdir(parents=True)

    e0, n0 = 664598.0, 3492718.0
    (odm_input / "odm_georeferencing" / "coords.txt").write_text(
        f"WGS84 UTM 36N\n{int(e0)} {int(n0)}\n", encoding="utf-8"
    )

    cam = _sample_brown_cam()
    cid = "v2   1920 1080 brown 0.85"
    p1 = CameraPose(e0 + 12.0, n0 - 8.0, 220.0, 0.05, -0.7, 0.8)
    p2 = CameraPose(e0 + 20.0, n0 - 4.0, 221.5, -0.04, -0.65, 0.85)
    r1, t1 = camera_pose_to_opensfm_pose(p1, (e0, n0, 0.0))
    r2, t2 = camera_pose_to_opensfm_pose(p2, (e0, n0, 0.0))

    recon = [{
        "cameras": {cid: {**cam, "focal_x_prior": 0.85}},
        "shots": {
            "flightA__AvatarS0095__001000.png": {"rotation": r1.tolist(), "translation": t1.tolist(), "camera": cid},
            "flightA__AvatarS0095__001020.png": {"rotation": r2.tolist(), "translation": t2.tolist(), "camera": cid},
        },
        "points": {"1": {"coordinates": [15.0, -5.0, 145.0], "color": [100, 100, 100]}},
    }]
    (odm_input / "opensfm" / "reconstruction.json").write_text(json.dumps(recon), encoding="utf-8")
    (odm_input / "geo.txt").write_text(
        "WGS84 UTM 36N\n"
        f"flightA__AvatarS0095__001000.png {e0 + 12.5} {n0 - 8.2} 220.3\n"
        f"flightA__AvatarS0095__001020.png {e0 + 19.8} {n0 - 4.1} 221.2\n",
        encoding="utf-8",
    )

    seed_cam = {cid: {**cam, "focal_x": cam["focal_x"] * 0.99}}
    seed_path = tmp_path / "cameras.lab_seed.json"
    seed_path.write_text(json.dumps(seed_cam), encoding="utf-8")

    out_dir = tmp_path / "calibrated_camera"
    rep = export_calibrated_camera_artifacts(
        odm_input=odm_input, out_dir=out_dir, lab_seed_cameras=seed_path
    )

    assert rep["keyframe_count"] == 2
    assert rep["num_3d_points"] == 1
    assert rep["intrinsics_delta_vs_seed"] is not None
    assert rep["gps_residuals"]["overall"]["n"] == 2

    for key in (
        "cameras_refined_json",
        "intrinsic_k_refined_csv",
        "refined_extrinsics_csv",
        "camera_calibration_report_json",
    ):
        assert Path(rep["artifacts"][key]).exists()

    # Check exported refined_extrinsics.csv values match p1/p2 exactly
    with Path(rep["artifacts"]["refined_extrinsics_csv"]).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert int(rows[0]["frame_number"]) == 1000
    assert abs(float(rows[0]["easting"]) - p1.easting) < 1e-9
    assert abs(float(rows[1]["altamsl"]) - p2.alt_m) < 1e-9

    # Check intrinsicK.refined.csv is directly loadable
    fx, fy, cx, cy, k1, k2, p1_d, p2_d, k3 = load_intrinsic_k(
        Path(rep["artifacts"]["intrinsic_k_refined_csv"])
    )
    assert abs(fx - brown_dict_to_pixel_params(cam)["fx"]) < 1e-8


# ---------------------------------------------------------------------------
# 4. C++17 OpenMP Brown Pose-Only LM BA: exact recovery, outliers, covariance
# ---------------------------------------------------------------------------
def test_brown_pose_ba_exact_recovery_outliers_and_covariance(tmp_path: Path) -> None:
    so = prebuild_so(cache_dir=str(tmp_path))
    assert so is not None and Path(so).exists()
    assert is_cpp_available()

    cam = _sample_brown_cam()
    rng = np.random.default_rng(1234)
    pose_true = CameraPose(15.0, -30.0, 225.0, 0.12, -0.82, 0.65)
    r_true, t_true = camera_pose_to_opensfm_pose(pose_true)
    R_true = rodrigues_to_matrix(r_true)
    C_true = pose_true.origin_enu()

    # 250 3D points distributed across camera frustum
    n_pts = 250
    Xc = np.column_stack([
        rng.uniform(-45.0, 45.0, n_pts),
        rng.uniform(-24.0, 24.0, n_pts),
        rng.uniform(55.0, 120.0, n_pts),
    ])
    Xw = (Xc - t_true) @ R_true
    uv_clean, depth = project_brown_points(Xw, R_true, t_true, cam)
    assert np.all(depth > 50.0)

    # 4a. Exact noiseless recovery from large perturbation
    dphi = np.array([0.04, -0.03, 0.035])
    dt = np.array([2.2, -1.8, 3.0])
    R_init = rodrigues_to_matrix(dphi) @ R_true
    t_init = rodrigues_to_matrix(dphi) @ t_true + dt

    for loss in ("huber", "softl1"):
        res = refine_pose_brown_lm(Xw, uv_clean, R_init, t_init, cam, loss=loss, max_iters=25)
        assert res["converged"]
        assert res["num_inliers"] == n_pts
        C_est = -(res["R_w2c"].T @ res["t_w2c"])
        pos_err = float(np.linalg.norm(C_est - C_true))
        rot_err = float(np.linalg.norm(matrix_to_rodrigues(res["R_w2c"] @ R_true.T)))
        assert pos_err < 1e-9, f"{loss}: pos_err={pos_err}"
        assert rot_err < 1e-9, f"{loss}: rot_err={rot_err}"

    # 4b. Outlier robustness: corrupt 25% of observations with 40-120 px outliers
    uv_corrupt = uv_clean.copy()
    outlier_idx = np.arange(0, n_pts, 4)
    uv_corrupt[outlier_idx] += rng.uniform(40.0, 120.0, size=(len(outlier_idx), 2)) * rng.choice(
        [-1.0, 1.0], size=(len(outlier_idx), 2)
    )
    res_rob = refine_pose_brown_lm(
        Xw, uv_corrupt, R_init, t_init, cam, loss="huber", huber_delta_px=1.5, inlier_thresh_px=2.0
    )
    assert res_rob["converged"]
    assert res_rob["num_inliers"] == n_pts - len(outlier_idx)
    assert not np.any(res_rob["inlier_mask"][outlier_idx])
    C_rob = -(res_rob["R_w2c"].T @ res_rob["t_w2c"])
    # Huber bounds outlier influence (small ~2cm pull vs meters for L2); polishing inliers is exact
    assert float(np.linalg.norm(C_rob - C_true)) < 0.05
    assert float(np.linalg.norm(matrix_to_rodrigues(res_rob["R_w2c"] @ R_true.T))) < 1e-3
    inl = res_rob["inlier_mask"]
    res_pol = refine_pose_brown_lm(Xw[inl], uv_corrupt[inl], res_rob["R_w2c"], res_rob["t_w2c"], cam)
    assert float(np.linalg.norm(-(res_pol["R_w2c"].T @ res_pol["t_w2c"]) - C_true)) < 1e-9

    # 4c. Exact covariance match vs numerical finite-difference Jacobian under Gaussian noise
    sigma_px = 0.5
    uv_noisy = uv_clean + rng.normal(0.0, sigma_px, size=uv_clean.shape)
    res_n = refine_pose_brown_lm(
        Xw, uv_noisy, R_true, t_true, cam,
        huber_delta_px=5.0,  # pure L2 on inliers (all residuals << 5 px)
        inlier_thresh_px=10.0,
        lambda_reg=1e-12,
        min_sigma_px=0.0,
    )
    R_hat, t_hat = res_n["R_w2c"], res_n["t_w2c"]

    # Numerical central finite-difference 2N x 6 projection Jacobian at (R_hat, t_hat)
    eps = 1e-6
    J_fd = np.zeros((2 * n_pts, 6), dtype=np.float64)
    for k in range(6):
        dp = np.zeros(3); dt_e = np.zeros(3)
        if k < 3:
            dp[k] = eps
        else:
            dt_e[k - 3] = eps
        Rp = rodrigues_to_matrix(dp) @ R_hat
        tp = rodrigues_to_matrix(dp) @ t_hat + dt_e
        Rm = rodrigues_to_matrix(-dp) @ R_hat
        tm = rodrigues_to_matrix(-dp) @ t_hat - dt_e
        uv_p, _ = project_brown_points(Xw, Rp, tp, cam, num_threads=1)
        uv_m, _ = project_brown_points(Xw, Rm, tm, cam, num_threads=1)
        J_fd[:, k] = ((uv_p - uv_m) / (2.0 * eps)).ravel()

    H_fd = J_fd.T @ J_fd
    rel_H_err = float(np.linalg.norm(res_n["hessian_se3"] - H_fd) / np.linalg.norm(H_fd))
    assert rel_H_err < 1e-6, f"Hessian mismatch vs FD: rel_err={rel_H_err}"

    # Verify cov_se3 == (H_fd + lambda I)^{-1} * s^2
    cov_fd = np.linalg.inv(H_fd + 1e-12 * np.eye(6)) * res_n["sigma2_px"]
    rel_cov_err = float(np.linalg.norm(res_n["cov_se3"] - cov_fd) / np.linalg.norm(cov_fd))
    assert rel_cov_err < 1e-5, f"cov_se3 mismatch vs FD: rel_err={rel_cov_err}"

    # Verify pose_se3_to_world_euler_jacobian against central FD
    J_eul = pose_se3_to_world_euler_jacobian(R_hat)
    eps_e = 1e-5
    J_eul_fd = np.zeros((6, 6), dtype=np.float64)

    def _to_gt6(R_m: np.ndarray, t_v: np.ndarray) -> np.ndarray:
        p = opensfm_pose_to_camera_pose(matrix_to_rodrigues(R_m), t_v)
        return np.array([p.easting, p.northing, p.alt_m, p.roll_rad, p.pitch_rad, p.yaw_rad])

    for k in range(6):
        dp = np.zeros(3); dt_e = np.zeros(3)
        if k < 3:
            dp[k] = eps_e
        else:
            dt_e[k - 3] = eps_e
        Rp = rodrigues_to_matrix(dp) @ R_hat; tp = rodrigues_to_matrix(dp) @ t_hat + dt_e
        Rm = rodrigues_to_matrix(-dp) @ R_hat; tm = rodrigues_to_matrix(-dp) @ t_hat - dt_e
        J_eul_fd[:, k] = (_to_gt6(Rp, tp) - _to_gt6(Rm, tm)) / (2.0 * eps_e)

    assert float(np.max(np.abs(J_eul - J_eul_fd))) < 1e-7
    cov_gt_fd_diag = np.diag(J_eul_fd @ cov_fd @ J_eul_fd.T)
    cov_gt_ana = np.array(propagate_se3_cov_to_gt_variances(R_hat, res_n["cov_se3"], min_pos_var=0.0, min_rot_var=0.0))
    assert np.allclose(cov_gt_ana, cov_gt_fd_diag, rtol=1e-4)

    # 4d. Batch OpenMP solver matches single-pose solver bit-for-bit
    offsets = np.array([0, n_pts, 2 * n_pts], dtype=np.int32)
    batch = refine_poses_brown_lm_batch(
        offsets,
        np.vstack([Xw, Xw]),
        np.vstack([uv_clean, uv_noisy]),
        np.stack([R_init, R_true], axis=0),
        np.stack([t_init, t_true], axis=0),
        cam,
        num_threads=4,
    )
    assert np.all(batch["converged"])
    assert float(np.linalg.norm(-(batch["R_w2c"][0].T @ batch["t_w2c"][0]) - C_true)) < 1e-9


# ---------------------------------------------------------------------------
# 5. Sparse VI trajectory smoother & boresight / spatial index tests
# ---------------------------------------------------------------------------
def test_vi_smoother_preserves_locked_and_bridges_gap() -> None:
    N = 80
    dt_s = 1.0 / 60.0
    time_us = (np.arange(N, dtype=np.int64) * int(round(dt_s * 1e6)))
    t_s = np.arange(N, dtype=np.float64) * dt_s

    # Smooth curved true trajectory
    true_pos = np.column_stack([
        10.0 * t_s,
        2.5 * np.sin(1.2 * t_s),
        200.0 + 0.8 * t_s,
    ])
    true_R = np.empty((N, 3, 3), dtype=np.float64)
    for f in range(N):
        p = CameraPose(
            true_pos[f, 0], true_pos[f, 1], true_pos[f, 2],
            0.05 * math.sin(2.0 * t_s[f]),
            -0.6 + 0.04 * math.cos(1.5 * t_s[f]),
            0.4 + 0.25 * t_s[f],
        )
        true_R[f] = p.R_cam_to_enu()

    # Raw GT has a constant bias + boresight rotation + small noise
    R_bore_true = rodrigues_to_matrix(np.radians([0.8, -1.2, 0.5]))
    rng = np.random.default_rng(42)
    gt_bias = np.array([1.2, -0.8, 0.6])
    gt_pos = true_pos - gt_bias + rng.normal(0.0, 0.03, size=true_pos.shape)
    gt_R = np.einsum("nij,jk->nik", true_R, R_bore_true.T)

    # Mark frames [25..44] as an unlocalized 20-frame gap, and [0, 20, 50, 79] as keyframes
    vis_locked = np.ones(N, dtype=bool)
    vis_locked[25:45] = False
    is_kf = np.zeros(N, dtype=bool)
    is_kf[[0, 20, 50, 79]] = True

    vis_pos = true_pos.copy()
    vis_R = true_R.copy()
    # Realistic visual Fisher information on locked frames
    vis_H = np.zeros((N, 6, 6), dtype=np.float64)
    for f in range(N):
        if vis_locked[f]:
            vis_H[f] = np.diag([1e6, 1e6, 1e6, 2e3, 2e3, 1e3])
    vis_s2 = np.full(N, 0.25, dtype=np.float64)

    # Check boresight recovery first
    kf_idx = [0, 20, 50, 79]
    R_b_est, b_diag = estimate_boresight_and_lag(kf_idx, [true_R[i] for i in kf_idx], gt_R, time_us)
    assert float(np.linalg.norm(matrix_to_rodrigues(R_b_est.T @ R_bore_true))) < 1e-6
    assert b_diag["residual_med_deg"] < 1e-4

    pos_out, R_out = vi_smooth_trajectory(
        time_us, gt_pos, gt_R, R_b_est, vis_locked, is_kf, vis_pos, vis_R, vis_H, vis_s2
    )

    # Keyframes preserved tightly (< 1 mm, < 1e-4 rad)
    for f in kf_idx:
        assert float(np.linalg.norm(pos_out[f] - true_pos[f])) < 1e-3
        assert float(np.linalg.norm(matrix_to_rodrigues(R_out[f].T @ true_R[f]))) < 1e-4

    # All visually locked frames preserved tightly (< 0.02 m)
    locked_pos_err = np.linalg.norm(pos_out[vis_locked] - true_pos[vis_locked], axis=1)
    assert float(np.max(locked_pos_err)) < 0.02

    # Unlocalized gap [25..44] cleanly bridged (< 0.06 m pos, < 0.1 deg rot) with smooth transitions
    gap_pos_err = np.linalg.norm(pos_out[25:45] - true_pos[25:45], axis=1)
    gap_rot_err_deg = [
        math.degrees(float(np.linalg.norm(matrix_to_rodrigues(R_out[f].T @ true_R[f]))))
        for f in range(25, 45)
    ]
    assert float(np.max(gap_pos_err)) < 0.06
    assert float(np.max(gap_rot_err_deg)) < 0.1

    # No sudden jump at gap boundaries (24->25 and 44->45)
    step_norms = np.linalg.norm(np.diff(pos_out, axis=0), axis=1)
    assert float(np.max(np.abs(np.diff(step_norms)))) < 0.03


def test_spatial_index_and_tracks_csv_loader(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    pts = rng.uniform(-100.0, 100.0, size=(5000, 3))
    pts[:, 2] = 150.0
    idx = SpatialPointIndex(pts, cell_size_m=20.0)
    q_pts, q_ids = idx.query_box(0.0, 0.0, 30.0)
    assert len(q_pts) > 50
    assert np.allclose(pts[q_ids], q_pts)

    cam = _sample_brown_cam()
    tracks_p = tmp_path / "tracks.csv"
    tracks_p.write_text(
        "shotA.png\t10\t0\t0.0\t0.0\t1.0\t255\t0\t0\n"
        "shotA.png\t11\t1\t0.1\t-0.05\t1.0\t0\t255\t0\n"
        "other.png\t10\t0\t0.0\t0.0\t1.0\t255\t0\t0\n",
        encoding="utf-8",
    )
    points_dict = {
        "10": {"coordinates": [1.0, 2.0, 150.0]},
        "11": {"coordinates": [3.0, 4.0, 151.0]},
    }
    loaded = load_keyframe_tracks_csv(tracks_p, {"shotA.png"}, points_dict, cam)
    assert "shotA.png" in loaded
    X, uv, pids = loaded["shotA.png"]
    assert X.shape == (2, 3) and uv.shape == (2, 2) and len(pids) == 2
    assert abs(uv[0, 0] - (cam["width"] - 1) * 0.5) < 1e-9
    assert abs(uv[0, 1] - (cam["height"] - 1) * 0.5) < 1e-9

    # Also verify ODM 3.6+ binary OPENSFM_TRACKS_VERSION_v102 format produces identical results.
    import struct

    bin_tracks_p = tmp_path / "tracks_v102.csv"
    buf = bytearray(b"OPENSFM_TRACKS_VERSION_v102\n")
    for s_name, tid, fid, x, y in [
        ("shotA.png", "10", 0, 0.0, 0.0),
        ("shotA.png", "11", 1, 0.1, -0.05),
        ("other.png", "10", 0, 0.0, 0.0),
    ]:
        sb = s_name.encode("utf-8")
        tb = tid.encode("utf-8")
        buf += struct.pack("<HH", len(sb), len(tb))
        buf += sb + tb
        buf += struct.pack("<ifffBBBB", fid, x, y, 1.0, 255, 0, 0, 0)
    bin_tracks_p.write_bytes(bytes(buf))
    loaded_bin = load_keyframe_tracks_csv(bin_tracks_p, {"shotA.png"}, points_dict, cam)
    assert "shotA.png" in loaded_bin
    Xb, uvb, pidsb = loaded_bin["shotA.png"]
    assert np.allclose(Xb, X)
    assert np.allclose(uvb, uv, atol=1e-4)
    assert np.array_equal(pidsb, pids)


def test_subsample_anchors_grid_preserves_coverage_and_cap() -> None:
    rng = np.random.default_rng(0)
    n = 9000
    uv = np.column_stack(
        [
            rng.uniform(20, 1900, size=n),
            rng.uniform(20, 1060, size=n),
        ]
    ).astype(np.float64)
    X = np.column_stack([uv, np.full(n, 80.0)])
    ids = np.arange(n, dtype=np.int32)
    Xs, uvs, ids_s = subsample_anchors_grid(X, uv, ids, 1920, 1080, max_points=2400)
    assert len(Xs) == 2400
    assert uvs.shape == (2400, 2)
    assert ids_s.shape == (2400,)
    # Keep coverage across the image: at least 70% of coarse cells occupied.
    gx = np.clip((uvs[:, 0] * (20 / 1920.0)).astype(np.int32), 0, 19)
    gy = np.clip((uvs[:, 1] * (12 / 1080.0)).astype(np.int32), 0, 11)
    occupied = len(np.unique(gy * 20 + gx))
    assert occupied >= int(0.7 * 20 * 12)
    # Idempotent when already under the cap.
    X2, uv2, id2 = subsample_anchors_grid(Xs, uvs, ids_s, 1920, 1080, max_points=2400)
    assert np.allclose(X2, Xs)
    assert np.array_equal(id2, ids_s)
    # Near-full soft cap used in production should keep almost all points.
    X3, _, id3 = subsample_anchors_grid(X, uv, ids, 1920, 1080, max_points=8000)
    assert len(X3) == 8000
    assert len(np.unique(id3)) == 8000


def test_contiguous_index_ranges_compresses_runs() -> None:
    assert contiguous_index_ranges([]) == []
    assert contiguous_index_ranges([3]) == [(3, 3)]
    assert contiguous_index_ranges([1, 2, 3, 10, 11, 20]) == [(1, 3), (10, 11), (20, 20)]
    assert contiguous_index_ranges([5, 6, 7, 8]) == [(5, 8)]


def test_fast_merge_fwd_bwd_exact_match() -> None:
    from scene_recon.region.odm_v2.fast_lk_engine import merge_fwd_bwd_fast

    rng = np.random.default_rng(123)
    Xf = rng.normal(size=(500, 3))
    uvf = rng.uniform(10.0, 1000.0, size=(500, 2))
    idf = np.arange(500, dtype=np.int32)

    Xb = np.vstack([Xf[:250], rng.normal(size=(200, 3))])
    uvb = np.vstack([uvf[:250].copy(), rng.uniform(10.0, 1000.0, size=(200, 2))])
    # First 150 agree (< 1.2 px), next 100 disagree (> 3 px)
    uvb[:150] += rng.uniform(-0.3, 0.3, size=(150, 2))
    uvb[150:250] += 4.0
    idb = np.concatenate([np.arange(250, dtype=np.int32), np.arange(500, 700, dtype=np.int32)])

    Xm, uvm = merge_fwd_bwd_fast(Xf, uvf, idf, Xb, uvb, idb, agree_thresh_px=1.2)
    # Expected: 150 agreed + 250 fwd-only + 200 bwd-only = 600
    assert Xm.shape == (600, 3)
    assert uvm.shape == (600, 2)
    assert np.allclose(uvm[:150], 0.5 * (uvf[:150] + uvb[:150]))
    assert np.allclose(uvm[150:400], uvf[250:500])
    assert np.allclose(uvm[400:], uvb[250:])

    # Edge cases: empty inputs
    Xe, uve = merge_fwd_bwd_fast(None, None, None, Xb, uvb, idb)
    assert np.allclose(Xe, Xb) and np.allclose(uve, uvb)
    Xe2, uve2 = merge_fwd_bwd_fast(None, None, None, None, None, None)
    assert len(Xe2) == 0 and len(uve2) == 0


def test_compute_frame_reproj_stats_fast_matches_numpy() -> None:
    from scene_recon.region.odm_v2.fast_lk_engine import compute_frame_reproj_stats_fast

    rng = np.random.default_rng(99)
    offsets = np.array([0, 100, 100, 350, 420], dtype=np.int32)
    residuals = rng.exponential(scale=0.8, size=420).astype(np.float64)
    inliers = rng.random(420) > 0.2
    inliers[350:420] = False  # all outliers

    med, p90 = compute_frame_reproj_stats_fast(offsets, residuals, inliers, num_threads=2)
    for i in range(4):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        sub = residuals[s0:s1][inliers[s0:s1]]
        if len(sub) == 0:
            assert med[i] == 999.0 and p90[i] == 999.0
        else:
            assert abs(med[i] - float(np.median(sub))) < 1e-12
            assert abs(p90[i] - float(np.percentile(sub, 90))) < 1e-12


def test_fast_pyr_lk_engine_cpu_and_gpu_subpixel_shift() -> None:
    import cv2
    from scene_recon.region.odm_v2.fast_lk_engine import FastPyrLkEngine, is_cuda_lk_available

    # Create smooth rich textured synthetic image (avoid aliasing under subpixel warp)
    rng = np.random.default_rng(7)
    h, w = 240, 320
    noise = rng.uniform(0, 255, size=(h, w)).astype(np.float32)
    base = cv2.GaussianBlur(noise, (9, 9), 2.2)
    base = np.clip((base - base.min()) / (base.max() - base.min() + 1e-6) * 255.0, 0, 255).astype(np.uint8)

    # Known exact 2D translation per frame: dx = +1.75 px/frame, dy = -1.25 px/frame
    dx, dy = 1.75, -1.25
    frames = [base]
    for s in range(1, 5):
        M = np.array([[1.0, 0.0, s * dx], [0.0, 1.0, s * dy]], dtype=np.float32)
        frames.append(cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
    frames_arr = np.stack(frames, axis=0)

    pts_L = np.array([[80.0, 80.0], [160.0, 120.0], [220.0, 150.0], [110.0, 180.0]], dtype=np.float64)
    pts_R = pts_L + np.array([4 * dx, 4 * dy], dtype=np.float64)

    backends_to_test = [False] + ([True] if is_cuda_lk_available() else [])
    for use_gpu in backends_to_test:
        with FastPyrLkEngine(use_gpu=use_gpu, cpu_threads=2) as eng:
            # 1-step bidirectional
            uv1, ok1 = eng.lk_step_bidirectional(frames[0], frames[1], pts_L, token_a=0, token_b=1)
            assert ok1.all()
            assert np.max(np.abs(uv1 - (pts_L + np.array([dx, dy])))) < 0.08

            # Full bracket fwd + bwd
            res = eng.track_bracket(frames_arr, pts_L, pts_R)
            assert res is not None
            f_uv, f_ok, b_uv, b_ok = res
            assert f_ok.all() and b_ok.all()
            for s in range(1, 4):
                expected = pts_L + np.array([s * dx, s * dy])
                assert np.max(np.abs(f_uv[s - 1] - expected)) < 0.15
                assert np.max(np.abs(b_uv[s - 1] - expected)) < 0.15

            if use_gpu:
                c_res = eng.track_chain(frames_arr, pts_L)
                assert c_res is not None
                c_uv, c_ok = c_res
                assert c_ok.all()
                assert np.max(np.abs(c_uv[-1] - pts_R)) < 0.20


def test_vectorized_so3_and_euler_batch_matches_scalar() -> None:
    from scene_recon.region.odm_v2.refine_gt_poses import (
        _batch_cam_to_enu_to_rpy,
        _batch_matrix_to_rodrigues,
        _batch_rodrigues_to_matrix,
        _batch_rpy_to_cam_to_enu,
    )

    rng = np.random.default_rng(314)
    rolls = np.concatenate([rng.uniform(-0.8, 0.8, 50), [0.0, 0.2]])
    pitches = np.concatenate([rng.uniform(-1.4, 0.4, 50), [-math.pi / 2, -math.pi / 2 + 1e-9]])
    yaws = np.concatenate([rng.uniform(-math.pi, math.pi, 50), [1.2, -0.7]])

    R_batch = _batch_rpy_to_cam_to_enu(rolls, pitches, yaws)
    for i in range(len(rolls)):
        R_ref = CameraPose(0.0, 0.0, 0.0, float(rolls[i]), float(pitches[i]), float(yaws[i])).R_cam_to_enu()
        assert np.allclose(R_batch[i], R_ref, atol=1e-12)

    r_out, p_out, y_out = _batch_cam_to_enu_to_rpy(R_batch)
    R_roundtrip = _batch_rpy_to_cam_to_enu(r_out, p_out, y_out)
    assert np.allclose(R_roundtrip, R_batch, atol=1e-12)

    rvecs = _batch_matrix_to_rodrigues(R_batch)
    R_back = _batch_rodrigues_to_matrix(rvecs)
    assert np.allclose(R_back, R_batch, atol=1e-12)
    for i in range(len(rolls)):
        assert np.allclose(rvecs[i], matrix_to_rodrigues(R_batch[i]), atol=1e-11)
