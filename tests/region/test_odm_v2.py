"""Unit tests for region-odm-v2 package, stage ordering, and stock image command construction."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scene_recon.region import odm_v2
from scene_recon.region.odm_v2 import DEFAULT_DOCKER_IMAGE, DEFAULT_DOCKER_DIGEST, STAGES
from scene_recon.region.odm import camera_seed


PKG = Path(__file__).resolve().parents[2] / "src" / "scene_recon" / "region" / "odm_v2"


def test_default_image_is_stock_36_1_gpu_not_rotprior():
    assert DEFAULT_DOCKER_IMAGE == "opendronemap/odm:3.6.1-gpu"
    assert DEFAULT_DOCKER_DIGEST.startswith("sha256:b53124846c008")
    assert "rotprior" not in DEFAULT_DOCKER_IMAGE
    assert STAGES == [
        "prep",
        "sparse",
        "selfcal",
        "gate",
        "geolock",
        "undistort",
        "dense",
        "mesh_ortho",
        "calibrate_outputs",
        "provenance",
        "quality",
        "synthetic_flights",
        "publish_viewer",
    ]


def test_camera_seed_matches_half_pixel_legacy_upgrade():
    """camera_seed((w-1)/2) == legacy w/2 seed + 0.5/max(w,h)."""
    cam = dict(
        width=1920,
        height=1080,
        K=[[2274.31688, 0, 945.863866], [0, 2276.21216, 493.567277], [0, 0, 1]],
        D=[-0.01915783, 0.12972421, -0.01080202, -0.00100774, 0.59895634],
    )
    seed = next(iter(camera_seed(cam).values()))
    legacy_cx = (945.863866 - 1920 / 2) / 1920
    legacy_cy = (493.567277 - 1080 / 2) / 1920
    shift = 0.5 / 1920
    assert seed["c_x"] == pytest.approx(legacy_cx + shift)
    assert seed["c_y"] == pytest.approx(legacy_cy + shift)


def test_init_opensfm_config_disables_rotation_priors():
    src = (PKG / "init_opensfm_metadata.py").read_text()
    assert '"bundle_use_rotation_prior": False' in src or "'bundle_use_rotation_prior': False" in src
    assert "opk_angles" not in src or "NO rotation" in src or "no rotation" in src.lower() or "explicitly NO rotation" in src


def test_runner_docker_run_never_sets_v1_hacks(monkeypatch):
    from scene_recon.region.odm_v2 import runner

    captured = {}

    def fake_run(cmd, check=True, **kwargs):
        captured["cmd"] = cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no Popen")))

    runner.docker_run(
        DEFAULT_DOCKER_IMAGE,
        "/tmp/ws",
        ["--project-path", "/datasets", "odm_input", "--end-with", "dataset"],
        memory="8g",
    )
    cmd = captured["cmd"]
    joined = " ".join(cmd)
    assert cmd[0] == "docker"
    assert DEFAULT_DOCKER_IMAGE in cmd
    assert "SCENE_RECON_ROTATION_PRIORS" not in joined
    assert "REGION_ODM_DEPTH_CAP" not in joined
    assert "odm-osfm:rotprior" not in joined
    # PYTHONPATH pins opensfm + python3.12 site-packages for stock 3.6.1-gpu
    assert any(arg.startswith("PYTHONPATH=") and "python3.12" in arg and "opensfm" in arg for arg in cmd)


def test_prepare_lab_cameras_half_pixel_opt_in(tmp_path):
    from scene_recon.region.odm_v2.runner import prepare_lab_cameras

    raw = {
        "v2   1920 1080 brown 0.85": {
            "projection_type": "brown",
            "width": 1920,
            "height": 1080,
            "focal_x": 1.0,
            "focal_y": 1.0,
            "c_x": -0.01,
            "c_y": -0.02,
            "k1": 0,
            "k2": 0,
            "p1": 0,
            "p2": 0,
            "k3": 0,
        }
    }
    src = tmp_path / "cameras.json"
    src.write_text(json.dumps(raw))
    odm_input = tmp_path / "odm_input"
    odm_input.mkdir()
    # Default: no double-apply when seed already uses (w-1)/2
    out = prepare_lab_cameras(str(src), str(tmp_path), str(odm_input), apply_half_pixel_fix=False)
    assert out["v2   1920 1080 brown 0.85"]["c_x"] == pytest.approx(-0.01)
    # Legacy opt-in
    out2 = prepare_lab_cameras(str(src), str(tmp_path), str(odm_input), apply_half_pixel_fix=True)
    assert out2["v2   1920 1080 brown 0.85"]["c_x"] == pytest.approx(-0.01 + 0.5 / 1920)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_roll_flip_detector_relative_to_median():
    """Oblique poses & normal 15-30 deg banked turns must not be false-flagged; real flips must be caught."""
    from scene_recon.region.odm_v2.repair_rolled_shots import detect_rolled_shots

    src = (PKG / "repair_rolled_shots.py").read_text()
    # Absolute nadir-only gates retired
    assert "r12_hi = min(-0.2" not in src
    assert "r12_med - r12_tol" in src
    assert "r12_med + r12_tol" in src

    # Case 1: Clean oblique flight (R[1,2] > 0) with a normal 22 deg banked turn
    R_base = _rot_x(35.0)  # oblique forward-looking: R[1,2] = -sin(35) or +sin(35)
    R_map = {}
    for i in range(40):
        # Smoothly bank up to 22 deg in roll/yaw mid-flight (normal drone turn)
        bank = 22.0 if 15 <= i <= 25 else 0.0
        R_map[f"0088_20260122_eitan_1__AvatarS0093__{1000 + i * 20:06d}.png"] = _rot_z(bank) @ _rot_y(0.5 * bank) @ R_base
    bad_clean, info_clean = detect_rolled_shots(R_map)
    assert info_clean["direct_outliers"] == 0
    assert len(bad_clean) == 0

    # Case 2: Inject 2 genuine 180-deg roll-flipped shots -> must catch both
    R_map_flip = dict(R_map)
    flip_keys = sorted(R_map.keys())[10:12]
    for fk in flip_keys:
        R_map_flip[fk] = _rot_z(180.0) @ _rot_x(180.0) @ R_base
    bad_flip, info_flip = detect_rolled_shots(R_map_flip)
    assert info_flip["direct_outliers"] == 2
    assert set(flip_keys).issubset(bad_flip)
    assert len(bad_flip) <= 10  # Modest dilation, never mass-dropping clean flight


def test_roll_repair_skips_reresect_when_no_direct_outliers():
    """Gap-turn jumps with zero flipped shots must not enter drop/re-resection."""
    from scene_recon.region.odm_v2.repair_rolled_shots import (
        detect_rolled_shots,
        should_skip_roll_reresect,
    )

    R_base = _rot_x(35.0)
    # Abrupt gap-turn: outside a smooth bank, inside the direct roll/flip band.
    gap = _rot_z(35.0) @ _rot_y(-5.0) @ _rot_x(30.0) @ R_base
    R_map = {}
    for i in range(30):
        R = gap if i == 14 else R_base
        R_map[f"0088_20260122_eitan_1__AvatarS0093__{1000 + i * 20:06d}.png"] = R
    bad, info = detect_rolled_shots(R_map)
    assert info["direct_outliers"] == 0
    assert info["total_flagged"] > 0
    assert len(bad) > 0
    assert should_skip_roll_reresect(info["direct_outliers"])
    assert not should_skip_roll_reresect(2)


class _Gps:
    def __init__(self, value):
        self.value = np.array(value, dtype=np.float64)
        self.has_value = True


class _Meta:
    def __init__(self, xyz):
        self.gps_position = _Gps(xyz)


class _Pose:
    def __init__(self, origin):
        self.rotation = np.zeros(3, dtype=np.float64)
        self.translation = np.array(origin, dtype=np.float64)

    def get_origin(self):
        return self.translation


class _Shot:
    def __init__(self, origin, gps):
        self.pose = _Pose(origin)
        self.metadata = _Meta(gps)


class _Point:
    def __init__(self, xyz):
        self.coordinates = np.array(xyz, dtype=np.float64)


def _unaligned_recon():
    """Six shots ~100 m off their GPS priors, plus one point."""
    shots = {}
    for i in range(6):
        origin = np.array([float(i), 0.0, 0.0], dtype=np.float64)
        gps = origin + np.array([0.0, 0.0, 100.0], dtype=np.float64)
        shots[f"s{i}"] = _Shot(origin, gps)
    points = {"p0": _Point([1.0, 2.0, 3.0])}
    return SimpleNamespace(shots=shots, points=points)


def test_try_align_to_gps_keeps_improvement(monkeypatch):
    from scene_recon.region.odm_v2 import repair_rolled_shots as rr

    recon = _unaligned_recon()

    def align_better(r0, _gcp, _config):
        for shot in r0.shots.values():
            shot.pose.rotation += 0.2
            shot.pose.translation[:] = np.array(shot.metadata.gps_position.value, dtype=np.float64)
        for pt in r0.points.values():
            pt.coordinates += 1.0

    monkeypatch.setattr(rr, "osfm_rec", SimpleNamespace(align_reconstruction=align_better))
    kept = rr._try_align_to_gps_if_needed(recon, SimpleNamespace(config={}))
    assert kept is True
    for shot in recon.shots.values():
        assert shot.pose.rotation == pytest.approx([0.2, 0.2, 0.2])
        assert shot.pose.translation == pytest.approx(shot.metadata.gps_position.value)
    assert recon.points["p0"].coordinates == pytest.approx([2.0, 3.0, 4.0])


def test_try_align_to_gps_restores_when_alignment_degrades(monkeypatch):
    from scene_recon.region.odm_v2 import repair_rolled_shots as rr

    recon = _unaligned_recon()
    saved_rot = {sid: s.pose.rotation.copy() for sid, s in recon.shots.items()}
    saved_trans = {sid: s.pose.translation.copy() for sid, s in recon.shots.items()}
    saved_pts = {pid: pt.coordinates.copy() for pid, pt in recon.points.items()}

    def align_worse(r0, _gcp, _config):
        # In-place mutation: the snapshot must be a copy, or restore is a no-op.
        for shot in r0.shots.values():
            shot.pose.rotation += 5.0
            shot.pose.translation += 80.0
        for pt in r0.points.values():
            pt.coordinates += 40.0

    monkeypatch.setattr(rr, "osfm_rec", SimpleNamespace(align_reconstruction=align_worse))
    kept = rr._try_align_to_gps_if_needed(recon, SimpleNamespace(config={}))
    assert kept is False
    for sid, shot in recon.shots.items():
        assert shot.pose.rotation == pytest.approx(saved_rot[sid])
        assert shot.pose.translation == pytest.approx(saved_trans[sid])
    for pid, pt in recon.points.items():
        assert pt.coordinates == pytest.approx(saved_pts[pid])


def test_roll_repair_monotonic_rollback_guard():
    """Rollback guard must block destructive shot/point regressions like 179->10 or 1578->1431."""
    from scene_recon.region.odm_v2.repair_rolled_shots import should_accept_repaired_reconstruction

    # Exact Bislah pre-cal catastrophe (179 -> 10 shots) must be REJECTED
    ok, reason = should_accept_repaired_reconstruction(
        orig_shots=179, orig_points=265511, orig_direct_outliers=0,
        new_shots=10, new_points=161, new_direct_outliers=0,
    )
    assert not ok and "regressed" in reason

    # Exact Eitan full regression (1578 -> 1431 shots with 0 direct outliers) must be REJECTED
    ok, reason = should_accept_repaired_reconstruction(
        orig_shots=1578, orig_points=2442497, orig_direct_outliers=0,
        new_shots=1431, new_points=2272072, new_direct_outliers=0,
    )
    assert not ok and "regressed" in reason

    # Point-count collapse (2.0M -> 500k) must be REJECTED
    ok, reason = should_accept_repaired_reconstruction(
        orig_shots=1765, orig_points=2045703, orig_direct_outliers=5,
        new_shots=1760, new_points=500000, new_direct_outliers=0,
    )
    assert not ok and "collapsed" in reason

    # Genuine clean repair (5 flips fixed, all shots & points retained) must be ACCEPTED
    ok, reason = should_accept_repaired_reconstruction(
        orig_shots=1578, orig_points=2442497, orig_direct_outliers=5,
        new_shots=1578, new_points=2400000, new_direct_outliers=0,
    )
    assert ok and reason == "accepted"


def test_selfcal_stage1_sufficiency_gps_floor_and_camera_sanity():
    """Verify Stage 1 guards catch stale-point collapse, floor gps_sd_s2, and block fx blowup."""
    from scene_recon.region.odm_v2.run_selfcal_full_ba import (
        check_camera_selfcal_sanity,
        check_stage1_sufficiency,
        compute_stage2_gps_sd,
    )

    # Reproduce tonight's Bislah Stage 1 collapse (303 pts / 2,344 obs for 1,711 shots)
    s1_bad = check_stage1_sufficiency(
        n_shots=1711, n_s1_pts=303, n_s1_obs=2344, n_candidate_tracks=80000,
    )
    assert s1_bad["needs_recovery"] is True
    assert s1_bad["sufficient"] is False

    # Reproduce tonight's Eitan Stage 1 stale-point drop (2,882 / 80,000 tracks)
    s1_stale = check_stage1_sufficiency(
        n_shots=1431, n_s1_pts=2882, n_s1_obs=27700, n_candidate_tracks=80000,
    )
    assert s1_stale["needs_recovery"] is True
    assert s1_stale["sufficient"] is False

    # Healthy Stage 1 graph (60k / 80k tracks) passes cleanly with no recovery needed
    s1_ok = check_stage1_sufficiency(
        n_shots=1578, n_s1_pts=60000, n_s1_obs=450000, n_candidate_tracks=80000,
    )
    assert s1_ok["needs_recovery"] is False
    assert s1_ok["sufficient"] is True

    # Stage 2 gps_sd floor prevents 0.060 m over-pinning even under extreme obs ratios
    assert compute_stage2_gps_sd(1.5, n_s1_obs=2344, n_s2_obs=1_441_176) == pytest.approx(0.25)
    # Normal ratio (~20x) still scales proportionally above floor: 1.5 / sqrt(20) ~= 0.335 m
    assert compute_stage2_gps_sd(1.5, n_s1_obs=500_000, n_s2_obs=10_000_000) == pytest.approx(1.5 / math.sqrt(20.0))

    # Reproduce tonight's Eitan pre-cal focal/cy blowup (2274 -> 7112 px, cy -> -1166 px)
    seed_px = {"fx": 2274.32, "fy": 2276.21, "cx": 945.86, "cy": 493.57}
    blown_px = {"fx": 7112.68, "fy": 7118.61, "cx": 789.58, "cy": -1166.46}
    sane, reason, _ = check_camera_selfcal_sanity(seed_px, blown_px)
    assert not sane and "dfocal" in reason

    # Normal infinity-focus breathing (-4.9% fx, +68 px cy) passes cleanly
    good_px = {"fx": 2162.44, "fy": 2164.24, "cx": 970.96, "cy": 561.73}
    sane_ok, _, _ = check_camera_selfcal_sanity(seed_px, good_px)
    assert sane_ok


def test_repair_and_selfcal_pose_point_consistency_contract():
    """Verify repair_rolled_shots always re-triangulates after BA and selfcal uses 2-step warmup."""
    repair_src = (PKG / "repair_rolled_shots.py").read_text()
    assert "retriangulate_after=True" in repair_src
    assert "_retriangulate_all_ground_tracks" in repair_src
    assert "_try_align_to_gps_if_needed" in repair_src
    assert "should_skip_roll_reresect" in repair_src
    assert "should_accept_repaired_reconstruction" in repair_src

    selfcal_src = (PKG / "run_selfcal_full_ba.py").read_text()
    assert "[Stage 1a]" in selfcal_src
    assert "[Stage 1b]" in selfcal_src
    assert "_retriangulate_stage1_tracks" in selfcal_src
    assert "compute_stage2_gps_sd" in selfcal_src
    assert "check_camera_selfcal_sanity" in selfcal_src


def test_stage_scripts_are_package_modules():
    for name in (
        "runner.py",
        "precal_intrinsics.py",
        "geolock_4dof.py",
        "pose_io.py",
        "brown_pose_ba.py",
        "refine_gt_poses.py",
        "init_opensfm_metadata.py",
        "build_vlad_codebook.py",
        "repair_rolled_shots.py",
        "run_selfcal_full_ba.py",
        "check_sparse_gate.py",
        "run_openmvs_dense.py",
        "mesh_quality.py",
        "flythrough_quality.py",
    ):
        assert (PKG / name).is_file(), name
        # Scripts must parse as Python
        ast.parse((PKG / name).read_text())


def test_runner_best_effort_dense_mesh_texturing_defaults():
    from scene_recon.region.odm_v2.runner import build_arg_parser

    ap = build_arg_parser()
    args = ap.parse_args(
        [
            "--site", "eitan",
            "--workspace", "/tmp/ws",
            "--images-dir", "/tmp/im",
            "--geo-txt", "/tmp/geo.txt",
            "--cameras-json", "/tmp/cam.json",
        ]
    )
    assert args.depthmap_resolution == 1280
    assert args.number_views_fuse == 3
    assert args.openmvs_filter_th == 0
    assert args.pc_filter == pytest.approx(15.0)
    assert args.texturing_keep_unseen_faces is True

    dense_src = (PKG / "run_openmvs_dense.py").read_text()
    assert "--number-views-fuse" in dense_src
    assert "int(args.filter_th) == 0" in dense_src
