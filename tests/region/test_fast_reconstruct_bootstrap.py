"""Unit tests for 3-layer Stage 2e bootstrap hardening in `fast_reconstruct`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scene_recon.region.odm_v2.fast_reconstruct import (
    _gps_cloud_perp_rms,
    _rodrigues_axis_angle,
    is_planar_dual_bootstrap,
    rerank_bootstrap_pairs_by_gps_spread,
    score_collinear_axis_rotation,
    select_best_plane_motion,
)


def _make_world_to_cam_rotation(pitch_down_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Build world-to-camera R for an upright aerial camera (image +X right, +Y down, +Z forward).

    With yaw=0 (flying +Y North) and pitch_down_deg:
      pitch_down_deg = 90 -> nadir: X_cam = +X_w, Y_cam = -Y_w, Z_cam = -Z_w
      pitch_down_deg = 33 -> forward oblique looking +Y_w and down
    """
    p = math.radians(pitch_down_deg)
    y = math.radians(yaw_deg)
    # World forward unit vector in horizontal plane
    fwd = np.array([math.sin(y), math.cos(y), 0.0], dtype=np.float64)
    right = np.array([math.cos(y), -math.sin(y), 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    z_cam = math.cos(p) * fwd - math.sin(p) * up
    y_cam = -math.sin(p) * fwd - math.cos(p) * up
    x_cam = right
    R = np.vstack([x_cam, y_cam, z_cam])
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12
    return R


def _make_plane_points_in_cam1(
    n_c1: np.ndarray, depth: float = 80.0, n_pts: int = 80, seed: int = 0
) -> np.ndarray:
    """Generate 3D points in camera 1's frame lying on a plane with normal `n_c1`."""
    rng = np.random.default_rng(seed)
    n = np.asarray(n_c1, dtype=np.float64)
    n /= np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    u = rng.uniform(-30.0, 30.0, size=(n_pts, 1))
    v = rng.uniform(-30.0, 30.0, size=(n_pts, 1))
    noise = rng.normal(0.0, 0.05, size=(n_pts, 1))
    center = np.array([0.0, 0.0, depth], dtype=np.float64)
    return center + u * e1 + v * e2 + noise * n


class TestSelectBestPlaneMotion:
    def test_kokav_oblique_tie_breaks_against_planar_dual(self) -> None:
        # Real Kokav homography tie: dual had 4090 inliers vs true 4089 (1-inlier coin flip)
        I3 = np.eye(3)
        z3 = np.zeros(3)
        motions = [
            (I3, z3, np.array([-0.123, -0.504, +0.855]), 1.0),  # [0] dual
            (I3, z3, np.array([+0.211, +0.873, +0.440]), 1.0),  # [1] 0 inliers
            (I3, z3, np.array([+0.211, +0.873, +0.440]), 1.0),  # [2] true physical plane
            (I3, z3, np.array([-0.123, -0.504, +0.855]), 1.0),  # [3] 0 inliers
        ]
        inliers = [4090, 0, 4089, 0]
        assert select_best_plane_motion(motions, inliers) == 2

    def test_raba_oblique_preserves_true_motion(self) -> None:
        I3 = np.eye(3)
        z3 = np.zeros(3)
        motions = [
            (I3, z3, np.array([-0.178, -0.572, +0.801]), 1.0),  # dual
            (I3, z3, np.array([+0.263, +0.546, +0.796]), 1.0),  # true
        ]
        assert select_best_plane_motion(motions, [4577, 4578]) == 1

    def test_negative_nz_normal_is_flipped_before_scoring(self) -> None:
        # Same normals as Kokav, negated so n[2] < 0; sign flip must restore n[2] >= 0
        I3 = np.eye(3)
        z3 = np.zeros(3)
        motions = [
            (I3, z3, np.array([+0.123, +0.504, -0.855]), -1.0),  # flipped -> n_y = -0.504 (dual)
            (I3, z3, np.array([-0.211, -0.873, -0.440]), -1.0),  # flipped -> n_y = +0.873 (true)
        ]
        assert select_best_plane_motion(motions, [4090, 4089]) == 1

    def test_nadir_camera_never_falsely_rejected(self) -> None:
        # Nadir ground plane has n ~ (0, 0, 1) -> n_y ~ 0 >= -0.15 (preferred tier!)
        I3 = np.eye(3)
        z3 = np.zeros(3)
        # Two valid nadir-like candidates: higher inlier count wins
        motions_valid = [
            (I3, z3, np.array([0.01, -0.04, 0.999]), 1.0),
            (I3, z3, np.array([-0.01, +0.03, 0.999]), 1.0),
        ]
        assert select_best_plane_motion(motions_valid, [3100, 3050]) == 0

        # Nadir true vs backward-tilted dual: true nadir plane wins even with fewer inliers
        motions_vs_dual = [
            (I3, z3, np.array([0.0, -0.85, 0.52]), 1.0),   # dual
            (I3, z3, np.array([0.0, -0.02, 0.999]), 1.0),  # true nadir
        ]
        assert select_best_plane_motion(motions_vs_dual, [3100, 3050]) == 1

    def test_non_tie_below_95_percent_keeps_stock_winner(self) -> None:
        I3 = np.eye(3)
        z3 = np.zeros(3)
        motions = [
            (I3, z3, np.array([0.0, -0.60, 0.80]), 1.0),
            (I3, z3, np.array([0.0, +0.80, 0.60]), 1.0),
        ]
        # 3500 < 0.95 * 4000 = 3800 -> NOT a flat-field tie
        assert select_best_plane_motion(motions, [4000, 3500]) == 0

    def test_non_upright_exif_orientation_disables_tie_break(self) -> None:
        I3 = np.eye(3)
        z3 = np.zeros(3)
        motions = [
            (I3, z3, np.array([-0.123, -0.504, +0.855]), 1.0),
            (I3, z3, np.array([+0.211, +0.873, +0.440]), 1.0),
        ]
        assert select_best_plane_motion(motions, [4090, 4089], upright_exif_orientation=False) == 0


class TestIsPlanarDualBootstrap:
    @pytest.mark.parametrize(
        "site,n_c1,u_c1",
        [
            ("kokav", np.array([-0.123, -0.504, +0.855]), np.array([+0.198, +0.816, +0.543])),
            ("kfar_saba", np.array([+0.050, -0.480, +0.876]), np.array([-0.080, +0.830, +0.552])),
            ("psagot", np.array([-0.090, -0.520, +0.849]), np.array([+0.110, +0.800, +0.590])),
        ],
    )
    def test_catches_planar_dual_sites(
        self, site: str, n_c1: np.ndarray, u_c1: np.ndarray
    ) -> None:
        c1 = np.array([10.0, 20.0, 100.0])
        R1 = np.eye(3)
        c2 = c1 + 25.0 * (u_c1 / np.linalg.norm(u_c1))
        pts_world = c1 + _make_plane_points_in_cam1(n_c1, depth=80.0, n_pts=100, seed=1)
        g1 = np.array([0.0, 0.0, 100.0])
        g2 = np.array([0.0, 25.0, 101.0])  # horizontal GPS (|dz|/d = 0.04)

        is_dual, info = is_planar_dual_bootstrap(c1, R1, c2, pts_world, gps1=g1, gps2=g2)
        assert is_dual, f"Expected dual detection for {site}, got info={info}"
        assert info["n_c1"][1] < -0.25
        assert info["uy_uz"] > 0.15

    def test_passes_raba_non_dual_oblique(self) -> None:
        c1 = np.zeros(3)
        R1 = np.eye(3)
        n_c1 = np.array([+0.263, +0.546, +0.796])
        u_c1 = np.array([-0.149, -0.506, +0.850])
        c2 = 25.0 * (u_c1 / np.linalg.norm(u_c1))
        pts_world = _make_plane_points_in_cam1(n_c1, depth=90.0, n_pts=100, seed=2)
        g1 = np.array([0.0, 0.0, 100.0])
        g2 = np.array([5.0, 25.0, 100.5])

        is_dual, info = is_planar_dual_bootstrap(c1, R1, c2, pts_world, gps1=g1, gps2=g2)
        assert not is_dual
        assert info["n_c1"][1] > 0.4
        assert info["uy_uz"] < -0.3

    def test_passes_nadir_geometry_in_arbitrary_world_frame(self) -> None:
        R1 = _make_world_to_cam_rotation(pitch_down_deg=90.0, yaw_deg=35.0)
        c1 = np.array([100.0, 200.0, 95.0])
        c2 = np.array([115.0, 220.0, 95.2])
        # Horizontal ground plane at z = 0 in world coordinates
        rng = np.random.default_rng(3)
        pts_world = np.column_stack(
            [
                rng.uniform(70.0, 150.0, size=100),
                rng.uniform(170.0, 250.0, size=100),
                rng.normal(0.0, 0.2, size=100),
            ]
        )
        is_dual, info = is_planar_dual_bootstrap(c1, R1, c2, pts_world, gps1=c1, gps2=c2)
        assert not is_dual
        assert abs(info["n_c1"][1]) < 0.05
        assert info["n_c1"][2] > 0.99

    def test_does_not_reject_steep_vertical_gps_climb(self) -> None:
        c1 = np.zeros(3)
        R1 = np.eye(3)
        n_c1 = np.array([-0.123, -0.504, +0.855])
        u_c1 = np.array([+0.198, +0.816, +0.543])
        c2 = 20.0 * (u_c1 / np.linalg.norm(u_c1))
        pts_world = _make_plane_points_in_cam1(n_c1, depth=80.0, n_pts=60, seed=4)
        # Steep climb: |dg_z| / ||dg|| = 20 / sqrt(10^2 + 20^2) ~ 0.89 >= 0.35
        g1 = np.array([0.0, 0.0, 50.0])
        g2 = np.array([10.0, 0.0, 70.0])

        is_dual, info = is_planar_dual_bootstrap(c1, R1, c2, pts_world, gps1=g1, gps2=g2)
        assert not is_dual
        assert info["gps_horiz"] is False

    def test_non_upright_exif_and_edge_cases(self) -> None:
        c1 = np.zeros(3)
        R1 = np.eye(3)
        n_c1 = np.array([-0.123, -0.504, +0.855])
        u_c1 = np.array([+0.198, +0.816, +0.543])
        c2 = 20.0 * (u_c1 / np.linalg.norm(u_c1))
        pts_world = _make_plane_points_in_cam1(n_c1, depth=80.0, n_pts=60, seed=5)

        is_dual_rot, _ = is_planar_dual_bootstrap(
            c1, R1, c2, pts_world, upright_exif_orientation=False
        )
        assert not is_dual_rot

        is_dual_few, _ = is_planar_dual_bootstrap(c1, R1, c2, pts_world[:10])
        assert not is_dual_few

        is_dual_zero, info_zero = is_planar_dual_bootstrap(c1, R1, c1.copy(), pts_world)
        assert is_dual_zero
        assert info_zero["reason"] == "zero_baseline"


class TestRerankBootstrapPairsByGpsSpread:
    def test_promotes_non_collinear_turning_pair_over_collinear_top_pair(self) -> None:
        # Straight-line corridor shots s0..s5 along X axis (y=0)
        gps_map = {f"s{i}": np.array([float(i * 15), 0.0, 90.0]) for i in range(6)}
        # Turning / cross-flight shots t0..t5 spanning 2D (x and y spread >= 15 m)
        gps_map.update(
            {
                "t0": np.array([200.0, 0.0, 90.0]),
                "t1": np.array([230.0, 0.0, 90.0]),
                "t2": np.array([215.0, 22.0, 90.0]),
                "t3": np.array([245.0, 25.0, 90.0]),
                "t4": np.array([205.0, -20.0, 90.0]),
            }
        )

        # Pair counts: straight-line has higher overlap, turning pair has 2D spread
        pair_counts = {
            ("s0", "s2"): 4000,
            ("s0", "s1"): 3800,
            ("s1", "s2"): 3800,
            ("s2", "s3"): 3800,
            ("s3", "s4"): 3800,
            ("t0", "t1"): 2500,
            ("t0", "t2"): 1200,
            ("t0", "t4"): 1100,
            ("t1", "t2"): 1300,
            ("t1", "t3"): 1250,
            # Too-short baseline (< 10 m) even if 2D neighbors exist
            ("t0", "t0_dup"): 3500,
            # Too-long baseline (> 120 m)
            ("s0", "t0"): 900,
        }
        gps_map["t0_dup"] = np.array([202.0, 1.0, 90.0])

        orig_pairs = [
            ("s0", "s2"),     # collinear (perp_rms ~ 0)
            ("t0", "t0_dup"), # baseline 2.2 m < 10 m
            ("s0", "t0"),     # baseline 200 m > 120 m
            ("t0", "t1"),     # baseline 30 m, 2D spread > 10 m -> MUST be promoted #1!
            ("s1", "s2"),     # collinear
        ]
        reranked = rerank_bootstrap_pairs_by_gps_spread(orig_pairs, pair_counts, gps_map)
        assert reranked[0] == ("t0", "t1")
        # Fallback order of non-preferred pairs must match original relative order
        assert reranked[1:] == [
            ("s0", "s2"),
            ("t0", "t0_dup"),
            ("s0", "t0"),
            ("s1", "s2"),
        ]

    def test_single_line_corridor_preserves_original_order(self) -> None:
        gps_map = {f"s{i}": np.array([float(i * 20), 0.2 * (i % 2), 85.0]) for i in range(8)}
        pair_counts = {(f"s{i}", f"s{i+1}"): 2000 - i * 50 for i in range(7)}
        orig_pairs = list(pair_counts.keys())
        reranked = rerank_bootstrap_pairs_by_gps_spread(orig_pairs, pair_counts, gps_map)
        assert reranked == orig_pairs

    def test_respects_min_neighbor_tracks_and_top_k_tail(self) -> None:
        gps_map = {
            "a": np.array([0.0, 0.0, 90.0]),
            "b": np.array([25.0, 0.0, 90.0]),
            "weak_side": np.array([12.0, 30.0, 90.0]),
            "tail0": np.array([100.0, 0.0, 90.0]),
            "tail1": np.array([125.0, 0.0, 90.0]),
            "tail_side": np.array([112.0, 30.0, 90.0]),
        }
        pair_counts = {
            ("a", "b"): 2000,
            ("a", "weak_side"): 100,  # < 150 -> must be ignored for neighborhood spread
            ("tail0", "tail1"): 2000,
            ("tail0", "tail_side"): 800,
            ("tail1", "tail_side"): 800,
        }
        # With top_k=1, ("tail0", "tail1") is in the untouched tail and ("a", "b") has < 150 side link
        orig_pairs = [("a", "b"), ("tail0", "tail1")]
        reranked = rerank_bootstrap_pairs_by_gps_spread(
            orig_pairs, pair_counts, gps_map, top_k=1
        )
        assert reranked == orig_pairs


class TestScoreCollinearAxisRotation:
    @pytest.mark.parametrize("pitch_deg,flip_deg", [(33.0, 180.0), (90.0, 180.0), (35.0, 95.0)])
    def test_recovers_upright_from_flipped_collinear_seed(
        self, pitch_deg: float, flip_deg: float
    ) -> None:
        # True upright straight-line flight along +Y axis at z = 90 m
        n_shots = 6
        origins_true = np.array([[0.0, float(i * 15), 90.0] for i in range(n_shots)])
        R_true = _make_world_to_cam_rotation(pitch_down_deg=pitch_deg, yaw_deg=0.0)
        Rs_true = np.repeat(R_true[None, :, :], n_shots, axis=0)

        rng = np.random.default_rng(11)
        pts_true = np.column_stack(
            [
                rng.uniform(-40.0, 40.0, size=200),
                rng.uniform(-10.0, 90.0, size=200),
                rng.uniform(-2.0, 3.0, size=200),
            ]
        )

        # Corrupt the reconstruction by rotating `flip_deg` around the flight baseline axis (+Y)
        center = origins_true.mean(axis=0)
        axis = np.array([0.0, 1.0, 0.0])
        A_corrupt = _rodrigues_axis_angle(axis, math.radians(flip_deg))
        b_corrupt = center - A_corrupt @ center

        origins_bad = origins_true @ A_corrupt.T + b_corrupt
        Rs_bad = np.array([R @ A_corrupt.T for R in Rs_true])
        pts_bad = pts_true @ A_corrupt.T + b_corrupt

        # Confirm the corrupted seed really is inverted / rolled before recovery
        perp_rms, ev_ratio = _gps_cloud_perp_rms(origins_true)
        assert perp_rms < 1e-6 and ev_ratio > 1e6

        best_A, best_b, best_deg, _ = score_collinear_axis_rotation(
            origins_bad,
            Rs_bad,
            points_world=pts_bad,
            gps_origins=origins_bad,
            gps_targets=origins_true,
        )
        assert best_deg != 0

        Rs_fixed = np.array([R @ best_A.T for R in Rs_bad])
        pts_fixed = pts_bad @ best_A.T + best_b
        origins_fixed = origins_bad @ best_A.T + best_b

        r02 = float(np.median(Rs_fixed[:, 0, 2]))
        r12 = float(np.median(Rs_fixed[:, 1, 2]))
        r22 = float(np.median(Rs_fixed[:, 2, 2]))
        below_pct = 100.0 * float(np.mean(pts_fixed[:, 2] < np.median(origins_fixed[:, 2]) - 5.0))

        assert abs(r02) < 0.1
        assert r12 <= 0.1
        assert r22 < -0.4
        assert below_pct > 99.0
        assert float(np.max(np.linalg.norm(origins_fixed - origins_true, axis=1))) < 1e-9

    def test_already_upright_seed_stays_at_zero_deg(self) -> None:
        origins = np.array([[0.0, float(i * 15), 90.0] for i in range(4)])
        R_true = _make_world_to_cam_rotation(pitch_down_deg=35.0, yaw_deg=0.0)
        Rs = np.repeat(R_true[None, :, :], 4, axis=0)
        pts = np.column_stack([np.zeros(50), np.linspace(0, 50, 50), np.zeros(50)])

        best_A, best_b, best_deg, _ = score_collinear_axis_rotation(
            origins, Rs, points_world=pts, gps_origins=origins, gps_targets=origins
        )
        assert best_deg == 0
        assert np.allclose(best_A, np.eye(3))
        assert np.allclose(best_b, np.zeros(3))

    def test_works_with_no_points_for_initial_two_shot_align(self) -> None:
        origins = np.array([[0.0, 0.0, 90.0], [0.0, 25.0, 90.0]])
        R_true = _make_world_to_cam_rotation(pitch_down_deg=35.0, yaw_deg=0.0)
        A_flip = _rodrigues_axis_angle(np.array([0.0, 1.0, 0.0]), math.pi)
        Rs_bad = np.repeat((R_true @ A_flip.T)[None, :, :], 2, axis=0)

        best_A, _, best_deg, _ = score_collinear_axis_rotation(
            origins, Rs_bad, points_world=None, gps_origins=origins, gps_targets=origins
        )
        assert best_deg == 180
        R_fixed = Rs_bad[0] @ best_A.T
        assert R_fixed[2, 2] < -0.5
        assert R_fixed[1, 2] < -0.5
