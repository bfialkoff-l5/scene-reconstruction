"""Unit tests for the Single Unified Recipe across Stages 0, 1-2, 6-8, 8b-9, and 11."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from scene_recon.region import consolidation, selection
from scene_recon.region.odm_v2 import (
    check_sparse_gate,
    fast_match_features,
    filter_opensfm_features,
    mesh_quality,
    run_openmvs_dense,
    run_selfcal_full_ba,
    texrecon_datacost,
    tiled_refine,
)


# ---------------------------------------------------------------------------
# Stage 0: Adaptive ORB+FMat Backbone & Tracking-Verified Consolidation
# ---------------------------------------------------------------------------
def test_agl_spacing_bounds_and_roi_mask():
    assert selection.agl_spacing_bounds(40.0) == pytest.approx((1.8, 3.4), abs=1e-9)
    assert selection.agl_spacing_bounds(80.0) == pytest.approx((2.0, 6.5), abs=1e-9)
    assert selection.agl_spacing_bounds(120.0) == pytest.approx((3.0, 6.5), abs=1e-9)

    mask = selection.build_selection_roi_mask(640, 360)
    assert mask.shape == (360, 640)
    # Top 20% horizon masked
    assert int(mask[:72, :].max()) == 0
    # TL & TR propeller corners masked
    assert int(mask[90, 20]) == 0
    assert int(mask[90, 620]) == 0
    # Interior ground remains open
    assert int(mask[200, 320]) == 255


def test_adaptive_backbone_lookahead_hysteresis_and_roles():
    # 20 frames along X at 1.0 m/step, H=80m -> d_min=2.0m, d_max=6.5m
    n = 20
    centers = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n), np.full(n, 80.0)])
    rots = np.repeat(np.eye(3)[None, :, :], n, axis=0)
    # Turn at frame 14 by 12 deg around Z
    ang = math.radians(12.0)
    rots[14:] = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    eligible = np.ones(n, dtype=bool)
    quality = np.ones(n, dtype=np.float64)
    fnums = np.arange(n, dtype=np.int32)

    # Synthetic textured 640x360 frames where frame 5 breaks texture (uniform gray -> forces tracking_bridge!)
    rng = np.random.default_rng(7)
    base = rng.integers(30, 225, (360, 640), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (3, 3), 0.7)
    feats = {}
    roi = selection.build_selection_roi_mask(640, 360)
    for i in range(n):
        if i == 5:
            im = np.full((360, 640), 128, dtype=np.uint8)
        else:
            # Small perspective warp simulating camera motion
            M = np.array([[1.0, 0.0, -i * 2.5], [0.0, 1.0, 0.0], [1e-5 * i, 0.0, 1.0]], dtype=np.float64)
            im = cv2.warpPerspective(base, M, (640, 360), borderMode=cv2.BORDER_REFLECT)
        pts, des, nw, nh = selection.extract_orb_640(im, roi_mask=roi)
        feats[i] = (pts, des)

    chosen, metas = selection.adaptive_visual_backbone_from_features(
        centers, rots, eligible, quality, fnums, 0.0, feats, 640, 360
    )
    roles = [m["role"] for m in metas]
    assert chosen[0] == 0
    # Frame 4 (prev_safe before blank frame 5) must be emitted as tracking_bridge!
    assert "tracking_bridge" in roles
    assert 4 in chosen
    # Turn at frame 14 must emit a turn_bridge!
    assert "turn_bridge" in roles


def test_consolidation_protects_bridges_dmax_and_cruise_budget():
    params = dict(
        coverage_grid_m=5.0,
        direct_view_max_off_vertical_deg=70.0,
        direct_view_interior_margin_fraction=0.06,
        target_independent_views=3,
        minimum_triangulation_angle_deg=2.0,
        desired_convergence_angle_deg=10.0,
    )
    aoi = dict(bounds_utm=[-20.0, -15.0, 20.0, 15.0])

    def mk(i: int, x: float, role: str = "cruise", d_max: float = 5.0):
        return dict(
            name=f"F1__S__{i:06d}.png",
            flight="F1",
            stream="S",
            frame=i,
            center_utm=[x, 0.0, 50.0],
            rotation_prior=[math.pi, 0.0, 0.0],
            camera=dict(K=[[500.0, 0.0, 599.5], [0.0, 500.0, 399.5], [0.0, 0.0, 1.0]], D=[0.0] * 5, width=1200, height=800),
            footprint_bounds_utm=[x - 60.0, -40.0, x + 60.0, 40.0],
            quality=dict(score=0.5),
            role=role,
            d_max_m=d_max,
        )

    rows = [mk(i, -16.0 + 3.0 * i, role=("tracking_bridge" if i == 4 else ("turn_bridge" if i == 7 else "cruise")), d_max=4.5) for i in range(11)]
    selected, _ = consolidation.consolidate(rows, aoi, [0.0], params)
    sel_names = {r["name"] for r in selected}
    # Bridges are NEVER dropped
    assert "F1__S__000004.png" in sel_names
    assert "F1__S__000007.png" in sel_names
    # Sequential interior gap never exceeds d_max=4.5
    sel_sorted = sorted(selected, key=lambda r: r["frame"])
    for a, b in zip(sel_sorted, sel_sorted[1:]):
        gap = math.hypot(a["center_utm"][0] - b["center_utm"][0], a["center_utm"][1] - b["center_utm"][1])
        assert gap <= 4.5 + 1e-6

    # Cruise budget guard never drops bridges
    rows2 = [mk(i, -16.0 + 2.0 * i, role=("tracking_bridge" if i == 3 else "cruise"), d_max=10.0) for i in range(10)]
    trimmed, brep = consolidation.enforce_cruise_budget(rows2, max_images=6)
    assert brep["applied"] is True
    assert len(trimmed) == 6
    assert "F1__S__000003.png" in {r["name"] for r in trimmed}


# ---------------------------------------------------------------------------
# Stages 1-2: Post-detect ROI Feature Filter, Cross-flight/Epipolar Pairs, Regularized BA
# ---------------------------------------------------------------------------
def test_post_detect_feature_filter_drops_props_and_horizon(tmp_path):
    osfm = tmp_path / "opensfm"
    (osfm / "features").mkdir(parents=True)
    (osfm / "camera_models.json").write_text(json.dumps({"cam": {"width": 1920, "height": 1080}}))

    # Build 4 points: TL prop (100,100), TR prop (1800,100), top horizon (960,80), valid ground (960,600)
    uv = np.array([[100, 100], [1800, 100], [960, 80], [960, 600]] * 25, dtype=np.float64)
    scale = 1920.0
    pts = np.column_stack([(uv[:, 0] - 959.5) / scale, (uv[:, 1] - 539.5) / scale, np.ones(len(uv)), np.zeros(len(uv))])
    des = np.ones((len(uv), 128), dtype=np.float32)
    npz = osfm / "features" / "img0.png.features.npz"
    # Need >= 50 kept so min_keep guard triggers cleanly; repeat valid ground 60x
    uv_full = np.vstack([
        np.array([[100, 100], [1800, 100], [960, 80]], dtype=np.float64),
        np.tile([960.0, 600.0], (60, 1)),
    ])
    pts_full = np.column_stack([(uv_full[:, 0] - 959.5) / scale, (uv_full[:, 1] - 539.5) / scale, np.ones(len(uv_full)), np.zeros(len(uv_full))])
    des_full = np.ones((len(uv_full), 128), dtype=np.float32)
    np.savez_compressed(npz, points=pts_full, descriptors=des_full, colors=np.zeros((len(uv_full), 3), dtype=np.uint8))

    res = filter_opensfm_features.filter_opensfm_features_dir(osfm, threads=2)
    assert res["features_before"] == 63
    assert res["features_after"] == 60
    assert res["features_dropped"] == 3
    with np.load(npz) as d:
        assert len(d["points"]) == 60
        assert len(d["descriptors"]) == 60


def test_cross_flight_footprint_injection_and_epipolar_rescue():
    imgs = [f"F1__S__{i:06d}.png" for i in range(6)] + [f"F2__S__{i:06d}.png" for i in range(6)]
    boxes = {im: (0.0, 0.0, 100.0, 100.0) for im in imgs}
    xf = fast_match_features.select_cross_flight_footprint_pairs(imgs, boxes, set(), max_per_image=4)
    assert len(xf) > 0
    assert all(a.split("__")[0] != b.split("__")[0] for a, b in xf)

    # Simulate weak sequential run on F1 frames 1..4 (<30 matches)
    res_pairs = {
        ("F1__S__000000.png", "F1__S__000001.png"): np.zeros((80, 2), dtype=int),
        ("F1__S__000001.png", "F1__S__000002.png"): np.zeros((10, 2), dtype=int),
        ("F1__S__000002.png", "F1__S__000003.png"): np.zeros((5, 2), dtype=int),
        ("F1__S__000003.png", "F1__S__000004.png"): np.zeros((0, 2), dtype=int),
        ("F1__S__000004.png", "F1__S__000005.png"): np.zeros((90, 2), dtype=int),
    }
    rescue, stats = fast_match_features.find_weak_sequential_rescue_pairs(
        imgs[:6], res_pairs, min_seq_matches=30, min_weak_run=3, order_neighbors=4
    )
    assert stats["weak_seq_links"] == 3
    assert stats["weak_runs_ge3"] == 1
    assert ("F1__S__000001.png", "F1__S__000002.png") in rescue


def test_selfcal_fallback_and_per_flight_z_outlier_detection():
    seed = {"fx": 2150.0, "fy": 2150.0, "cx": 960.0, "cy": 542.0, "p1": 0.0, "p2": 0.0}
    good = {"fx": 2140.0, "fy": 2142.0, "cx": 965.0, "cy": 550.0, "p1": 0.0005, "p2": -0.0003}
    fb, reasons, _ = run_selfcal_full_ba.evaluate_selfcal_fallback(seed, good, 1.0, 0.95)
    assert fb is False and reasons == []

    # Psagot-like cy=+56.5px drift MUST trigger fallback
    bad_pp = {**good, "cy": 598.5}
    fb2, reasons2, _ = run_selfcal_full_ba.evaluate_selfcal_fallback(seed, bad_pp, 1.0, 1.0)
    assert fb2 is True and any("dcy" in r for r in reasons2)

    # Kfar-Saba-like tangential blowup p1=0.0045 MUST trigger fallback
    bad_p = {**good, "p1": 0.0045}
    fb3, reasons3, _ = run_selfcal_full_ba.evaluate_selfcal_fallback(seed, bad_p, 1.0, 1.0)
    assert fb3 is True and any("p1" in r for r in reasons3)

    # Kfar-Saba-like Flight 1 +6.5m floating sheet outlier detection
    spread, outliers = run_selfcal_full_ba.detect_z_outlier_flights({"F1": 6.8, "F2": 0.2, "F3": 0.1, "F4": 0.3}, max_spread_m=1.5)
    assert spread == pytest.approx(6.7, abs=0.01)
    assert outliers == ["F1"]


# ---------------------------------------------------------------------------
# Stages 6-8: Monolithic Fusion RAM Fallback & Tiled L0 Z-Drift Guard
# ---------------------------------------------------------------------------
def test_monolithic_fusion_ram_fallback_and_z_drift_guard():
    # 1500 shots @ 1280px -> load 1500 <= 2200 -> unified monolithic!
    use_tiled, load = run_openmvs_dense.should_use_tiled_fusion(1500, 1280, 0)
    assert use_tiled is False and load == 1500.0
    # 2400 shots @ 1280px -> load 2400 > 2200 -> RAM-safe tiled fallback!
    use_tiled2, load2 = run_openmvs_dense.should_use_tiled_fusion(2400, 1280, 0)
    assert use_tiled2 is True and load2 == 2400.0

    # Zero-mean Z-drift guard removes >= 0.15 m vertical bias
    v0 = np.zeros((100, 3), dtype=np.float32)
    v1 = v0.copy()
    v1[:, 2] = 0.25
    v_fix, st = tiled_refine.apply_zero_mean_z_drift_guard(v0, v1, max_abs_z_drift_m=0.15)
    assert st["z_drift_guard_triggered"] is True
    assert abs(st["z_drift_p50_after_m"]) < 1e-4


# ---------------------------------------------------------------------------
# Stages 8b-9: 2D Curved Undistort Mask, Edge Ramp, Grazing Weight & Pass-4 Rescue
# ---------------------------------------------------------------------------
def test_2d_undistort_valid_mask_and_pass4_neighbor_rescue(tmp_path):
    # Create synthetic undistorted image with 54 px bottom black bar (Psagot failure mode)
    W, H = 320, 180
    im = np.full((H, W, 3), 140, dtype=np.uint8)
    im[H - 54 :, :, :] = 0
    im[:, :12, :] = 0
    p = tmp_path / "view0.png"
    cv2.imwrite(str(p), im)

    mask, bdist, stats = texrecon_datacost.compute_undistort_valid_mask([p], W, H, erosion_px=10, n_sample=1)
    assert stats["leaked_black_px"] == 0
    assert stats["pure_black_tblr_px"][1] == 54
    assert not bool(mask[H - 54 :, :].any())
    # Eroded 10px strictly inside valid interior
    assert not bool(mask[H - 60, 160])
    assert bool(mask[90, 160])
    assert float(bdist[90, 160]) > 10.0

    # Pass-4 neighbor rescue: 2 triangles sharing edge (1,2), face 0 covered by view 0, face 1 unseen
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    valid_face = np.array([True, True])
    # Camera directly above (0.5, 0.5, 10) looking straight down (+Z_cam = -Z_world)
    R_w2c = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    cams = [{"focal": 200.0, "R_w2c": R_w2c, "C": np.array([0.5, 0.5, 10.0]), "rel_path": "view0.png"}]
    best_q = np.array([[10.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    best_v = np.array([[0, -1], [-1, -1]], dtype=np.int32)
    fb_q = np.zeros((2, 4), dtype=np.float32)
    fb_v = np.full((2, 4), -1, dtype=np.int32)

    p4 = texrecon_datacost.pass4_neighbor_label_rescue(
        verts, faces, valid_face, cams, W, H, best_q, best_v, fb_q, fb_v, valid_mask_2d=mask
    )
    assert p4["zero_view_initial"] == 1
    assert p4["rescued_pass4"] == 1
    assert int(fb_v[1, 0]) == 0
    assert float(fb_q[1, 0]) == pytest.approx(1e-3, rel=1e-3)


# ---------------------------------------------------------------------------
# Stage 11: 5 Automated Regression QA Gates
# ---------------------------------------------------------------------------
def test_unified_regression_gates_pass_and_catch_all_5_regressions(tmp_path):
    ws = tmp_path / "site"
    (ws / "odm_input" / "odm_texturing").mkdir(parents=True)
    (ws / "odm_input" / "odm_texturing" / "custom_datacost.stats.json").write_text(
        json.dumps({"undistort_valid_mask": {"leaked_black_px": 0}})
    )
    (ws / "stage1_sparse_gate.json").write_text(
        json.dumps({"gate": {"metrics": {"intrinsics_pp_drift_px": 8.5, "max_abs_tangential": 0.0005, "per_flight_dtm_z_spread_m": 0.35}}})
    )
    rep = {
        "dense_z_bimodality": {"dense_z_bimodality_frac": 0.002},
        "flythrough": {"keyframes_real_vs_rendered": {"ground_lap_retention_pct": 88.0}},
    }
    g_ok = mesh_quality.evaluate_unified_regression_gates(rep, workspace=ws)
    assert g_ok["passed"] is True and g_ok["failed_checks"] == []

    # Trigger all 5 regressions simultaneously (Psagot shingles + black leak + cy drift + Kfar Saba bimodal/Z spread)
    (ws / "odm_input" / "odm_texturing" / "custom_datacost.stats.json").write_text(
        json.dumps({"undistort_valid_mask": {"leaked_black_px": 420}})
    )
    (ws / "stage1_sparse_gate.json").write_text(
        json.dumps({"gate": {"metrics": {"intrinsics_pp_drift_px": 56.5, "max_abs_tangential": 0.0045, "per_flight_dtm_z_spread_m": 6.2}}})
    )
    rep_bad = {
        "dense_z_bimodality": {"dense_z_bimodality_frac": 0.045},
        "flythrough": {"keyframes_real_vs_rendered": {"ground_lap_retention_pct": 263.0}},
    }
    g_bad = mesh_quality.evaluate_unified_regression_gates(rep_bad, workspace=ws)
    assert g_bad["passed"] is False
    assert len(g_bad["failed_checks"]) == 6  # leak + pp + tang + z_spread + bimod + shingle
