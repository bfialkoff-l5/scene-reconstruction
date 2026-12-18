"""Unit tests for Stacking Win B: Pass-3 zero-hit rescue for unseen upward faces in `texrecon_datacost.py`."""
from __future__ import annotations

import math

import numpy as np
import pytest

from scene_recon.region.odm_v2 import texrecon_datacost as td

W = 1920
H = 1080
FOCAL = 2000.0


def _make_nadir_cam(cx: float, cy: float, cz: float, *, focal: float = FOCAL) -> dict:
    """Camera at (cx, cy, cz) looking straight down (-Z world -> +Z cam, +X -> +X, -Y -> +Y)."""
    R_w2c = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return {
        "rel_path": "cam.jpg",
        "focal": float(focal),
        "R_w2c": R_w2c,
        "C": np.array([cx, cy, cz], dtype=np.float64),
    }


def _make_lookat_cam(pos: tuple[float, float, float], target: tuple[float, float, float], *, focal: float = FOCAL) -> dict:
    """Camera at `pos` looking at `target` with world +Z roughly up (image -Y)."""
    C = np.array(pos, dtype=np.float64)
    tgt = np.array(target, dtype=np.float64)
    z_axis = tgt - C
    z_axis = z_axis / np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(z_axis, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # points downward in image (+v)
    R_w2c = np.vstack([x_axis, y_axis, z_axis])
    return {"rel_path": "cam.jpg", "focal": float(focal), "R_w2c": R_w2c, "C": C}


def _make_triangle(center: tuple[float, float, float], normal: tuple[float, float, float], radius: float) -> np.ndarray:
    """Build 3 vertices (3, 3) centered at `center` with exact unit outward normal `normal`."""
    c = np.array(center, dtype=np.float64)
    n = np.array(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, ref)
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    pts = [c + radius * (math.cos(a) * t1 + math.sin(a) * t2) for a in angles]
    return np.asarray(pts, dtype=np.float32)


def _assemble_mesh(tris: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.vstack(tris).astype(np.float32)
    n_f = len(tris)
    faces = np.arange(n_f * 3, dtype=np.int32).reshape(n_f, 3)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cents = ((v0 + v1 + v2) * np.float32(1.0 / 3.0)).astype(np.float32)
    raw_n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(raw_n, axis=1)
    valid_face = n_len > 1e-10
    normals = np.zeros_like(raw_n, dtype=np.float32)
    normals[valid_face] = (raw_n[valid_face] / n_len[valid_face, None]).astype(np.float32)
    return verts, faces, cents, normals, valid_face


def test_pass3_zero_regression_never_touches_faces_with_existing_views():
    """Faces with >= 1 Pass-1/2 unmasked or fallback view must have byte-for-byte identical costs/views."""
    # Face 0: already has 2 Pass-1/2 unmasked views
    # Face 1: already has 1 Pass-1/2 fallback view (0 unmasked)
    # Face 2: 0 Pass-1/2 views -> eligible for Pass 3
    tris = [
        _make_triangle((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.5),
        _make_triangle((2.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.5),
        _make_triangle((4.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.5),
    ]
    verts, faces, cents, normals, valid_face = _assemble_mesh(tris)

    # Ideal close-up nadir camera looking straight at all 3 faces (would vastly beat Face 0 & 1's existing q!)
    cams = [_make_nadir_cam(2.0, 0.0, 20.0)]

    best_q = np.zeros((3, 6), dtype=np.float32)
    best_v = np.full((3, 6), -1, dtype=np.int32)
    fb_q = np.zeros((3, 4), dtype=np.float32)
    fb_v = np.full((3, 4), -1, dtype=np.int32)

    # Seed Face 0 (unmasked) and Face 1 (fallback) with tiny existing qualities
    best_q[0, :2] = [0.0123, 0.0081]
    best_v[0, :2] = [7, 11]
    fb_q[1, 0] = 0.0055
    fb_v[1, 0] = 19

    # Baseline normalized output before Pass 3
    base_fids, base_vids, base_costs, _ = td.normalize_potts_costs(best_q, best_v, fb_q, fb_v)
    best_q_before = best_q.copy()
    best_v_before = best_v.copy()
    fb_q_before = fb_q.copy()
    fb_v_before = fb_v.copy()

    stats = td.pass3_zero_hit_rescue_faces(
        verts,
        faces,
        cents,
        normals,
        valid_face,
        cams,
        W,
        H,
        best_q,
        best_v,
        fb_q,
        fb_v,
        render_depth_fn=lambda _vi, _cam: np.full((H, W), 20.0, dtype=np.float32),
    )

    assert stats["eligible_unseen_upward"] == 1
    assert stats["rescued_unmasked"] == 1
    assert stats["rescued_fallback"] == 0
    assert stats["rescued_total"] == 1

    # Byte-for-byte identical arrays for Face 0 and Face 1
    assert best_q[:2].tobytes() == best_q_before[:2].tobytes()
    assert best_v[:2].tobytes() == best_v_before[:2].tobytes()
    assert fb_q[:2].tobytes() == fb_q_before[:2].tobytes()
    assert fb_v[:2].tobytes() == fb_v_before[:2].tobytes()

    # Byte-for-byte identical normalized SPT records for Face 0 and Face 1
    after_fids, after_vids, after_costs, _ = td.normalize_potts_costs(best_q, best_v, fb_q, fb_v)
    m01 = np.isin(after_fids, [0, 1])
    assert after_fids[m01].tobytes() == base_fids.tobytes()
    assert after_vids[m01].tobytes() == base_vids.tobytes()
    assert after_costs[m01].tobytes() == base_costs.tobytes()

    # Face 2 WAS rescued by view 0
    m2 = after_fids == 2
    assert list(after_vids[m2]) == [0]
    assert float(after_costs[m2][0]) == pytest.approx(0.0, abs=1e-6)


def test_pass3_rescues_grazing_near_border_subpixel_and_prop_fallback():
    """Grazing (86-88 deg), near-border (2 px), subpixel-sliver, and prop-corner upward faces are rescued."""
    # Camera 0 at origin looking down -Z from z=100 m
    cam0 = _make_nadir_cam(0.0, 0.0, 100.0, focal=FOCAL)

    # Face 0: Grazing 86.5 deg (tilted plane, normal has nz = cos(86.5 deg) = 0.061 > 0.05!)
    # View ray from (0,0,0) to (0,0,100) is +Z, so cos_theta = nz = cos(86.5 deg) -> fails Pass 1/2 (85 deg)!
    ang0 = math.radians(86.5)
    n0 = (math.sin(ang0), 0.0, math.cos(ang0))
    tri_graz865 = _make_triangle((0.0, 0.0, 0.0), n0, radius=0.5)

    # Face 1: Grazing 88.0 deg (still upward: tilt along X with nz=0.95 and camera oblique at 88.0 deg)
    # Better: put Face 1 flat (nz=1.0) at x=300 m, viewed by oblique cam1 at (0, 0, 10.48 m) -> angle = 88.0 deg!
    tri_graz880 = _make_triangle((300.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.5)
    cam1 = _make_lookat_cam((0.0, 0.0, 300.0 * math.tan(math.radians(2.0))), (300.0, 0.0, 0.0), focal=FOCAL)

    # Face 2: Near-border at u = 2.0 px in cam0 (fails Pass 1/2 4 px margin, passes Pass 3 1 px margin!)
    # For cam0 at (0,0,100), z_cam=100: u = 2000 * x / 100 + 960 = 20 * x + 960 => u=2.0 -> x = -47.9 m
    tri_border2px = _make_triangle((-47.9, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.02)

    # Face 3: Tiny subpixel sliver (<0.01 px^2) at center of cam0, sitting on outer-rim empty depth (z_buf = 0.0)
    tri_subpixel_rim = _make_triangle((5.0, 5.0, 0.0), (0.0, 0.0, 1.0), radius=0.002)

    # Face 4: Upward grazing (87.0 deg) face landing ONLY inside TL propeller corner (u=100, v=100) of cam0
    # Compute exact unit normal at 87.0 deg to the view ray from (-43, 22, 0) to cam0=(0, 0, 100) with nz > 0.05!
    p4 = np.array([-43.0, 22.0, 0.0], dtype=np.float64)
    ray4 = cam0["C"] - p4
    ray4 = ray4 / np.linalg.norm(ray4)
    perp4 = np.cross(ray4, np.array([1.0, 0.0, 0.0]))
    if perp4[2] < 0:
        perp4 = -perp4
    perp4 = perp4 / np.linalg.norm(perp4)
    ang4 = math.radians(87.0)
    n4 = math.cos(ang4) * ray4 + math.sin(ang4) * perp4
    assert n4[2] > 0.05
    tri_prop_only = _make_triangle((-43.0, 22.0, 0.0), tuple(n4), radius=0.1)

    tris = [tri_graz865, tri_graz880, tri_border2px, tri_subpixel_rim, tri_prop_only]
    verts, faces, cents, normals, valid_face = _assemble_mesh(tris)
    cams = [cam0, cam1]

    # Verify NONE of Faces 0..2 or 4 would pass Pass 1/2 `_project_and_score` (cos_min=cos(85 deg), margin=4.0)
    cos85 = math.cos(math.radians(85.0))
    for cam in cams:
        unm_f, _, _, msk_f, _ = td._project_and_score(
            np.array([0, 1, 2, 4], dtype=np.int32),
            verts,
            faces,
            cents,
            normals,
            cam["R_w2c"],
            cam["C"],
            cam["focal"],
            W,
            H,
            None,
            cos_min=cos85,
            angle_power=1.4,
            sharpness_weight=0.0,
            margin=4.0,
            prop_tl_x=390.0,
            prop_tl_y=345.0,
            prop_tr_x=390.0,
            prop_tr_y=345.0,
            bottom_margin=22.0,
            vignette_strength=0.1,
        )
        assert len(unm_f) == 0 and len(msk_f) == 0

    best_q = np.zeros((len(tris), 6), dtype=np.float32)
    best_v = np.full((len(tris), 6), -1, dtype=np.int32)
    fb_q = np.zeros((len(tris), 4), dtype=np.float32)
    fb_v = np.full((len(tris), 4), -1, dtype=np.int32)

    # Synthetic depth buffers:
    # - cam0: 100.0 m everywhere EXCEPT at subpixel rim pixel (x=5, y=5 -> u=1060, v=440) where z_buf = 0.0 (rim!)
    # - cam1: 298.5 m everywhere (1.5 m closer than 300.18 m centroid depth -> tests grazing-slope tolerance!)
    def fake_depth(vi: int, _cam: dict) -> np.ndarray:
        if vi == 0:
            dep = np.full((H, W), 100.0, dtype=np.float32)
            dep[438:443, 1058:1063] = 0.0
            return dep
        return np.full((H, W), 298.5, dtype=np.float32)

    stats = td.pass3_zero_hit_rescue_faces(
        verts,
        faces,
        cents,
        normals,
        valid_face,
        cams,
        W,
        H,
        best_q,
        best_v,
        fb_q,
        fb_v,
        render_depth_fn=fake_depth,
    )

    assert stats["eligible_unseen_upward"] == 5
    assert stats["rescued_unmasked"] == 4  # Faces 0, 1, 2, 3
    assert stats["rescued_fallback"] == 1  # Face 4 (prop corner only)
    assert stats["rescued_total"] == 5

    fids, vids, costs, counts = td.normalize_potts_costs(best_q, best_v, fb_q, fb_v)
    assert counts["covered_unmasked_faces"] == 4
    assert counts["covered_fallback_faces"] == 1

    # Check each rescued face got the expected view & cost regime
    assert 0 in vids[fids == 0]  # grazing 86.5 deg rescued by cam0
    assert 1 in vids[fids == 1]  # grazing 88.0 deg rescued by cam1 despite 1.5m slope depth offset
    assert 0 in vids[fids == 2]  # 2 px border face rescued by cam0
    assert 0 in vids[fids == 3]  # subpixel sliver at empty z_buf=0.0 rim rescued by cam0
    assert list(vids[fids == 4]) == [0]  # prop-corner-only face rescued into soft-fallback
    assert 0.984 <= float(costs[fids == 4][0]) <= 0.996


def test_pass3_rejects_occluded_out_of_frustum_extreme_grazing_and_downward_faces():
    """Occluded, out-of-frustum, >88.5 deg grazing, backfacing, and downward (nz<=0.05) faces must NOT be rescued."""
    cam0 = _make_nadir_cam(0.0, 0.0, 100.0, focal=FOCAL)

    # Face 0: Truly occluded upward face at z=0 (z_cam=100 m), foreground canopy occluder at z_buf = 92.0 m (8 m closer!)
    tri_occluded = _make_triangle((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.5)

    # Face 1: Out-of-frustum upward face (u = -20 px -> x = -49 m)
    tri_out_of_frustum = _make_triangle((-49.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.2)

    # Face 2: Behind camera (z = 120 m > cam z = 100 m -> z_cam = -20 m)
    tri_behind_cam = _make_triangle((0.0, 0.0, 120.0), (0.0, 0.0, 1.0), radius=0.5)

    # Face 3: Extreme grazing 89.2 deg (> 88.5 deg cutoff), upward (nz = 1.0) viewed obliquely by cam1
    tri_extreme_graz = _make_triangle((300.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius=0.5)
    cam1 = _make_lookat_cam((0.0, 0.0, 300.0 * math.tan(math.radians(0.8))), (300.0, 0.0, 0.0), focal=FOCAL)

    # Face 4: Downward-facing (nz = -1.0 <= 0.05) directly in front of cam0 & unoccluded
    tri_downward = _make_triangle((5.0, 0.0, 0.0), (0.0, 0.0, -1.0), radius=0.5)

    # Face 5: Near-vertical / barely-upward wall with nz = 0.04 <= 0.05, facing cam2 directly & unoccluded
    tri_low_nz = _make_triangle((10.0, 0.0, 0.0), (-math.sqrt(1.0 - 0.04 * 0.04), 0.0, 0.04), radius=0.5)
    cam2 = _make_lookat_cam((-20.0, 0.0, 1.0), (10.0, 0.0, 0.0), focal=FOCAL)

    # Face 6: Backfacing upward hillside (nz = 0.5, nx = +0.866) viewed from the left by cam2 (cos_theta < 0)
    tri_backfacing = _make_triangle((10.0, 5.0, 0.0), (math.sqrt(0.75), 0.0, 0.5), radius=0.5)

    # Face 7: Degenerate zero-area upward face
    tri_degenerate = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)

    tris = [
        tri_occluded,
        tri_out_of_frustum,
        tri_behind_cam,
        tri_extreme_graz,
        tri_downward,
        tri_low_nz,
        tri_backfacing,
        tri_degenerate,
    ]
    verts, faces, cents, normals, valid_face = _assemble_mesh(tris)
    cams = [cam0, cam1, cam2]

    best_q = np.zeros((len(tris), 6), dtype=np.float32)
    best_v = np.full((len(tris), 6), -1, dtype=np.int32)
    fb_q = np.zeros((len(tris), 4), dtype=np.float32)
    fb_v = np.full((len(tris), 4), -1, dtype=np.int32)

    def fake_depth(vi: int, _cam: dict) -> np.ndarray:
        if vi == 0:
            # Foreground occluder 8 m closer than Face 0 (z_cam=100 m) -> blocks Face 0!
            return np.full((H, W), 92.0, dtype=np.float32)
        if vi == 1:
            return np.full((H, W), 300.0, dtype=np.float32)
        # cam2 sees Face 5 unoccluded at ~30 m, Face 0 occluded at 5 m
        return np.full((H, W), 5.0, dtype=np.float32)

    stats = td.pass3_zero_hit_rescue_faces(
        verts,
        faces,
        cents,
        normals,
        valid_face,
        cams,
        W,
        H,
        best_q,
        best_v,
        fb_q,
        fb_v,
        render_depth_fn=fake_depth,
    )

    # Only valid upward faces (0, 1, 2, 3, 6) are eligible; downward (4), low-nz (5), degenerate (7) excluded up front
    assert stats["eligible_unseen_upward"] == 5
    assert stats["rescued_unmasked"] == 0
    assert stats["rescued_fallback"] == 0
    assert stats["rescued_total"] == 0
    assert np.all(best_q == 0.0)
    assert np.all(fb_q == 0.0)


def test_pass3_prefers_unmasked_view_over_prop_masked_view():
    """When a zero-hit upward face has both an unmasked Pass-3 view and a prop-corner Pass-3 view, unmasked wins."""
    # Place grazing upward face at (-43, 22, 0) -> inside TL prop corner of cam0, clean center of cam1
    ang = math.radians(86.5)
    n = (math.sin(ang), 0.0, math.cos(ang))
    tri = _make_triangle((-43.0, 22.0, 0.0), n, radius=0.1)
    verts, faces, cents, normals, valid_face = _assemble_mesh([tri])

    cam0_prop = _make_nadir_cam(0.0, 0.0, 100.0, focal=FOCAL)  # projects to (100, 100) -> TL prop corner
    cam1_clean = _make_nadir_cam(-43.0, 22.0, 100.0, focal=FOCAL)  # projects to (960, 540) -> clean center

    best_q = np.zeros((1, 6), dtype=np.float32)
    best_v = np.full((1, 6), -1, dtype=np.int32)
    fb_q = np.zeros((1, 4), dtype=np.float32)
    fb_v = np.full((1, 4), -1, dtype=np.int32)

    stats = td.pass3_zero_hit_rescue_faces(
        verts,
        faces,
        cents,
        normals,
        valid_face,
        [cam0_prop, cam1_clean],
        W,
        H,
        best_q,
        best_v,
        fb_q,
        fb_v,
        render_depth_fn=lambda _vi, _cam: np.full((H, W), 100.0, dtype=np.float32),
    )

    assert stats["rescued_unmasked"] == 1
    assert stats["rescued_fallback"] == 0
    fids, vids, costs, counts = td.normalize_potts_costs(best_q, best_v, fb_q, fb_v)
    assert counts["covered_unmasked_faces"] == 1
    assert counts["covered_fallback_faces"] == 0
    assert list(vids) == [1]  # clean cam1 emitted, prop cam0 omitted
    assert float(costs[0]) == pytest.approx(0.0, abs=1e-6)


def test_pass3_cli_defaults_and_disable_flag():
    ap = td.build_arg_parser()
    args = ap.parse_args(["--mesh", "m.ply", "--out-spt", "o.spt"])
    assert args.pass3_zero_hit_rescue is True
    assert args.pass3_max_angle_deg == pytest.approx(88.5)
    assert args.pass3_border_margin == pytest.approx(1.0)
    assert args.pass3_min_nz == pytest.approx(0.05)

    args_off = ap.parse_args(
        [
            "--mesh", "m.ply",
            "--out-spt", "o.spt",
            "--no-pass3-zero-hit-rescue",
            "--pass3-max-angle-deg", "88.0",
            "--pass3-border-margin", "1.5",
            "--pass3-min-nz", "0.10",
        ]
    )
    assert args_off.pass3_zero_hit_rescue is False
    assert args_off.pass3_max_angle_deg == pytest.approx(88.0)
    assert args_off.pass3_border_margin == pytest.approx(1.5)
    assert args_off.pass3_min_nz == pytest.approx(0.10)
