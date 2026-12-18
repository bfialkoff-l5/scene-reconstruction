"""Unit tests for 3D mesh, dense point-cloud attrition, hole census, and sharpness metrics."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from scene_recon.region.odm_v2 import mesh_quality as mq
from scene_recon.region.odm_v2 import flythrough_quality as fq


def _write_binary_ply_points(
    path: Path,
    pts: np.ndarray,
    *,
    views: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
) -> None:
    n = len(pts)
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float32 x",
        "property float32 y",
        "property float32 z",
    ]
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if rgb is not None:
        lines += ["property uint8 red", "property uint8 green", "property uint8 blue"]
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if views is not None:
        lines += ["property uint8 views"]
        fields += [("views", "u1")]
    lines.append("end_header")
    dt = np.dtype(fields)
    buf = np.zeros(n, dtype=dt)
    buf["x"] = pts[:, 0]
    buf["y"] = pts[:, 1]
    buf["z"] = pts[:, 2]
    if rgb is not None:
        buf["red"] = rgb[:, 0]
        buf["green"] = rgb[:, 1]
        buf["blue"] = rgb[:, 2]
    if views is not None:
        buf["views"] = views
    with path.open("wb") as fh:
        fh.write(("\n".join(lines) + "\n").encode("ascii"))
        fh.write(buf.tobytes())


def _write_binary_ply_mesh(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    hdr = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(verts)}",
            "property float32 x",
            "property float32 y",
            "property float32 z",
            f"element face {len(faces)}",
            "property list uint8 uint32 vertex_indices",
            "end_header",
            "",
        ]
    )
    v_buf = np.asarray(verts, dtype="<f4")
    f_dt = np.dtype([("n", "u1"), ("v0", "<u4"), ("v1", "<u4"), ("v2", "<u4")])
    f_buf = np.zeros(len(faces), dtype=f_dt)
    f_buf["n"] = 3
    f_buf["v0"] = faces[:, 0]
    f_buf["v1"] = faces[:, 1]
    f_buf["v2"] = faces[:, 2]
    with path.open("wb") as fh:
        fh.write(hdr.encode("ascii"))
        fh.write(v_buf.tobytes())
        fh.write(f_buf.tobytes())


def _make_grid_mesh(
    nx: int,
    ny: int,
    step: float,
    z_fn,
    *,
    drop_cell_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a regular triangulated terrain surface with optional dropped quads (holes)."""
    xs = np.arange(nx + 1, dtype=np.float32) * step
    ys = np.arange(ny + 1, dtype=np.float32) * step
    xx, yy = np.meshgrid(xs, ys)
    zz = z_fn(xx, yy).astype(np.float32)
    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    faces = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            if drop_cell_fn is not None and drop_cell_fn(i, j):
                continue
            v00 = j * stride + i
            v10 = v00 + 1
            v01 = (j + 1) * stride + i
            v11 = v01 + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    return verts, np.asarray(faces, dtype=np.int32)


def test_ply_point_and_mesh_roundtrip(tmp_path):
    pts = np.array([[0.0, 0.0, 100.0], [1.0, 2.0, 105.0], [3.0, 4.0, 101.0]], dtype=np.float32)
    rgb = np.array([[20, 180, 30], [120, 110, 100], [10, 200, 20]], dtype=np.uint8)
    views = np.array([4, 2, 7], dtype=np.uint8)
    p_pts = tmp_path / "pts.ply"
    _write_binary_ply_points(p_pts, pts, views=views, rgb=rgb)

    chunks = list(mq.iter_ply_vertex_chunks(p_pts, chunk_size=2))
    assert sum(len(c) for c in chunks) == 3
    all_v = np.concatenate(chunks)
    assert np.allclose(all_v["z"], [100.0, 105.0, 101.0])
    assert list(all_v["views"]) == [4, 2, 7]

    verts, faces = _make_grid_mesh(4, 4, 1.0, lambda x, y: np.full_like(x, 100.0))
    p_mesh = tmp_path / "mesh.ply"
    _write_binary_ply_mesh(p_mesh, verts, faces)
    v2, f2 = mq.read_ply_mesh(p_mesh)
    assert v2.shape == verts.shape
    assert f2.shape == faces.shape
    assert np.array_equal(f2, faces)


def test_hole_census_and_underground_balloon_exclusion():
    """Verify 2D hole census detects an exact 4m x 4m interior hole AND ignores an underground Poisson balloon beneath it."""
    # 40m x 40m flat ground at z=100, with a 6m x 6m canopy patch at (20..26, 20..26) at z=106
    # Punch a 4m x 4m hole in the middle of the canopy (21..25, 21..25), and place an underground balloon at z=50 under the hole!
    def z_fn(x, y):
        z = np.full_like(x, 100.0)
        z[(x >= 18.0) & (x <= 28.0) & (y >= 18.0) & (y <= 28.0)] = 106.0
        return z

    def hole_fn(i, j):
        return (21 <= i < 25) and (21 <= j < 25)

    verts, faces = _make_grid_mesh(40, 40, 1.0, z_fn, drop_cell_fn=hole_fn)

    # Append a giant underground balloon triangle at z=50 covering the hole
    n_orig = len(verts)
    balloon_v = np.array([[20.0, 20.0, 50.0], [26.0, 20.0, 50.0], [23.0, 26.0, 50.0]], dtype=np.float32)
    verts_b = np.vstack([verts, balloon_v])
    faces_b = np.vstack([faces, np.array([[n_orig, n_orig + 1, n_orig + 2]], dtype=np.int32)])

    grid = {"x0": 0.0, "y0": 0.0, "res": 0.5, "nx": 80, "ny": 80}
    local_ground = np.full((80, 80), 100.0, dtype=np.float32)

    rast = mq.rasterize_mesh_to_grid(verts_b, faces_b, grid, local_ground_z=local_ground)
    assert rast["n_faces_underground"] == 1

    # Core mask: inset 5m from 40m boundary -> cells [10..70, 10..70]
    core_mask = np.zeros((80, 80), dtype=bool)
    core_mask[10:70, 10:70] = True
    canopy_mask = np.zeros((80, 80), dtype=bool)
    canopy_mask[36:56, 36:56] = True  # [18m..28m]
    ground_mask = core_mask & (~canopy_mask)

    holes = mq.compute_hole_census(
        rast["covered"], core_mask, canopy_mask, ground_mask, grid, np.array([660000.0, 3490000.0, 0.0])
    )
    # The 4m x 4m hole (minus boundary vertex touch) must be clearly detected as a canopy hole!
    assert holes["hole_count_ge_2m2"] == 1
    assert holes["largest_hole_m2"] >= 9.0
    assert holes["canopy_hole_area_m2"] == holes["total_hole_area_m2"]
    assert holes["ground_hole_area_m2"] == 0.0
    assert holes["top_10_holes"][0]["zone"] == "canopy"

    # Topology must report underground balloon face & boundary edges around the hole
    topo = mq.compute_mesh_topology(
        verts_b, faces_b, grid=grid, canopy_mask=canopy_mask, ground_mask=ground_mask, local_ground_z=local_ground
    )
    assert topo["underground_balloon"]["faces"] == 1
    assert topo["n_boundary_edges"] > 160  # outer rim (160) + inner hole rim (16) + balloon (3)


def test_end_to_end_workspace_attrition_and_texrecon_unseen_face_detection(tmp_path):
    """End-to-end synthetic workspace test verifying:
      - OpenMVS -20 canopy point loss is measured separately from ground
      - texrecon dropping unseen faces creates a measurable delta between untextured & textured holes
      - UV cm/texel density & markdown baseline comparison work cleanly.
    """
    ws = tmp_path / "site_a"
    odm = ws / "odm_input"
    (odm / "opensfm" / "undistorted" / "openmvs").mkdir(parents=True)
    (odm / "odm_filterpoints").mkdir(parents=True)
    (odm / "odm_meshing").mkdir(parents=True)
    (odm / "odm_texturing").mkdir(parents=True)
    (odm / "odm_georeferencing").mkdir(parents=True)
    (odm / "odm_georeferencing" / "odm_georeferencing_model_geo.txt").write_text("WGS84 UTM 36N\n664000 3492000\n")

    # 30m x 30m flat terrain (z=100) + a 6m x 6m tree canopy (12..18, 12..18, z=105..108)
    rng = np.random.default_rng(7)
    gx = rng.uniform(0.0, 30.0, 8000)
    gy = rng.uniform(0.0, 30.0, 8000)
    gz = np.full(8000, 100.0) + rng.normal(0, 0.05, 8000)
    g_rgb = np.tile(np.array([[150, 140, 120]], dtype=np.uint8), (8000, 1))
    g_views = np.full(8000, 6, dtype=np.uint8)

    cx = rng.uniform(12.0, 18.0, 4000)
    cy = rng.uniform(12.0, 18.0, 4000)
    cz = rng.uniform(104.0, 108.0, 4000)
    c_rgb = np.tile(np.array([[30, 160, 40]], dtype=np.uint8), (4000, 1))
    c_views = np.full(4000, 2, dtype=np.uint8)

    raw_pts = np.column_stack([np.concatenate([gx, cx]), np.concatenate([gy, cy]), np.concatenate([gz, cz])]).astype(np.float32)
    raw_rgb = np.vstack([g_rgb, c_rgb])
    raw_views = np.concatenate([g_views, c_views])
    _write_binary_ply_points(odm / "opensfm/undistorted/openmvs/scene_dense.ply", raw_pts, views=raw_views, rgb=raw_rgb)

    # Filtered (-20): keeps 95% of ground, drops 50% of canopy!
    keep = np.zeros(len(raw_pts), dtype=bool)
    keep[:7600] = True
    keep[8000:10000] = True
    _write_binary_ply_points(
        odm / "opensfm/undistorted/openmvs/scene_dense_dense_filtered.ply",
        raw_pts[keep],
        views=raw_views[keep],
        rgb=raw_rgb[keep],
    )
    _write_binary_ply_points(
        odm / "odm_filterpoints/point_cloud.ply",
        raw_pts[keep],
        views=raw_views[keep],
        rgb=raw_rgb[keep],
    )

    # Untextured mesh: completely closed!
    def z_fn(x, y):
        z = np.full_like(x, 100.0)
        z[(x >= 12.0) & (x <= 18.0) & (y >= 12.0) & (y <= 18.0)] = 107.0
        return z

    verts, faces = _make_grid_mesh(30, 30, 1.0, z_fn)
    _write_binary_ply_mesh(odm / "odm_meshing/odm_mesh.ply", verts, faces)

    # Textured OBJ: drops faces inside canopy [13..17, 13..17] (simulating texrecon unseen-face deletion!)
    tex_path = odm / "odm_texturing" / "atlas0.png"
    tex_img = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)
    cv2.imwrite(str(tex_path), tex_img)
    (odm / "odm_texturing" / "model.mtl").write_text("newmtl mat0\nmap_Kd atlas0.png\n")

    obj_lines = ["mtllib model.mtl", "usemtl mat0"]
    for v in verts:
        obj_lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
        obj_lines.append(f"vt {v[0] / 30.0:.5f} {v[1] / 30.0:.5f}")
    _, faces_tex = _make_grid_mesh(30, 30, 1.0, z_fn, drop_cell_fn=lambda i, j: (13 <= i < 17) and (13 <= j < 17))
    for f in faces_tex:
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        obj_lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    (odm / "odm_texturing" / "odm_textured_model_geo.obj").write_text("\n".join(obj_lines) + "\n")

    rep = mq.evaluate_workspace(ws, grid_res_m=0.5, save_maps=False)

    # Verify stage attrition caught the ~50% canopy loss vs ~5% ground loss
    assert rep["attrition_deltas"]["openmvs_m20_lost_canopy_pct"] == pytest.approx(50.0, abs=5.0)
    assert rep["attrition_deltas"]["openmvs_m20_lost_ground_pct"] == pytest.approx(5.0, abs=3.0)

    # Verify texrecon unseen-face deletion delta was caught!
    assert rep["attrition_deltas"]["texrecon_faces_dropped"] == len(faces) - len(faces_tex)
    assert rep["meshes"]["untextured_3d"]["holes"]["total_hole_area_m2"] == 0.0
    assert rep["meshes"]["textured_3d"]["holes"]["total_hole_area_m2"] >= 9.0
    assert rep["attrition_deltas"]["share_of_textured_holes_caused_by_texrecon_pct"] == pytest.approx(100.0, abs=1.0)

    # Verify UV texel density computed cleanly (~30m / 256px = ~11.7 cm/texel)
    assert rep["texture_uv_atlas"]["n_atlases"] == 1
    assert rep["texture_uv_atlas"]["texel_density_ground"]["median_cm_per_texel"] == pytest.approx(11.7, abs=2.0)

    # Verify Markdown report & baseline diff formatting
    md = mq.format_markdown_report(rep, baseline=rep)
    assert "| Baseline | Current | Delta |" in md
    assert "texrecon dropped unseen faces" in md


def test_flythrough_helpers_nvm_and_look_at(tmp_path):
    nvm = tmp_path / "test.nvm"
    # Identity rotation quaternion (1, 0, 0, 0)
    nvm.write_text("NVM_V3\n\n1\nimages/f001.tif 2000.0 1 0 0 0 10.0 20.0 150.0 0 0\n")
    cams = fq.parse_nvm_cameras(nvm)
    assert len(cams) == 1
    assert cams[0]["focal"] == pytest.approx(2000.0)
    assert np.allclose(cams[0]["R_w2c"], np.eye(3))
    assert np.allclose(cams[0]["C"], [10.0, 20.0, 150.0])

    R = fq.look_at_w2c(np.array([0.0, 0.0, 50.0]), np.array([50.0, 0.0, 0.0]))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9)
    # Forward axis (row 2) points +X and -Z
    assert R[2, 0] > 0.5 and R[2, 2] < -0.5


def test_topology_edge_plunge_double_sheet_and_huge_triangles():
    """Verify edge_plunge catches downward plunges, flipped normals, buried core double-sheets, and >5m triangles."""
    # Base 20m x 20m flat upward-facing ground at z=100 (CCW winding -> +Z normal)
    verts, faces = _make_grid_mesh(20, 20, 1.0, lambda x, y: np.full_like(x, 100.0))
    n0 = len(verts)

    extra_v = []
    extra_f = []

    # 1. Buried internal double-sheet inside core [4..16, 4..16] at z=99.0 (cz >= ground - 2m):
    #    a 3m x 3m downward-facing sheet (CW winding -> -Z normal, projected XY area = 9 m², max_edge = 4.24m <= 5m)
    #    plus an extra 2m x 2m upward-facing sheet (projected XY area = 4 m², max_edge = 2.83m <= 5m)
    base = n0
    extra_v.extend([
        [6.0, 6.0, 99.0], [9.0, 6.0, 99.0], [9.0, 9.0, 99.0], [6.0, 9.0, 99.0],
    ])
    # Downward normals: (0, 2, 1) and (0, 3, 2)
    extra_f.extend([(base, base + 2, base + 1), (base, base + 3, base + 2)])
    base += 4
    extra_v.extend([
        [11.0, 6.0, 99.5], [13.0, 6.0, 99.5], [13.0, 8.0, 99.5], [11.0, 8.0, 99.5],
    ])
    extra_f.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    base += 4

    # 2. Deep extrapolated skirt plunging 40m below ground (z=60) with a huge >5m triangle (8m x 8m)
    extra_v.extend([
        [0.0, 0.0, 60.0], [8.0, 0.0, 60.0], [0.0, 8.0, 60.0],
    ])
    extra_f.append((base, base + 1, base + 2))
    base += 3

    # 3. Medium underground triangle 10m below ground (z=90), 2m x 2m
    extra_v.extend([
        [1.0, 1.0, 90.0], [3.0, 1.0, 90.0], [1.0, 3.0, 90.0],
    ])
    extra_f.append((base, base + 1, base + 2))

    all_v = np.vstack([verts, np.asarray(extra_v, dtype=np.float32)])
    all_f = np.vstack([faces, np.asarray(extra_f, dtype=np.int32)])

    grid = {"x0": 0.0, "y0": 0.0, "res": 0.5, "nx": 40, "ny": 40}
    local_ground = np.full((40, 40), 100.0, dtype=np.float32)
    core_mask = np.zeros((40, 40), dtype=bool)
    core_mask[8:32, 8:32] = True  # [4m..16m] -> 12m x 12m = 144 m²

    topo = mq.compute_mesh_topology(
        all_v, all_f, grid=grid, local_ground_z=local_ground, core_mask=core_mask
    )
    ep = topo["edge_plunge"]

    # Deepest face is at z=60 -> min_z_below_ground_m == -40.0
    assert ep["min_z_below_ground_m"] == pytest.approx(-40.0, abs=0.05)
    assert ep["plunge_depth_below_ground_p01_m"] <= 0.0

    # Below-5m faces: 32 m² (at z=60) + 2 m² (at z=90) = 34 m² = 0.0034 ha
    total_area = 400.0 + 9.0 + 4.0 + 32.0 + 2.0
    assert ep["faces_below_ground_5m_area_ha"] == pytest.approx(34.0 / 1e4, abs=1e-4)
    assert ep["faces_below_ground_5m_area_pct"] == pytest.approx(100.0 * 34.0 / total_area, abs=0.05)
    # Below-25m face: only the 32 m² triangle at z=60
    assert ep["faces_below_ground_25m_area_pct"] == pytest.approx(100.0 * 32.0 / total_area, abs=0.05)

    # Downward-normal faces: exactly 2 faces (total 9 m²)
    assert ep["downward_normal_face_pct"] == pytest.approx(100.0 * 2.0 / len(all_f), abs=0.01)
    assert ep["downward_normal_area_pct"] == pytest.approx(100.0 * 9.0 / total_area, abs=0.05)

    # Core double-sheet ratios over 144 m² core:
    # Upward: 144 m² base + 4 m² extra = 148 / 144 ≈ 1.0278
    # Downward: 9 m² buried sheet / 144 == 0.0625
    assert ep["double_sheet_core_upward_ratio"] == pytest.approx(148.0 / 144.0, abs=0.01)
    assert ep["double_sheet_core_downward_ratio"] == pytest.approx(9.0 / 144.0, abs=0.01)

    # Huge triangle (>5m max edge): only the 8m x 8m right triangle (hypotenuse = 8*sqrt(2) ≈ 11.314m, area = 32 m²)
    assert ep["huge_triangle_area_pct"] == pytest.approx(100.0 * 32.0 / total_area, abs=0.05)
    assert ep["max_edge_m"] == pytest.approx(8.0 * np.sqrt(2.0), abs=0.01)

    # Backward compatibility: existing underground_balloon keys remain intact
    assert topo["underground_balloon"]["faces"] == 2
    assert "vertex_pct" in topo["underground_balloon"]


def test_uv_unseen_core_upward_shards_and_seen_texel_density(tmp_path):
    """Verify unseen flat 0.5 px² shard detection and seen-core-upward texel density (>15cm / >25cm area %)."""
    tex_path = tmp_path / "atlas0.png"
    rng = np.random.default_rng(11)
    cv2.imwrite(str(tex_path), rng.integers(40, 220, size=(1000, 1000, 3), dtype=np.uint8))

    # Build 5 synthetic triangles on a 20m x 20m grid (core = [4..16, 4..16], ground z=100):
    # T0: in-core, upward, z=100, 3D area=1.0 m², UV area=100 px² -> 10.0 cm/texel (seen, crisp)
    # T1: in-core, upward, z=100, 3D area=2.0 m², UV area=50 px²  -> 20.0 cm/texel (seen, >15cm, <=25cm)
    # T2: in-core, upward, z=100, 3D area=1.0 m², UV area=11.111 px² -> 30.0 cm/texel (seen, >25cm)
    # T3: in-core, upward, z=100, 3D area=4.0 m², UV area=0.5 px² -> UNSEEN flat shard!
    # T4: in-core, DOWNWARD, z=100, 3D area=4.0 m², UV area=0.5 px² -> unseen, NOT upward (excluded from unseen_core_upward)
    # T5: in-core, upward, z=90 (below ground-2m), 3D area=4.0 m², UV area=0.5 px² -> unseen, below ground (excluded from unseen_core_upward)
    verts = np.array([
        # T0 (area = 0.5 * 2 * 1 = 1.0 m²)
        [6.0, 6.0, 100.0], [8.0, 6.0, 100.0], [6.0, 7.0, 100.0],
        # T1 (area = 0.5 * 2 * 2 = 2.0 m²)
        [8.0, 6.0, 100.0], [10.0, 6.0, 100.0], [8.0, 8.0, 100.0],
        # T2 (area = 0.5 * 2 * 1 = 1.0 m²)
        [10.0, 6.0, 100.0], [12.0, 6.0, 100.0], [10.0, 7.0, 100.0],
        # T3 (area = 0.5 * 4 * 2 = 4.0 m²)
        [6.0, 10.0, 100.0], [10.0, 10.0, 100.0], [6.0, 12.0, 100.0],
        # T4 (downward, area = 4.0 m²)
        [6.0, 10.0, 100.0], [6.0, 12.0, 100.0], [10.0, 10.0, 100.0],
        # T5 (below ground at z=90, area = 4.0 m²)
        [10.0, 10.0, 90.0], [14.0, 10.0, 90.0], [10.0, 12.0, 90.0],
    ], dtype=np.float32)

    # Atlas is 1000x1000, so UV triangle (0,0)-(a/1000,0)-(0,b/1000) has pixel area 0.5*a*b
    vt = np.array([
        # T0: 0.5 * 20 * 10 = 100 px²
        [0.0, 0.0], [0.020, 0.0], [0.0, 0.010],
        # T1: 0.5 * 10 * 10 = 50 px²
        [0.1, 0.0], [0.110, 0.0], [0.1, 0.010],
        # T2: 0.5 * (20/3) * (10/3) = 11.1111 px² -> sqrt(1 / 11.1111)*100 = 30.0 cm/texel
        [0.2, 0.0], [0.2 + 20.0 / 3000.0, 0.0], [0.2, 10.0 / 3000.0],
        # T3..T5: 0.5 * 1 * 1 = 0.5 px² (flat unseen patch)
        [0.3, 0.0], [0.301, 0.0], [0.3, 0.001],
    ], dtype=np.float32)

    fv = np.arange(18, dtype=np.int32).reshape(6, 3)
    ft = np.array([
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
        [9, 10, 11],
        [9, 10, 11],
    ], dtype=np.int32)
    mat_ids = np.zeros(6, dtype=np.int32)
    obj = {
        "verts": verts,
        "vt": vt,
        "fv": fv,
        "ft": ft,
        "mat_ids": mat_ids,
        "materials": ["mat0"],
        "mat_textures": {"mat0": tex_path},
    }

    grid = {"x0": 0.0, "y0": 0.0, "res": 0.5, "nx": 40, "ny": 40}
    core_mask = np.zeros((40, 40), dtype=bool)
    core_mask[8:32, 8:32] = True
    ground_mask = core_mask.copy()
    canopy_mask = np.zeros((40, 40), dtype=bool)
    local_ground = np.full((40, 40), 100.0, dtype=np.float32)

    uv = mq.compute_uv_and_atlas_metrics(
        obj, grid, canopy_mask, ground_mask, core_mask=core_mask, local_ground_z=local_ground
    )
    # 3 of 6 total faces have uv_area_px == 0.5 <= 0.65 -> 50.0%
    assert uv["unseen_flat_face_pct"] == pytest.approx(50.0, abs=0.01)
    # In-core upward above ground-2m faces: T0, T1, T2, T3 (4 faces); only T3 is unseen -> 25.0%, area = 4 m² = 0.0004 ha
    assert uv["unseen_core_upward_face_pct"] == pytest.approx(25.0, abs=0.01)
    assert uv["unseen_core_upward_area_ha"] == pytest.approx(0.0004, abs=1e-5)

    # Seen core upward: T0 (1m², 10cm), T1 (2m², 20cm), T2 (1m², 30cm) -> total 4 m²
    scu = uv["texel_density_seen_core_upward"]
    assert scu["n_faces"] == 3
    assert scu["median_cm_per_texel"] == pytest.approx(20.0, abs=0.05)
    assert scu["area_gt_15cm_pct"] == pytest.approx(75.0, abs=0.1)  # (2 + 1) / 4
    assert scu["area_gt_25cm_pct"] == pytest.approx(25.0, abs=0.1)  # 1 / 4

    # Backward-compatible call without core_mask / local_ground_z still works
    uv_legacy = mq.compute_uv_and_atlas_metrics(obj, grid, canopy_mask, ground_mask)
    assert uv_legacy["unseen_flat_face_pct"] == pytest.approx(50.0, abs=0.01)
    assert uv_legacy["unseen_core_upward_face_pct"] is None
    assert uv_legacy["texel_density_seen_core_upward"] is None

    # Markdown formatter surfaces the new headline rows
    fake_rep = {
        "site_name": "test",
        "workspace": str(tmp_path),
        "runtime_sec": 0.1,
        "strata_summary": {
            "core_area_ha": 1.0,
            "ground_area_ha": 1.0,
            "canopy_area_ha": 0.0,
            "canopy_share_of_core_pct": 0.0,
        },
        "meshes": {
            "textured_3d": {
                "topology": {
                    "edge_plunge": {
                        "plunge_depth_below_ground_p01_m": -12.3,
                        "min_z_below_ground_m": -40.0,
                        "faces_below_ground_5m_area_pct": 3.2,
                        "faces_below_ground_5m_area_ha": 0.12,
                        "faces_below_ground_25m_area_pct": 1.1,
                        "downward_normal_face_pct": 2.5,
                        "downward_normal_area_pct": 3.0,
                        "double_sheet_core_upward_ratio": 1.03,
                        "double_sheet_core_downward_ratio": 0.11,
                        "huge_triangle_area_pct": 4.2,
                        "max_edge_m": 11.31,
                    }
                }
            }
        },
        "texture_uv_atlas": uv,
        "flythrough": {
            "keyframes_real_vs_rendered": {
                "visible_unseen_pixel_pct_mean": 0.42,
                "visible_unseen_pixel_pct_max": 1.85,
            },
            "low_alt_oblique": {
                "visible_unseen_pixel_pct_mean": 0.91,
                "visible_unseen_pixel_pct_max": 3.12,
            },
        },
    }
    md = mq.format_markdown_report(fake_rep)
    assert "plunge depth p01 below ground" in md
    assert "core double-sheet downward ratio" in md
    assert "UV in-core upward unseen faces (%)" in md
    assert "UV seen core upward area >15 cm/texel (%)" in md
    assert "Flythrough low-alt visible unseen pixels (% mean)" in md


def test_load_camera_centers_from_reconstruction_json_and_nvm(tmp_path):
    """Verify camera loading works from reconstruction.json (Rodrigues C=-R^T t) and NVM,
    and that local cruise camera Z ignores isolated low takeoff cameras."""
    odm = tmp_path / "odm_input"
    (odm / "opensfm").mkdir(parents=True)

    # 90-deg rotation around Z + translation -> verify exact C = -R^T t
    r_vec = np.array([0.0, 0.0, np.pi / 2.0], dtype=np.float64)
    R, _ = cv2.Rodrigues(r_vec)
    c_true = np.array([15.0, 25.0, 180.0], dtype=np.float64)
    t_vec = -(R @ c_true)

    shots = {
        "s0.png": {"rotation": r_vec.tolist(), "translation": t_vec.tolist()},
    }
    # Add 10 cruise cameras at z=180 and 1 low takeoff camera at z=115
    for k in range(1, 11):
        c_k = np.array([float(k * 2), 10.0, 180.0])
        shots[f"s{k}.png"] = {"rotation": [0.0, 0.0, 0.0], "translation": (-c_k).tolist()}
    shots["takeoff.png"] = {"rotation": [0.0, 0.0, 0.0], "translation": [-10.0, -10.0, -115.0]}

    (odm / "opensfm" / "reconstruction.json").write_text(json.dumps([{"shots": shots}]), encoding="utf-8")
    cams = mq.load_camera_centers(odm)
    assert cams is not None
    assert len(cams) == 12
    assert any(np.allclose(c, c_true, atol=1e-4) for c in cams)

    grid = {"x0": 0.0, "y0": 0.0, "res": 0.5, "nx": 60, "ny": 60}
    cam_z = mq.estimate_local_camera_z_grid(cams, grid)
    assert cam_z.shape == (60, 60)
    # p75 over nearby cameras must reflect cruise altitude (180m), ignoring the single takeoff frame (115m)
    assert float(np.min(cam_z)) == pytest.approx(180.0, abs=0.5)

    # Also verify NVM fast path works when only NVM exists
    odm2 = tmp_path / "odm_nvm_only"
    (odm2 / "opensfm" / "undistorted").mkdir(parents=True)
    (odm2 / "opensfm" / "undistorted" / "reconstruction.nvm").write_text(
        "NVM_V3\n\n2\n"
        "a.tif 2000 1 0 0 0 5.0 6.0 175.0 0 0\n"
        "b.tif 2000 1 0 0 0 8.0 9.0 185.0 0 0\n",
        encoding="utf-8",
    )
    cams2 = mq.load_camera_centers(odm2)
    assert cams2 is not None and cams2.shape == (2, 3)
    assert np.allclose(cams2[:, 2], [175.0, 185.0])


def test_estimate_local_ground_surface_sloped_and_outlier_immune():
    """Verify estimate_local_ground_surface tracks sloped terrain within centimeters while
    rejecting both floating sky-ghost sheets (+80m) and deep underground spikes (-50m) even without cameras."""
    ny, nx = 160, 160  # 80m x 80m @ 0.5m
    xs = (np.arange(nx, dtype=np.float32) + 0.5) * 0.5
    ys = (np.arange(ny, dtype=np.float32) + 0.5) * 0.5
    xx, yy = np.meshgrid(xs, ys)
    true_ground = 100.0 + 0.12 * xx - 0.05 * yy

    z_obs = true_ground.copy()
    # Add a 16m x 16m floating sky-ghost patch (+80m above ground!)
    z_obs[60:92, 60:92] += 80.0
    # Add a 10m x 10m tree canopy (+7m)
    z_obs[10:30, 10:30] += 7.0
    # Add isolated deep underground spikes (-50m)
    z_obs[120:124, 120:124] -= 50.0
    z_obs[40:42, 110:112] -= 45.0

    valid = np.ones((ny, nx), dtype=bool)
    g_est = mq.estimate_local_ground_surface(z_obs, valid, res=0.5)

    # Interior [16..144, 16..144]: ground estimate must stay close to true sloped ground
    err = np.abs(g_est[16:144, 16:144] - true_ground[16:144, 16:144])
    assert float(np.median(err)) < 0.15
    assert float(np.max(err)) < 1.5


def test_physical_vs_height_clipped_holes():
    """Verify physical_interior_hole_pct separates true empty holes from sky-ghost-only holes."""
    # 40m x 40m flat ground at z=100, with TWO 4m x 4m ground holes:
    #   Hole A [12..16, 12..16]: covered ONLY by a floating sky-ghost triangle at z=165m
    #   Hole B [24..28, 24..28]: truly empty (zero mesh triangles at any height)
    def hole_fn(i, j):
        in_a = (12 <= i < 16) and (12 <= j < 16)
        in_b = (24 <= i < 28) and (24 <= j < 28)
        return in_a or in_b

    verts, faces = _make_grid_mesh(40, 40, 1.0, lambda x, y: np.full_like(x, 100.0), drop_cell_fn=hole_fn)
    n0 = len(verts)
    # Floating sky-ghost quad at z=165 covering Hole A [11..17, 11..17]
    ghost_v = np.array(
        [[11.0, 11.0, 165.0], [17.0, 11.0, 165.0], [17.0, 17.0, 165.0], [11.0, 17.0, 165.0]],
        dtype=np.float32,
    )
    ghost_f = np.array([[n0, n0 + 1, n0 + 2], [n0, n0 + 2, n0 + 3]], dtype=np.int32)
    all_v = np.vstack([verts, ghost_v])
    all_f = np.vstack([faces, ghost_f])

    grid = {"x0": 0.0, "y0": 0.0, "res": 0.5, "nx": 80, "ny": 80}
    local_ground = np.full((80, 80), 100.0, dtype=np.float32)
    core_mask = np.zeros((80, 80), dtype=bool)
    core_mask[10:70, 10:70] = True
    canopy_mask = np.zeros((80, 80), dtype=bool)
    ground_mask = core_mask.copy()

    rast = mq.rasterize_mesh_to_grid(all_v, all_f, grid, local_ground_z=local_ground, sky_margin_m=40.0)
    assert rast["n_faces_sky"] == 2

    holes = mq.compute_hole_census(
        rast["covered"],
        core_mask,
        canopy_mask,
        ground_mask,
        grid,
        np.array([660000.0, 3490000.0, 0.0]),
        physical_covered_mask=rast["covered_physical"],
    )
    # Valid-band census sees BOTH Hole A and Hole B (2 holes >= 2m²)
    assert holes["hole_count_ge_2m2"] == 2
    # Physical census sees ONLY Hole B (1 hole >= 2m²), because Hole A has sky-ghost triangles above it
    assert holes["physical_hole_count_ge_2m2"] == 1
    assert holes["total_hole_area_m2"] > holes["physical_interior_hole_area_m2"]
    assert holes["height_clipped_only_hole_area_m2"] >= 9.0

    # Topology without cameras still flags sky_ghost_gt40m (6m x 6m = 36 m² = 0.0036 ha)
    topo = mq.compute_mesh_topology(all_v, all_f, grid=grid, local_ground_z=local_ground)
    sg = topo["sky_ghost"]
    assert sg["sky_ghost_gt40m_faces"] == 2
    assert sg["sky_ghost_gt40m_area_ha"] == pytest.approx(36.0 / 1e4, abs=1e-4)
    assert sg["sky_ghost_above_cam_faces"] is None


def test_sky_ghost_end_to_end_immunity_and_dtm_check(tmp_path):
    """End-to-end synthetic Kokav-like regression test proving:
      - Floating sky-ghost sheet (+95m above ground, above cam-10m) NEVER pulls local_ground_z up
      - Intact ground directly below the sky-ghost is NOT inverted into fake underground faces or fake holes
      - Real physical hole IS caught cleanly in both total_hole_pct and physical_interior_hole_pct
      - Sky-ghost area is accurately flagged by both sky_ghost_gt40m and sky_ghost_above_cam
      - Canopy thickness & canopy_area_ha reflect real trees only (not bimodal ground+sky-ghost!)
      - Optional independent DTM cross-check validates mesh & ground_est against a synthetic GeoTIFF DTM.
    """
    ws = tmp_path / "kokav_synth"
    odm = ws / "odm_input"
    (odm / "opensfm" / "undistorted" / "openmvs").mkdir(parents=True)
    (odm / "odm_meshing").mkdir(parents=True)
    (odm / "odm_texturing").mkdir(parents=True)
    (odm / "odm_georeferencing").mkdir(parents=True)
    origin_e, origin_n = 660000.0, 3500000.0
    (odm / "odm_georeferencing" / "odm_georeferencing_model_geo.txt").write_text(
        f"WGS84 UTM 36N\n{origin_e:.0f} {origin_n:.0f}\n", encoding="utf-8"
    )

    # Cameras cruising at z=190m over the 60m x 60m site
    shots = {}
    idx_s = 0
    for cx_cam in np.linspace(5.0, 55.0, 6):
        for cy_cam in np.linspace(5.0, 55.0, 6):
            shots[f"cam_{idx_s}.png"] = {
                "rotation": [0.0, 0.0, 0.0],
                "translation": [-float(cx_cam), -float(cy_cam), -190.0],
            }
            idx_s += 1
    (odm / "opensfm" / "reconstruction.json").write_text(json.dumps([{"shots": shots}]), encoding="utf-8")

    # 60m x 60m flat ground at z=112m + real 6m x 6m olive canopy [12..18, 12..18] at z=115..117m
    # + massive 20m x 20m floating sky-ghost sheet [20..40, 20..40] at z=210m (+98m above ground, +20m above cameras!)
    rng = np.random.default_rng(123)
    gx = rng.uniform(0.0, 60.0, 30000)
    gy = rng.uniform(0.0, 60.0, 30000)
    gz = np.full(30000, 112.0) + rng.normal(0.0, 0.04, 30000)

    tx = rng.uniform(12.0, 18.0, 4000)
    ty = rng.uniform(12.0, 18.0, 4000)
    tz = rng.uniform(114.5, 117.5, 4000)

    # Dense sky-ghost cloud hovering directly over intact ground [20..40, 20..40] AND overlapping part of canopy [14..18, 14..18]
    sx = np.concatenate([rng.uniform(20.0, 40.0, 25000), rng.uniform(14.0, 18.0, 4000)])
    sy = np.concatenate([rng.uniform(20.0, 40.0, 25000), rng.uniform(14.0, 18.0, 4000)])
    sz = np.full(len(sx), 210.0) + rng.normal(0.0, 0.5, len(sx))

    pts = np.column_stack([
        np.concatenate([gx, tx, sx]),
        np.concatenate([gy, ty, sy]),
        np.concatenate([gz, tz, sz]),
    ]).astype(np.float32)
    _write_binary_ply_points(odm / "opensfm/undistorted/openmvs/scene_dense.ply", pts)
    _write_binary_ply_points(odm / "opensfm/undistorted/openmvs/scene_dense_dense_filtered.ply", pts)

    # Mesh: intact ground at z=112m (with ONE real 4m x 4m physical hole at [44..48, 44..48]),
    # real tree mound at [12..18, 12..18] z=117m, PLUS a 20m x 20m floating sky-ghost sheet at z=210m!
    def z_fn(x, y):
        z = np.full_like(x, 112.0)
        z[(x >= 12.0) & (x <= 18.0) & (y >= 12.0) & (y <= 18.0)] = 117.0
        return z

    verts, faces = _make_grid_mesh(
        60, 60, 1.0, z_fn, drop_cell_fn=lambda i, j: (44 <= i < 48) and (44 <= j < 48)
    )
    # Add 20m x 20m sky-ghost sheet at z=210m (area = 400 m² = 0.04 ha)
    gv, gf = _make_grid_mesh(20, 20, 1.0, lambda x, y: np.full_like(x, 210.0))
    gv[:, 0] += 20.0
    gv[:, 1] += 20.0
    n0 = len(verts)
    all_v = np.vstack([verts, gv])
    all_f = np.vstack([faces, gf + n0])
    _write_binary_ply_mesh(odm / "odm_meshing/odm_mesh.ply", all_v, all_f)

    # Write matching textured OBJ
    tex_path = odm / "odm_texturing" / "atlas0.png"
    cv2.imwrite(str(tex_path), rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8))
    (odm / "odm_texturing" / "model.mtl").write_text("newmtl mat0\nmap_Kd atlas0.png\n", encoding="utf-8")
    obj_lines = ["mtllib model.mtl", "usemtl mat0"]
    for v in all_v:
        obj_lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
        obj_lines.append(f"vt {np.clip(v[0] / 60.0, 0.0, 1.0):.5f} {np.clip(v[1] / 60.0, 0.0, 1.0):.5f}")
    for f in all_f:
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        obj_lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    (odm / "odm_texturing" / "odm_textured_model_geo.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

    # Optional synthetic GeoTIFF DTM at true elevation 100.0m (datum offset = +12.0m)
    dtm_tif = tmp_path / "synth_dtm.tif"
    if mq.rasterio is not None:
        from rasterio.transform import from_origin

        dtm_arr = np.full((100, 100), 100.0, dtype=np.float32)
        tf = from_origin(origin_e - 20.0, origin_n + 80.0, 1.0, 1.0)
        with mq.rasterio.open(
            dtm_tif,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=1,
            dtype="float32",
            crs="EPSG:32636",
            transform=tf,
        ) as dst:
            dst.write(dtm_arr, 1)

    rep = mq.evaluate_workspace(
        ws,
        dtm_path=dtm_tif if dtm_tif.is_file() else None,
        grid_res_m=0.5,
        save_maps=False,
    )

    t3 = rep["meshes"]["textured_3d"]
    topo = t3["topology"]
    holes = t3["holes"]

    # 1. Real ground underneath the 20m x 20m sky-ghost must NOT be inverted into fake underground faces!
    assert topo["underground_balloon"]["faces"] == 0
    assert topo["edge_plunge"]["min_z_below_ground_m"] > -2.0
    assert topo["edge_plunge"]["faces_below_ground_5m_area_ha"] == 0.0

    # 2. Sky-ghost sheet (400 m² = 0.04 ha) MUST be accurately flagged by BOTH sky-ghost metrics!
    sg = topo["sky_ghost"]
    assert sg["sky_ghost_gt40m_area_ha"] == pytest.approx(0.04, abs=0.002)
    assert sg["sky_ghost_gt40m_faces_pct"] > 5.0
    assert sg["sky_ghost_above_cam_area_ha"] == pytest.approx(0.04, abs=0.002)
    assert sg["sky_ghost_above_cam_faces_pct"] > 5.0

    # 3. Intact ground under the sky-ghost is NOT turned into a 400 m² fake hole;
    #    only the single real 4m x 4m physical hole is reported (~9–16 m²) in both valid & physical census!
    assert holes["hole_count_ge_2m2"] == 1
    assert 8.0 <= holes["largest_hole_m2"] <= 18.0
    assert holes["physical_hole_count_ge_2m2"] == 1
    assert holes["physical_largest_hole_m2"] == pytest.approx(holes["largest_hole_m2"], abs=0.5)
    assert holes["physical_interior_hole_pct"] == pytest.approx(holes["total_hole_pct"], abs=0.05)

    # 4. Canopy classification & vertical thickness reflect ONLY the real olive tree (~3m range -> p90-p10 ~2.4m),
    #    NOT the 400 m² sky-ghost or 98m bimodal ground+sky-ghost thickness!
    assert rep["strata_summary"]["canopy_area_ha"] < 0.01  # real tree is 36 m² = 0.0036 ha (not 0.04+ ha!)
    thick_med = rep["canopy_structure"]["raw_dense"]["thickness_p90_p10_m"]["median"]
    assert 1.0 <= thick_med <= 5.0

    # 5. Independent DTM cross-check validates datum offset (+12m), sky-ghost area (0.04 ha), and ground accuracy (< 1m)
    if dtm_tif.is_file():
        dc = rep["dtm_check"]
        assert dc["available"] is True
        assert dc["datum_offset_m"] == pytest.approx(12.0, abs=0.5)
        assert dc["mesh_above_dtm_40m_ha"] == pytest.approx(0.04, abs=0.002)
        assert dc["mesh_below_dtm_5m_ha"] == 0.0
        assert dc["ground_est_vs_dtm_max_err_m"] < 1.0

    # 6. Markdown report surfaces all new sky-ghost, physical-hole, and DTM rows
    md = mq.format_markdown_report(rep)
    assert "Textured 3D mesh physical interior holes (%)" in md
    assert "Textured 3D sky-ghost >40m area (ha)" in md
    assert "Textured 3D sky-ghost above cam-10m area (ha)" in md
    if dtm_tif.is_file():
        assert "DTM check — ground est max err vs DTM (m)" in md

    # 7. Missing explicit DTM path degrades gracefully without raising
    rep_no_dtm = mq.evaluate_workspace(
        ws, dtm_path=tmp_path / "does_not_exist.gpkg", grid_res_m=0.5, save_maps=False
    )
    assert rep_no_dtm["dtm_check"] == {"available": False}


def test_dtm_check_robust_plane_tilt_with_outliers(tmp_path):
    """Verify plane_tilt recovers an exact 0.50 deg east tilt within 0.02 deg even with 10% outlier spikes."""
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    origin_e, origin_n = 660000.0, 3500000.0
    origin = np.array([origin_e, origin_n, 0.0], dtype=np.float64)

    # Non-square pixel spacing (dx=2.0 m, dy=2.5 m) flat DTM at z=100 m
    dx_dtm, dy_dtm = 2.0, 2.5
    dtm_w, dtm_h = 130, 104  # 260 m x 260 m covering [-30..230]
    dtm_arr = np.full((dtm_h, dtm_w), 100.0, dtype=np.float32)
    dtm_tif = tmp_path / "flat_dtm.tif"
    tf = from_origin(origin_e - 30.0, origin_n + 230.0, dx_dtm, dy_dtm)
    with mq.rasterio.open(
        dtm_tif,
        "w",
        driver="GTiff",
        height=dtm_h,
        width=dtm_w,
        count=1,
        dtype="float32",
        crs="EPSG:32636",
        transform=tf,
    ) as dst:
        dst.write(dtm_arr, 1)

    # 200 m x 200 m mesh at 2 m grid step with exact 0.50 deg East tilt + 5.0 m datum offset
    true_tilt_deg = 0.50
    true_slope_e = float(np.tan(np.radians(true_tilt_deg)))
    rng = np.random.default_rng(42)

    def tilted_z_with_spikes(x, y):
        z = 105.0 + true_slope_e * (x - 100.0) + rng.normal(0.0, 0.02, size=x.shape)
        # Inject 10% large asymmetric outlier spikes (canopy / sky-ghosts / plunges)
        spike_mask = rng.random(x.shape) < 0.10
        spikes = np.where(rng.random(x.shape) < 0.75, 25.0, -18.0)
        z = np.where(spike_mask, z + spikes, z)
        return z

    verts, faces = _make_grid_mesh(100, 100, 2.0, tilted_z_with_spikes)
    grid = {"x0": 0.0, "y0": 0.0, "res": 1.0, "nx": 200, "ny": 200}
    core_mask = np.zeros((200, 200), dtype=bool)
    core_mask[10:190, 10:190] = True
    local_ground = np.full((200, 200), 105.0, dtype=np.float32)

    pair = mq.sample_dtm_and_slope_to_grid(dtm_tif, grid, origin)
    assert pair is not None
    dtm_z, dtm_slope = pair
    assert float(np.nanmax(dtm_slope)) == pytest.approx(0.0, abs=1e-3)

    dc = mq.compute_dtm_check(
        verts,
        faces,
        dtm_z,
        local_ground,
        core_mask,
        grid,
        dtm_path=dtm_tif,
        dtm_slope_deg=dtm_slope,
    )
    assert dc["available"] is True
    pt = dc["plane_tilt"]
    assert pt["tilt_deg"] == pytest.approx(true_tilt_deg, abs=0.02)
    assert pt["slope_e_m_per_km"] == pytest.approx(true_slope_e * 1000.0, abs=0.35)
    assert pt["slope_n_m_per_km"] == pytest.approx(0.0, abs=0.35)
    assert pt["offset_m"] == pytest.approx(5.0, abs=0.2)
    assert pt["n_cells_used"] > 20000

    # All flat cells (<5 deg); moderate & steep strata empty
    ss = dc["slope_strata"]
    assert ss["flat_lt5deg"]["count"] > 25000
    assert ss["moderate_5_20deg"]["count"] == 0
    assert ss["steep_ge20deg"]["count"] == 0
    assert ss["dtm_relief_m"] == pytest.approx(0.0, abs=0.05)


def test_dtm_check_canyon_slope_stratification_and_steep_fallback(tmp_path):
    """Verify canyon/steep-slope DTM cleanly separates flat accuracy from steep slope-bridging
    and that plane_tilt ignores steep canyon bias (and falls back cleanly if <50 flat cells)."""
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    origin_e, origin_n = 670000.0, 3510000.0
    origin = np.array([origin_e, origin_n, 0.0], dtype=np.float64)

    # Non-square DTM pixels (dx=2.0 m, dy=2.5 m) covering [-20..180] in E and N
    dx_dtm, dy_dtm = 2.0, 2.5
    dtm_w, dtm_h = 100, 80  # 200 m x 200 m
    e_left, n_top = origin_e - 20.0, origin_n + 180.0
    tf = from_origin(e_left, n_top, dx_dtm, dy_dtm)

    # Pixel center coordinates in local [E - origin_e, N - origin_n]
    cols = np.arange(dtm_w, dtype=np.float64)
    rows = np.arange(dtm_h, dtype=np.float64)
    cc, rr = np.meshgrid(cols, rows)
    e_loc = (e_left + (cc + 0.5) * dx_dtm) - origin_e
    n_loc = (n_top - (rr + 0.5) * dy_dtm) - origin_n

    # Construct 3 distinct slope zones along E:
    #   [0..50 m]:   flat plateau at z = 200 m (slope = 0 deg)
    #   [50..90 m]:  moderate 10 deg ramp dropping from 200 m down to ~192.9 m
    #   [90..130 m]: steep ~35 deg canyon dropping 28 m (down to 164.9 m) and rising back up
    #   [130..160 m]: flat eastern shelf at z = 192.9 m (slope = 0 deg)
    tan10 = float(np.tan(np.radians(10.0)))
    tan35 = float(np.tan(np.radians(35.0)))

    def dtm_profile(x_m):
        z = np.full_like(x_m, 200.0, dtype=np.float64)
        # Moderate ramp x in [50, 90]
        m_ramp = (x_m >= 50.0) & (x_m < 90.0)
        z[m_ramp] = 200.0 - tan10 * (x_m[m_ramp] - 50.0)
        z_shelf = 200.0 - tan10 * 40.0
        # Steep canyon x in [90, 130]: drops from 90->110 at 35 deg, rises 110->130 at 35 deg
        m_c1 = (x_m >= 90.0) & (x_m < 110.0)
        m_c2 = (x_m >= 110.0) & (x_m < 130.0)
        z[m_c1] = z_shelf - tan35 * (x_m[m_c1] - 90.0)
        z[m_c2] = (z_shelf - tan35 * 20.0) + tan35 * (x_m[m_c2] - 110.0)
        z[x_m >= 130.0] = z_shelf
        return z

    dtm_arr = dtm_profile(e_loc).astype(np.float32)
    dtm_tif = tmp_path / "canyon_dtm.tif"
    with mq.rasterio.open(
        dtm_tif,
        "w",
        driver="GTiff",
        height=dtm_h,
        width=dtm_w,
        count=1,
        dtype="float32",
        crs="EPSG:32636",
        transform=tf,
    ) as dst:
        dst.write(dtm_arr, 1)

    # Build 160 m x 160 m mesh (+4.0 m datum offset):
    #   - Accurate on flat & moderate terrain (~0 m error)
    #   - Severe -8.0 m drop/plunge error on steep canyon walls (92 <= x <= 128)
    def mesh_z_fn(x, y):
        z = dtm_profile(x) + 4.0
        steep_err = (x >= 92.0) & (x <= 128.0)
        z = np.where(steep_err, z - 8.0, z)
        return z

    verts, faces = _make_grid_mesh(160, 160, 1.0, mesh_z_fn)
    grid = {"x0": 0.0, "y0": 0.0, "res": 1.0, "nx": 160, "ny": 160}
    core_mask = np.zeros((160, 160), dtype=bool)
    core_mask[5:155, 5:155] = True
    local_ground = dtm_profile(np.meshgrid(np.arange(160) + 0.5, np.arange(160) + 0.5)[0]).astype(np.float32) + 4.0

    pair = mq.sample_dtm_and_slope_to_grid(dtm_tif, grid, origin)
    assert pair is not None
    dtm_z, dtm_slope = pair

    dc = mq.compute_dtm_check(
        verts,
        faces,
        dtm_z,
        local_ground,
        core_mask,
        grid,
        dtm_path=dtm_tif,
        dtm_slope_deg=dtm_slope,
    )
    assert dc["available"] is True
    ss = dc["slope_strata"]

    # Flat cells must stay tight & free of >5m drops despite the steep canyon errors
    flat = ss["flat_lt5deg"]
    mod = ss["moderate_5_20deg"]
    steep = ss["steep_ge20deg"]
    assert flat["count"] > 5000
    assert mod["count"] > 3000
    assert steep["count"] > 2000
    assert flat["area_ha"] > 0.5
    assert abs(flat["med_m"]) < 0.25
    assert flat["std_m"] < 0.35
    assert flat["frac_gt5m_below"] == 0.0

    # Steep canyon cells must capture the -8 m slope error & high frac_gt5m_below
    assert steep["med_m"] < -5.0
    assert steep["frac_gt5m_below"] > 0.65

    # Relief across canyon is ~20 m (from 200 m plateau to ~179 m canyon floor)
    assert ss["dtm_relief_m"] >= 15.0

    # Global plane_tilt fits on slope < 10 deg so steep canyon plunge does NOT create fake tilt
    assert dc["plane_tilt"]["tilt_deg"] < 0.15

    # Also verify fallback when < 50 cells have slope < 10 deg (all-steep 25 deg terrain + 0.40 deg tilt)
    steep_tilt_deg = 0.40
    steep_a = float(np.tan(np.radians(steep_tilt_deg)))
    xs_g = np.arange(80, dtype=np.float64) + 0.5
    ys_g = np.arange(80, dtype=np.float64) + 0.5
    xx_g, yy_g = np.meshgrid(xs_g, ys_g)
    dtm_all_steep = (100.0 + float(np.tan(np.radians(25.0))) * xx_g).astype(np.float32)
    slope_all_steep = np.full((80, 80), 25.0, dtype=np.float32)
    v_s, f_s = _make_grid_mesh(
        80,
        80,
        1.0,
        lambda x, y: 103.0 + float(np.tan(np.radians(25.0))) * x + steep_a * (x - 40.0),
    )
    dc_steep = mq.compute_dtm_check(
        v_s,
        f_s,
        dtm_all_steep,
        dtm_all_steep + 3.0,
        np.ones((80, 80), dtype=bool),
        {"x0": 0.0, "y0": 0.0, "res": 1.0, "nx": 80, "ny": 80},
        dtm_slope_deg=slope_all_steep,
    )
    assert dc_steep["plane_tilt"]["tilt_deg"] == pytest.approx(steep_tilt_deg, abs=0.02)
    assert dc_steep["plane_tilt"]["n_cells_used"] > 5000


