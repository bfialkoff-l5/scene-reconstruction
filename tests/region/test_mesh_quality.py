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
