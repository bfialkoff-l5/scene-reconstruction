"""Unit tests for Wave 3A production modules: `openmvs_mesh.py`, `texrecon_datacost.py`, and `runner.py` integration."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from scene_recon.region.odm_v2 import openmvs_mesh, runner, texrecon_datacost
from scene_recon.region.odm_v2.mesh_quality import read_ply_mesh


# ---------------------------------------------------------------------------
# Helpers for synthetic binary PLY point clouds & meshes
# ---------------------------------------------------------------------------
def _write_binary_ply_points(path: Path, xyz: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.asarray(xyz, dtype="<f4").reshape(-1, 3))
    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(arr)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as fp:
        fp.write(hdr)
        arr.tofile(fp)


def _build_grid_mesh(
    nx: int,
    ny: int,
    *,
    x0: float,
    y0: float,
    step: float,
    z_base: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    xs = x0 + np.arange(nx, dtype=np.float32) * step
    ys = y0 + np.arange(ny, dtype=np.float32) * step
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, z_base, dtype=np.float32)
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = j * nx + (i + 1)
            v01 = (j + 1) * nx + i
            v11 = (j + 1) * nx + (i + 1)
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    return verts, np.asarray(faces, dtype=np.int32)


# ---------------------------------------------------------------------------
# 1. trim_mesh_outer_skirt tests
# ---------------------------------------------------------------------------
def test_trim_mesh_outer_skirt_removes_plunge_huge_tris_and_islands_without_interior_holes(tmp_path: Path):
    # Survey footprint: [0..120] x [0..120] m at z ~ 100 m, with a 20x20 m interior sparse pocket [50..70] x [50..70]
    px, py = np.meshgrid(
        np.arange(0.0, 121.0, 2.0, dtype=np.float32),
        np.arange(0.0, 121.0, 2.0, dtype=np.float32),
    )
    in_sparse_pocket = (px >= 50.0) & (px <= 70.0) & (py >= 50.0) & (py <= 70.0)
    keep_pc = ~in_sparse_pocket
    pc_xyz = np.stack(
        [px[keep_pc], py[keep_pc], np.full(int(keep_pc.sum()), 100.0, dtype=np.float32)],
        axis=1,
    )
    pc_ply = tmp_path / "point_cloud.ply"
    _write_binary_ply_points(pc_ply, pc_xyz)

    # Main terrain mesh covers full [0..120] x [0..120] at 4 m grid (31x31 -> 1800 faces, including sparse pocket!)
    verts_main, faces_main = _build_grid_mesh(31, 31, x0=0.0, y0=0.0, step=4.0, z_base=100.0)

    # Add outer Delaunay 150 m underground plunge skirt outside the footprint (x in [140..170], z = -50 m)
    v_plunge = np.array(
        [
            [140.0, 50.0, -50.0],
            [165.0, 50.0, -50.0],
            [165.0, 75.0, -50.0],
            [140.0, 75.0, -50.0],
        ],
        dtype=np.float32,
    )
    off_p = len(verts_main)
    f_plunge = np.array([[off_p, off_p + 1, off_p + 2], [off_p, off_p + 2, off_p + 3]], dtype=np.int32)

    # Add huge spanning triangle inside footprint (edge length = 40 m > 20 m max_edge_m)
    v_huge = np.array(
        [
            [10.0, 10.0, 101.0],
            [50.0, 10.0, 101.0],
            [10.0, 50.0, 101.0],
        ],
        dtype=np.float32,
    )
    off_h = off_p + len(v_plunge)
    f_huge = np.array([[off_h, off_h + 1, off_h + 2]], dtype=np.int32)

    # Add tiny disconnected floater island inside footprint (4 faces < 500 min_component_faces, valid z=105 m)
    v_island, f_island = _build_grid_mesh(3, 3, x0=20.0, y0=20.0, step=1.0, z_base=105.0)
    off_i = off_h + len(v_huge)
    f_island = f_island + off_i

    verts_all = np.vstack([verts_main, v_plunge, v_huge, v_island])
    faces_all = np.vstack([faces_main, f_plunge, f_huge, f_island])

    in_mesh = tmp_path / "raw_mesh.ply"
    out_mesh = tmp_path / "trimmed_mesh.ply"
    openmvs_mesh.write_binary_ply_mesh(in_mesh, verts_all, faces_all)

    summary = openmvs_mesh.trim_mesh_outer_skirt(in_mesh, pc_ply, out_mesh)

    # JSON serializable check
    json.dumps(summary)

    # Verify plunge, huge triangle, and tiny island were ALL removed while ALL 1,800 interior faces survived
    assert summary["in_faces"] == len(faces_all)
    assert summary["out_faces"] == len(faces_main)
    assert summary["trimmed_by_footprint_or_z_faces"] == 2
    assert summary["trimmed_by_max_edge_faces"] == 1
    assert summary["trimmed_by_small_components_faces"] == len(f_island)
    assert summary["z_min_before"] == pytest.approx(-50.0, abs=1e-2)
    assert summary["z_min_after"] == pytest.approx(100.0, abs=1e-2)
    assert summary["z_max_after"] == pytest.approx(100.0, abs=1e-2)
    assert summary["components_kept"] == 1

    # Explicitly confirm NO interior hole was punched inside the [50..70] x [50..70] sparse pocket
    v_out, f_out = read_ply_mesh(out_mesh)
    cents = v_out[f_out].mean(axis=1)
    in_pocket_faces = (
        (cents[:, 0] >= 50.0) & (cents[:, 0] <= 70.0) & (cents[:, 1] >= 50.0) & (cents[:, 1] <= 70.0)
    )
    assert int(in_pocket_faces.sum()) == 50  # 5x5 cells * 2 tris/cell = 50 intact triangles


def test_trim_mesh_outer_skirt_preserves_ground_under_wide_tall_canopy_grove(tmp_path: Path):
    """Canopy-proof z_min + 60m opening must NOT punch bare ground underneath a 36 m wide, 12 m tall grove."""
    px, py = np.meshgrid(
        np.arange(0.0, 141.0, 2.0, dtype=np.float32),
        np.arange(0.0, 141.0, 2.0, dtype=np.float32),
    )
    in_grove = (px >= 52.0) & (px <= 88.0) & (py >= 52.0) & (py <= 88.0)
    z_pc = np.where(in_grove, 112.0, 100.0).astype(np.float32)
    pc_xyz = np.stack([px.ravel(), py.ravel(), z_pc.ravel()], axis=1)
    pc_ply = tmp_path / "grove_pc.ply"
    _write_binary_ply_points(pc_ply, pc_xyz)

    # Mesh represents true bare ground (z=100 m) everywhere including underneath the 36 m wide tall grove
    verts, faces = _build_grid_mesh(36, 36, x0=0.0, y0=0.0, step=4.0, z_base=100.0)
    in_mesh = tmp_path / "grove_mesh.ply"
    out_mesh = tmp_path / "grove_trimmed.ply"
    openmvs_mesh.write_binary_ply_mesh(in_mesh, verts, faces)

    summary = openmvs_mesh.trim_mesh_outer_skirt(in_mesh, pc_ply, out_mesh)
    assert summary["out_faces"] == len(faces)
    assert summary["trimmed_by_footprint_or_z_faces"] == 0


def test_taubin_smooth_mesh_locks_boundary_and_preserves_peak():
    # 7x7 grid with a smooth 5-cell Gaussian mound in the center (boundary locked at z=0)
    verts, faces = _build_grid_mesh(7, 7, x0=0.0, y0=0.0, step=1.0, z_base=0.0)
    xx = verts[:, 0] - 3.0
    yy = verts[:, 1] - 3.0
    verts[:, 2] = (5.0 * np.exp(-(xx * xx + yy * yy) / 4.0)).astype(np.float32)
    # Add alternating checkerboard noise to one interior ring
    verts_noisy = verts.copy()
    verts_noisy[2 * 7 + 2, 2] += 0.4
    verts_noisy[2 * 7 + 4, 2] -= 0.4

    out = openmvs_mesh.taubin_smooth_mesh(verts_noisy, faces, iters=2, lam=0.50, mu=-0.56)
    # Compare against pure Laplacian smoothing (mu=0.0) of the same iteration count
    out_lap = openmvs_mesh.taubin_smooth_mesh(verts_noisy, faces, iters=2, lam=0.50, mu=0.0)
    # Boundary vertices must remain bit-exact
    bnd = (verts[:, 0] == 0.0) | (verts[:, 0] == 6.0) | (verts[:, 1] == 0.0) | (verts[:, 1] == 6.0)
    np.testing.assert_allclose(out[bnd], verts_noisy[bnd], atol=1e-6)
    # Center peak height must remain far better preserved than Laplacian smoothing
    peak_idx = 3 * 7 + 3
    assert out[peak_idx, 2] > verts[peak_idx, 2] - 0.25
    assert out[peak_idx, 2] > out_lap[peak_idx, 2] + 0.50
    # High-frequency spike at (2, 2) must be damped
    assert abs(out[2 * 7 + 2, 2] - verts[2 * 7 + 2, 2]) < 0.35


def test_openmvs_mesh_cli_trim_only(tmp_path: Path):
    pc_xyz = np.stack(
        list(
            np.meshgrid(
                np.arange(0.0, 41.0, 2.0, dtype=np.float32),
                np.arange(0.0, 41.0, 2.0, dtype=np.float32),
            )
        )
        + [np.full((21, 21), 50.0, dtype=np.float32)],
        axis=-1,
    ).reshape(-1, 3)
    pc_ply = tmp_path / "pc.ply"
    _write_binary_ply_points(pc_ply, pc_xyz)

    verts, faces = _build_grid_mesh(11, 11, x0=0.0, y0=0.0, step=4.0, z_base=50.0)
    in_ply = tmp_path / "in.ply"
    out_ply = tmp_path / "out.ply"
    openmvs_mesh.write_binary_ply_mesh(in_ply, verts, faces)

    openmvs_mesh.main(
        [
            "--trim-only",
            "--in-mesh", str(in_ply),
            "--point-cloud", str(pc_ply),
            "--out-mesh", str(out_ply),
            "--min-component-faces", "50",
        ]
    )
    assert out_ply.is_file()
    v_out, f_out = read_ply_mesh(out_ply)
    assert len(f_out) == len(faces)
    assert len(v_out) == len(verts)


# ---------------------------------------------------------------------------
# 2. texrecon_datacost pure-NumPy tests
# ---------------------------------------------------------------------------
def test_spt_binary_roundtrip_and_exact_10byte_layout(tmp_path: Path):
    out_spt = tmp_path / "test.spt"
    # Intentionally unsorted input to verify canonical (col, row) sorting
    fids = np.array([10, 2, 10, 0], dtype=np.uint32)
    vids = np.array([5, 3, 1, 7], dtype=np.uint16)
    costs = np.array([0.42, 0.0, 0.15, 0.985], dtype=np.float32)

    meta = texrecon_datacost.write_spt_file(out_spt, n_faces=100, n_views=16, face_ids=fids, view_ids=vids, costs=costs)
    raw = out_spt.read_bytes()
    nl = raw.index(b"\n")
    assert raw[: nl + 1] == b"SPT 0.2 100 16 4\n"
    payload = raw[nl + 1 :]
    assert len(payload) == 4 * 10  # exact 10-byte packed <u4,<u2,<f4 records
    assert meta["size_bytes"] == len(raw)

    # Verify exact struct unpack of first sorted record (face=0, view=7, cost=0.985)
    c0, r0, val0 = struct.unpack("<IHf", payload[:10])
    assert c0 == 0
    assert r0 == 7
    assert val0 == pytest.approx(0.985, abs=1e-6)

    parsed = texrecon_datacost.read_spt_file(out_spt)
    assert parsed["version"] == "0.2"
    assert parsed["n_faces"] == 100
    assert parsed["n_views"] == 16
    assert parsed["nnz"] == 4
    np.testing.assert_array_equal(parsed["face_ids"], np.array([0, 2, 10, 10], dtype=np.uint32))
    np.testing.assert_array_equal(parsed["view_ids"], np.array([7, 3, 1, 5], dtype=np.uint16))
    np.testing.assert_allclose(parsed["costs"], np.array([0.985, 0.0, 0.15, 0.42], dtype=np.float32), atol=1e-6)


def test_propeller_soft_mask_native_and_scaled_dimensions():
    # At native 1920x1080: TL (<=390, <=345), TR (>=1530, <=345), bottom (>=1058)
    u = np.array(
        [
            [100.0, 110.0, 120.0],    # TL prop corner -> masked
            [1600.0, 1610.0, 1620.0], # TR prop corner -> masked
            [950.0, 960.0, 970.0],    # bottom undistortion border -> masked
            [950.0, 960.0, 970.0],    # clean center -> unmasked
            [380.0, 960.0, 970.0],    # single vertex touches TL -> masked
        ],
        dtype=np.float32,
    )
    v = np.array(
        [
            [200.0, 210.0, 220.0],
            [200.0, 210.0, 220.0],
            [1050.0, 1055.0, 1060.0],
            [540.0, 550.0, 560.0],
            [340.0, 500.0, 510.0],
        ],
        dtype=np.float32,
    )
    m_1080 = texrecon_datacost.apply_propeller_soft_mask(u, v, 1920, 1080)
    np.testing.assert_array_equal(m_1080, np.array([True, True, True, False, True]))

    # Proportional scaling at 4K (3840x2160) -> exact 2x coordinates produce identical mask
    m_4k = texrecon_datacost.apply_propeller_soft_mask(u * 2.0, v * 2.0, 3840, 2160)
    np.testing.assert_array_equal(m_4k, m_1080)


def test_photometric_consensus_filter_rejects_drifted_150rgb_outlier():
    # Face 0: 4 clean views near (100, 120, 90) + 1 drifted view (+150 R -> 250, 120, 90)
    # Face 1: only 2 valid views -> ineligible (<3), kept intact
    # Face 2: 3 wildly different views -> safety guard keeps at least the median-closest view
    best_q = np.array(
        [
            [10.0, 9.5, 9.0, 8.5, 8.0],
            [10.0, 9.0, 0.0, 0.0, 0.0],
            [10.0, 9.0, 8.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    best_v = np.array(
        [
            [0, 1, 2, 3, 4],
            [0, 1, -1, -1, -1],
            [0, 1, 2, -1, -1],
        ],
        dtype=np.int32,
    )
    best_rgb = np.zeros((3, 5, 3), dtype=np.uint8)
    best_rgb[0] = [[100, 120, 90], [104, 118, 92], [98, 122, 88], [250, 120, 90], [101, 119, 91]]
    best_rgb[1, :2] = [[10, 10, 10], [240, 240, 240]]
    best_rgb[2, :3] = [[0, 0, 0], [128, 128, 128], [255, 255, 255]]

    n_rej, n_faces_filt = texrecon_datacost.photometric_consensus_filter(best_q, best_v, best_rgb)

    # View 3 (250,120,90) on Face 0 must be rejected; all other 4 clean views kept
    assert best_v[0, 3] == -1
    assert best_q[0, 3] == 0.0
    assert list(best_v[0, [0, 1, 2, 4]]) == [0, 1, 2, 4]
    # Face 1 untouched (<3 views)
    assert list(best_v[1, :2]) == [0, 1]
    # Face 2 keeps at least 1 view (the median view 1 at RGB 128)
    assert np.sum(best_v[2] >= 0) >= 1
    assert best_v[2, 1] == 1
    assert n_rej >= 1
    assert n_faces_filt >= 1


def test_oblique_gsd_quality_bottom_unpenalized_and_potts_soft_fallback():
    # Oblique vignette check: bottom pixel (v=940) has zero penalty vs top pixel (v=140)
    u = np.array([[960.0, 960.0, 960.0], [960.0, 960.0, 960.0]], dtype=np.float32)
    v = np.array([[940.0, 940.0, 940.0], [140.0, 140.0, 140.0]], dtype=np.float32)
    cos_t = np.array([0.8, 0.8], dtype=np.float32)
    dist2 = np.array([2500.0, 2500.0], dtype=np.float32)
    q = texrecon_datacost.compute_oblique_gsd_quality(
        u, v, 1920, 1080, 2160.0, cos_t, dist2, sharpness_weight=0.0
    )
    assert q[0] > q[1]  # bottom close-up unpenalized, top tapered
    # Sharpness boost strictly prefers crisp Sobel gradient over blurry view
    q_sharp = texrecon_datacost.compute_oblique_gsd_quality(
        u, v, 1920, 1080, 2160.0, cos_t, dist2, gmag_vals=np.array([60.0, 5.0], dtype=np.float32), sharpness_weight=0.25
    )
    assert q_sharp[0] > q[0]

    # Potts normalization + soft-fallback check:
    # Face 0: 6 unmasked views (qualities 100, 80, 60, 30, 25, 10) + 1 masked fallback view ->
    #   views 0..3 kept (ratio >= 0.30 & top-4), view 4 (ratio 0.25 < 0.30 & rank 4 >= min_keep 4) dropped,
    #   masked fallback view COMPLETELY omitted!
    # Face 1: 0 unmasked views + 2 masked fallback views -> both fallback views kept at cost [0.985, 0.995]!
    best_q = np.array(
        [
            [100.0, 80.0, 60.0, 30.0, 25.0, 10.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    best_v = np.array(
        [
            [10, 11, 12, 13, 14, 15],
            [-1, -1, -1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    fb_q = np.array([[99.0, 0.0], [50.0, 25.0]], dtype=np.float32)
    fb_v = np.array([[99, -1], [20, 21]], dtype=np.int32)

    fids, vids, costs, counts = texrecon_datacost.normalize_potts_costs(
        best_q, best_v, fb_q, fb_v, min_ratio=0.30, min_keep_views=4, cost_scale=0.55, cost_gamma=0.80
    )
    assert counts == {"covered_unmasked_faces": 1, "covered_fallback_faces": 1, "covered_total_faces": 2}

    f0_mask = fids == 0
    assert list(vids[f0_mask]) == [10, 11, 12, 13]
    assert 99 not in vids[f0_mask]  # masked view omitted when unmasked view exists
    c0_by_v = dict(zip(vids[f0_mask].tolist(), costs[f0_mask].tolist()))
    assert c0_by_v[10] == pytest.approx(0.0, abs=1e-6)
    assert c0_by_v[13] == pytest.approx(0.55, abs=1e-6)

    f1_mask = fids == 1
    assert list(vids[f1_mask]) == [20, 21]
    c1_by_v = dict(zip(vids[f1_mask].tolist(), costs[f1_mask].tolist()))
    assert c1_by_v[20] == pytest.approx(0.985, abs=1e-5)
    assert c1_by_v[21] == pytest.approx(0.990, abs=1e-5)


def test_datacost_docker_mounts_non_overlapping(tmp_path: Path):
    odm_in = tmp_path / "ws" / "odm_input"
    mesh = odm_in / "odm_meshing" / "odm_mesh.ply"
    nvm = odm_in / "opensfm" / "undistorted" / "reconstruction.nvm"
    worker = Path(texrecon_datacost.__file__).resolve()

    # Case A: out_spt inside odm_input -> single rw mount of odm_input + worker ro
    m_in = texrecon_datacost._build_docker_mounts(
        odm_in, mesh, odm_in / "odm_texturing" / "custom_datacost.spt", nvm, worker
    )
    specs_in = [m_in[i + 1] for i in range(0, len(m_in), 2)]
    assert len(specs_in) == 2
    assert f"source={odm_in}" in specs_in[0] and "readonly" not in specs_in[0]
    assert "/worker/texrecon_datacost.py,readonly" in specs_in[1]

    # Case B: out_spt outside odm_input -> odm_input ro + out_dir rw + worker ro
    ext_spt = tmp_path / "ext_out" / "custom_datacost.spt"
    m_out = texrecon_datacost._build_docker_mounts(odm_in, mesh, ext_spt, nvm, worker)
    specs_out = [m_out[i + 1] for i in range(0, len(m_out), 2)]
    assert len(specs_out) == 3
    assert f"source={odm_in}" in specs_out[0] and "readonly" in specs_out[0]
    assert f"source={ext_spt.parent}" in specs_out[1] and "readonly" not in specs_out[1]


# ---------------------------------------------------------------------------
# 3. OpenMVS command builders & runner.py CLI / Stage 8 & 10 integration tests
# ---------------------------------------------------------------------------
def test_openmvs_command_builders_exact_flags():
    fuse_cmd = openmvs_mesh.fuse_dense_mvs_cmd(number_views_fuse=3, threads=12)
    assert "--fusion-mode" not in fuse_cmd
    assert "--archive-type" in fuse_cmd and fuse_cmd[fuse_cmd.index("--archive-type") + 1] == "2"
    assert "--number-views-fuse" in fuse_cmd and fuse_cmd[fuse_cmd.index("--number-views-fuse") + 1] == "3"
    assert "--postprocess-dmaps" in fuse_cmd and fuse_cmd[fuse_cmd.index("--postprocess-dmaps") + 1] == "0"
    assert "--geometric-iters" in fuse_cmd and fuse_cmd[fuse_cmd.index("--geometric-iters") + 1] == "0"
    assert "--cuda-device" in fuse_cmd and fuse_cmd[fuse_cmd.index("--cuda-device") + 1] == "-1"
    assert any("subscene-config.ini" in a for a in fuse_cmd)

    recon_cmd = openmvs_mesh.reconstruct_mesh_cmd(target_faces=3500000, min_point_distance=2.5)
    assert recon_cmd[recon_cmd.index("--min-point-distance") + 1] == "2.5"
    assert recon_cmd[recon_cmd.index("--constant-weight") + 1] == "1"
    assert recon_cmd[recon_cmd.index("--remove-spurious") + 1] == "20"
    assert recon_cmd[recon_cmd.index("--remove-spikes") + 1] == "1"
    assert recon_cmd[recon_cmd.index("--close-holes") + 1] == "60"
    assert recon_cmd[recon_cmd.index("--smooth") + 1] == "0"
    assert recon_cmd[recon_cmd.index("--target-face-num") + 1] == "3500000"
    assert recon_cmd[recon_cmd.index("--crop-to-roi") + 1] == "0"
    assert recon_cmd[recon_cmd.index("--archive-type") + 1] == "2"
    assert recon_cmd[recon_cmd.index("--cuda-device") + 1] == "-1"
    assert recon_cmd[recon_cmd.index("-w") + 1] == fuse_cmd[fuse_cmd.index("-w") + 1]

    ref_cmd = openmvs_mesh.refine_mesh_cmd(resolution_level=1, in_mesh_ply="/datasets/.tmp/openmvs_mesh/graphcut_taubin.ply")
    assert ref_cmd[ref_cmd.index("-w") + 1] == fuse_cmd[fuse_cmd.index("-w") + 1]
    assert ref_cmd[ref_cmd.index("-m") + 1] == "/datasets/.tmp/openmvs_mesh/graphcut_taubin.ply"
    assert ref_cmd[ref_cmd.index("--resolution-level") + 1] == "1"
    assert ref_cmd[ref_cmd.index("--min-resolution") + 1] == "640"
    assert ref_cmd[ref_cmd.index("--max-views") + 1] == "8"
    assert ref_cmd[ref_cmd.index("--scales") + 1] == "1"
    assert ref_cmd[ref_cmd.index("--decimate") + 1] == "1"
    assert ref_cmd[ref_cmd.index("--max-face-area") + 1] == "32"
    assert ref_cmd[ref_cmd.index("--close-holes") + 1] == "60"
    assert ref_cmd[ref_cmd.index("--regularity-weight") + 1] == "0.035"
    assert ref_cmd[ref_cmd.index("--reduce-memory") + 1] == "1"
    assert ref_cmd[ref_cmd.index("--archive-type") + 1] == "3"
    assert ref_cmd[ref_cmd.index("--cuda-device") + 1] == "-1"


def test_build_openmvs_mesh_orchestration_and_cleanup(tmp_path: Path):
    ws = tmp_path / "ws"
    mvs_dir = ws / "odm_input" / "opensfm" / "undistorted" / "openmvs"
    (mvs_dir / "depthmaps").mkdir(parents=True)
    (mvs_dir / "scene.mvs").write_bytes(b"MVS")
    (mvs_dir / "depthmaps" / "depth0000.dmap").write_bytes(b"DMAP")

    # Reference filtered point cloud for skirt trim
    pc_xyz = np.stack(
        list(
            np.meshgrid(
                np.arange(0.0, 41.0, 2.0, dtype=np.float32),
                np.arange(0.0, 41.0, 2.0, dtype=np.float32),
            )
        )
        + [np.full((21, 21), 50.0, dtype=np.float32)],
        axis=-1,
    ).reshape(-1, 3)
    _write_binary_ply_points(ws / "odm_input" / "odm_filterpoints" / "point_cloud.ply", pc_xyz)

    calls: list[tuple[str, list[str]]] = []

    def fake_docker(image, workspace, inner_cmd, *, entrypoint, gpus, memory, log_path):
        calls.append((entrypoint, inner_cmd))
        work_host = ws / ".tmp" / "openmvs_mesh"
        if entrypoint == openmvs_mesh.OPENMVS_DENSIFY_BIN:
            (work_host / "scene_dense_full.mvs").write_bytes(b"DENSE_MVS")
        elif entrypoint == openmvs_mesh.OPENMVS_RECONSTRUCT_BIN:
            (work_host / "graphcut.mvs").write_bytes(b"GC_MVS")
            v, f = _build_grid_mesh(25, 25, x0=0.0, y0=0.0, step=1.5, z_base=50.0)
            openmvs_mesh.write_binary_ply_mesh(work_host / "graphcut.ply", v, f)
        elif entrypoint == openmvs_mesh.OPENMVS_REFINE_BIN:
            (work_host / "refined_L1.mvs").write_bytes(b"REF_MVS")
            v, f = _build_grid_mesh(25, 25, x0=0.0, y0=0.0, step=1.5, z_base=50.0)
            openmvs_mesh.write_binary_ply_mesh(work_host / "refined_L1.ply", v, f)

    summary = openmvs_mesh.build_openmvs_mesh(
        ws,
        target_faces=1000,
        refine_mesh=True,
        trim_outer_skirt=True,
        cleanup_intermediates=True,
        docker_exec=fake_docker,
    )
    assert [c[0] for c in calls] == [
        openmvs_mesh.OPENMVS_DENSIFY_BIN,
        openmvs_mesh.OPENMVS_RECONSTRUCT_BIN,
        openmvs_mesh.OPENMVS_REFINE_BIN,
    ]
    assert (ws / "odm_input" / "odm_meshing" / "odm_mesh.ply").is_file()
    assert (ws / "openmvs_mesh_summary.json").is_file()
    assert not (ws / ".tmp" / "openmvs_mesh").exists()  # multi-GB intermediates cleaned up
    assert summary["trim_summary"]["out_faces"] == 24 * 24 * 2
    assert summary["effective_min_point_distance"] == pytest.approx(2.8)


def test_build_openmvs_mesh_oom_retries_higher_min_point_distance(tmp_path: Path):
    """When ReconstructMesh hits cgroup OOM (exit 137), automatically step up min_point_distance."""
    import subprocess

    ws = tmp_path / "ws"
    mvs_dir = ws / "odm_input" / "opensfm" / "undistorted" / "openmvs"
    (mvs_dir / "depthmaps").mkdir(parents=True)
    (mvs_dir / "scene.mvs").write_bytes(b"MVS")
    (mvs_dir / "depthmaps" / "depth0000.dmap").write_bytes(b"DMAP")

    mpd_tried: list[str] = []

    def fake_docker(image, workspace, inner_cmd, *, entrypoint, gpus, memory, log_path):
        work_host = ws / ".tmp" / "openmvs_mesh"
        if entrypoint == openmvs_mesh.OPENMVS_DENSIFY_BIN:
            (work_host / "scene_dense_full.mvs").write_bytes(b"DENSE_MVS")
        elif entrypoint == openmvs_mesh.OPENMVS_RECONSTRUCT_BIN:
            mpd_val = inner_cmd[inner_cmd.index("--min-point-distance") + 1]
            mpd_tried.append(mpd_val)
            if float(mpd_val) < 3.0:
                raise subprocess.CalledProcessError(137, inner_cmd)
            (work_host / "graphcut.mvs").write_bytes(b"GC_MVS")
            v, f = _build_grid_mesh(6, 6, x0=0.0, y0=0.0, step=2.0, z_base=50.0)
            openmvs_mesh.write_binary_ply_mesh(work_host / "graphcut.ply", v, f)

    summary = openmvs_mesh.build_openmvs_mesh(
        ws,
        target_faces=100,
        min_point_distance=2.5,
        refine_mesh=False,
        trim_outer_skirt=False,
        cleanup_intermediates=True,
        docker_exec=fake_docker,
    )
    assert mpd_tried == ["2.5", "2.8", "3.0"]
    assert summary["min_point_distance"] == pytest.approx(2.5)
    assert summary["effective_min_point_distance"] == pytest.approx(3.0)
    assert (ws / "odm_input" / "odm_meshing" / "odm_mesh.ply").is_file()


def test_runner_wave3a_cli_defaults_and_texrecon_cmd():
    ap = runner.build_arg_parser()
    base = [
        "--site", "dvira",
        "--workspace", "/tmp/ws",
        "--images-dir", "/tmp/imgs",
        "--geo-txt", "/tmp/geo.txt",
        "--cameras-json", "/tmp/cameras.json",
    ]
    args = ap.parse_args(base)
    assert args.mesh_method == "openmvs_graphcut"
    assert args.depthmap_resolution == 1280
    assert args.mesh_target_faces == 4000000
    assert args.mesh_min_point_distance == pytest.approx(2.8)
    assert args.mesh_smooth == 0
    assert args.mesh_close_holes == 60
    assert args.mesh_taubin_iters == 2
    assert args.refine_mesh is True
    assert args.refine_mode == "l1"
    assert args.refine_scales == 1
    assert args.refine_regularity_weight == pytest.approx(0.035)
    assert args.trim_outer_skirt is True
    assert args.radiometric_norm is True
    assert args.repack_atlases is True
    assert args.atlas_size == 4096
    assert args.custom_texrecon_datacost is True
    assert args.texrecon_max_angle_deg == pytest.approx(85.0)
    assert args.texrecon_cost_scale == pytest.approx(0.90)
    assert args.texrecon_cost_gamma == pytest.approx(1.10)
    assert args.texrecon_min_ratio == pytest.approx(0.50)
    assert args.texrecon_min_keep_views == 2
    assert args.texrecon_sharpness_weight == pytest.approx(0.40)
    assert args.texrecon_angle_power == pytest.approx(1.40)
    assert args.texturing_skip_global_seam_leveling is True
    assert args.texturing_keep_unseen_faces is True

    # Negative toggles & legacy poisson mode
    args_leg = ap.parse_args(
        base
        + [
            "--mesh-method", "poisson",
            "--no-refine-mesh",
            "--no-trim-outer-skirt",
            "--no-custom-texrecon-datacost",
            "--no-texturing-skip-global-seam-leveling",
            "--texrecon-max-angle-deg", "80.0",
        ]
    )
    assert args_leg.mesh_method == "poisson"
    assert args_leg.refine_mesh is False
    assert args_leg.trim_outer_skirt is False
    assert args_leg.custom_texrecon_datacost is False
    assert args_leg.texturing_skip_global_seam_leveling is False
    assert args_leg.texrecon_max_angle_deg == pytest.approx(80.0)

    # texrecon command builder with custom -D .spt
    cmd_custom = runner.build_texrecon_3d_cmd(
        datacost_spt_ctr="/datasets/odm_input/odm_texturing/custom_datacost.spt",
        keep_unseen_faces=True,
        skip_global_seam_leveling=True,
        tex_threads=8,
    )
    assert "-D" in cmd_custom and "/datasets/odm_input/odm_texturing/custom_datacost.spt" in cmd_custom
    assert "-d" not in cmd_custom
    assert "--keep_unseen_faces" in cmd_custom
    assert "--skip_global_seam_leveling" in cmd_custom
    assert "-t" in cmd_custom and cmd_custom[cmd_custom.index("-t") + 1] == "none"
    assert "--no_intermediate_results" in cmd_custom
    assert "--num_threads=8" in cmd_custom
    assert "--max_texture_size=8192" in cmd_custom

    # Fallback without custom datacost uses stock -d gmi -o gauss_clamping
    cmd_stock = runner.build_texrecon_3d_cmd(datacost_spt_ctr=None, skip_global_seam_leveling=False)
    assert "-D" not in cmd_stock
    assert "-d" in cmd_stock and "gmi" in cmd_stock
    assert "-o" in cmd_stock and "gauss_clamping" in cmd_stock
    assert "--skip_global_seam_leveling" not in cmd_stock


def test_runner_stage8_and_stage10_openmvs_flow_and_provenance(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    odm_in = ws / "odm_input"
    georef = odm_in / "odm_georeferencing"
    georef.mkdir(parents=True)
    (georef / "coords.txt").write_text("WGS84 UTM 36N\n664500 3492500\n")
    (georef / "proj.txt").write_text("+proj=utm +zone=36 +datum=WGS84 +units=m +no_defs\n")
    (odm_in / "odm_meshing").mkdir(parents=True)
    (odm_in / "odm_meshing" / "odm_mesh.ply").write_bytes(b"PLY")

    docker_calls: list[tuple[str | None, list[str]]] = []

    def fake_docker_run(image, workspace, inner_cmd, entrypoint=None, gpus=False, memory="54g", **kwargs):
        docker_calls.append((entrypoint, list(inner_cmd)))
        if entrypoint == "/code/SuperBuild/install/bin/texrecon":
            tex_dir = odm_in / "odm_texturing"
            tex_dir.mkdir(parents=True, exist_ok=True)
            (tex_dir / "odm_textured_model_geo.obj").write_text("# obj\n")
            (tex_dir / "odm_textured_model_geo.mtl").write_text("newmtl m0\n")

    def fake_build_openmvs_mesh(workspace, **kwargs):
        (ws / "openmvs_mesh_summary.json").write_text(json.dumps({"mesh_method": "openmvs_graphcut"}))
        return {"mesh_method": "openmvs_graphcut"}

    def fake_datacost(odm_input, mesh_ply, out_spt, **kwargs):
        out_p = Path(out_spt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"SPT 0.2 0 0 0\n")
        stats = {"nnz": 123, "max_angle_deg": kwargs.get("max_angle_deg")}
        out_p.with_suffix(".stats.json").write_text(json.dumps(stats))
        return stats

    def fake_radnorm(odm_input, mesh_ply, out_dir, **kwargs):
        out_d = Path(out_dir)
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "reconstruction.nvm").write_text("NVM_V3\n\n0\n")
        rep = {"active_views": 10, "cross_view_consistency_after": {"mae_srgb": 4.2}}
        if kwargs.get("summary_json"):
            Path(kwargs["summary_json"]).write_text(json.dumps(rep))
        return rep

    def fake_repack(obj_path, **kwargs):
        return {"orig_atlases": 400, "repacked_atlases": 20, "atlas_reduction_factor": 20.0}

    monkeypatch.setattr(runner, "docker_run", fake_docker_run)
    monkeypatch.setattr(runner, "host_gpu_available", lambda: True)
    monkeypatch.setattr(openmvs_mesh, "build_openmvs_mesh", fake_build_openmvs_mesh)
    monkeypatch.setattr(texrecon_datacost, "build_texrecon_datacost_in_docker", fake_datacost)
    from scene_recon.region.odm_v2 import atlas_repack, radiometric_norm, viewer_publish
    monkeypatch.setattr(radiometric_norm, "run_radiometric_norm_in_docker", fake_radnorm)
    monkeypatch.setattr(atlas_repack, "repack_textured_obj_atlases", fake_repack)
    monkeypatch.setattr(viewer_publish, "docker_image_exists", lambda img: True)

    runner.main(
        [
            "--site", "dvira",
            "--workspace", str(ws),
            "--images-dir", str(tmp_path),
            "--geo-txt", str(tmp_path / "g.txt"),
            "--cameras-json", str(tmp_path / "c.json"),
            "--from-stage", "mesh_ortho",
            "--stop-after", "mesh_ortho",
        ]
    )

    # Expect 3 docker_run calls from runner directly:
    # 1) ODM filterpoints->meshing with --skip-3dmodel
    # 2) stock texrecon with -D custom_datacost.spt & --skip_global_seam_leveling
    # 3) ODM mvs_texturing->orthophoto with --skip-3dmodel
    assert len(docker_calls) == 3
    assert docker_calls[0][0] is None and "--skip-3dmodel" in docker_calls[0][1]
    assert "--end-with" in docker_calls[0][1] and "odm_meshing" in docker_calls[0][1]
    assert docker_calls[1][0] == "/code/SuperBuild/install/bin/texrecon"
    assert "-D" in docker_calls[1][1] and "--skip_global_seam_leveling" in docker_calls[1][1]
    assert docker_calls[2][0] is None and "--skip-3dmodel" in docker_calls[2][1]
    assert "--rerun-from" in docker_calls[2][1] and "mvs_texturing" in docker_calls[2][1]

    # Legacy .mtl copy contract verified
    assert (odm_in / "odm_texturing" / "odm_textured_model.mtl").is_file()

    # Now run Stage 10 provenance and verify all Wave 3A fields are recorded
    runner.main(
        [
            "--site", "dvira",
            "--workspace", str(ws),
            "--images-dir", str(tmp_path),
            "--geo-txt", str(tmp_path / "g.txt"),
            "--cameras-json", str(tmp_path / "c.json"),
            "--from-stage", "provenance",
            "--stop-after", "provenance",
        ]
    )
    prov = json.loads((odm_in / "provenance.json").read_text())
    rec = prov["dense_mesh_recipe"]
    assert rec["mesh_method"] == "openmvs_graphcut"
    assert rec["mesh_target_faces"] == 4000000
    assert rec["depthmap_resolution"] == 1280
    assert rec["refine_mesh"] is True
    assert rec["refine_mode"] == "l1"
    assert rec["trim_outer_skirt"] is True
    assert rec["radiometric_norm"] is True
    assert rec["repack_atlases"] is True
    assert rec["atlas_size"] == 4096
    assert rec["custom_texrecon_datacost"] is True
    assert rec["texrecon_max_angle_deg"] == pytest.approx(85.0)
    assert rec["texturing_skip_global_seam_leveling"] is True
    assert "openmvs-gc4000k-refL1" in prov["cloud_role"]
    assert "skirttrim" in prov["cloud_role"]
    assert "radnorm" in prov["cloud_role"]
    assert "datacostv3" in prov["cloud_role"]
    assert "nogsl" in prov["cloud_role"]
    assert "repack4096" in prov["cloud_role"]
    assert prov["openmvs_mesh_summary"]["mesh_method"] == "openmvs_graphcut"
    assert prov["texrecon_datacost_summary"]["nnz"] == 123
    assert prov["radiometric_norm_summary"]["active_views"] == 10
    assert prov["atlas_repack_summary"]["repacked_atlases"] == 20


# ---------------------------------------------------------------------------
# 4. Hardened Dense + Mesh Trimming Tests (Kokav Forensic Audit Fixes)
# ---------------------------------------------------------------------------
def _write_fake_recon_json(path: Path, cam_centers: np.ndarray) -> None:
    """Write a minimal OpenSfM reconstruction.json with identity-rotated cameras at `cam_centers`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    shots = {}
    for i, c in enumerate(cam_centers):
        # For R = I, C = -R^T t => t = -C
        shots[f"img_{i:04d}.jpg"] = {
            "rotation": [0.0, 0.0, 0.0],
            "translation": [-float(c[0]), -float(c[1]), -float(c[2])],
        }
    path.write_text(json.dumps([{"shots": shots, "points": {}}]), encoding="utf-8")


def _write_rich_binary_ply_points(path: Path, xyz: np.ndarray, rgb: np.ndarray, views: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dt = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("views", "u1"),
    ])
    arr = np.empty(len(xyz), dtype=dt)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["red"] = rgb[:, 0]
    arr["green"] = rgb[:, 1]
    arr["blue"] = rgb[:, 2]
    arr["views"] = views
    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(arr)}\n"
        "property float32 x\nproperty float32 y\nproperty float32 z\n"
        "property uint8 red\nproperty uint8 green\nproperty uint8 blue\n"
        "property uint8 views\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as fp:
        fp.write(hdr)
        arr.tofile(fp)


def test_trim_mesh_camera_altitude_ceiling_and_takeoff_resilience(tmp_path: Path):
    """Auto-discovered reconstruction.json enforces cruise camera ceiling while ignoring low takeoff shots."""
    odm_in = tmp_path / "odm_input"
    # Ground terrain [0..160] x [0..160] at z=100 m + sky-ghost point cloud points at z=190..230 m
    px, py = np.meshgrid(
        np.arange(0.0, 161.0, 2.0, dtype=np.float32),
        np.arange(0.0, 161.0, 2.0, dtype=np.float32),
    )
    gnd_pts = np.stack([px.ravel(), py.ravel(), np.full(px.size, 100.0, dtype=np.float32)], axis=1)
    sky_pts = np.stack([
        px.ravel()[::8],
        py.ravel()[::8],
        np.full(len(px.ravel()[::8]), 210.0, dtype=np.float32),
    ], axis=1)
    pc_ply = odm_in / "odm_filterpoints" / "point_cloud.ply"
    _write_binary_ply_points(pc_ply, np.vstack([gnd_pts, sky_pts]))

    # Cruise cameras at z=185 m across [0..160] + ONE low takeoff shot at (20, 20, 112 m)
    cx, cy = np.meshgrid(np.arange(10.0, 155.0, 20.0), np.arange(10.0, 155.0, 20.0))
    cams = np.column_stack([cx.ravel(), cy.ravel(), np.full(cx.size, 185.0)])
    cams = np.vstack([cams, np.array([[20.0, 20.0, 112.0]])])
    _write_fake_recon_json(odm_in / "opensfm" / "undistorted" / "reconstruction.json", cams)

    # Primary ground mesh (z=100 m, plus a 10 m tall tree at (20, 20, z=110 m) right near takeoff!)
    v_main, f_main = _build_grid_mesh(41, 41, x0=0.0, y0=0.0, step=4.0, z_base=100.0)
    near_tree = (np.abs(v_main[:, 0] - 20.0) <= 6.0) & (np.abs(v_main[:, 1] - 20.0) <= 6.0)
    v_main[near_tree, 2] = 110.0

    # Floating sky-ghost shell above drone altitude (z=210 m, 600+ faces -> would survive old min_component_faces!)
    v_sky, f_sky = _build_grid_mesh(20, 20, x0=40.0, y0=40.0, step=3.0, z_base=210.0)
    f_sky = f_sky[:, ::-1] + len(v_main)  # upside-down normals too

    in_mesh = odm_in / "odm_meshing" / "raw.ply"
    out_mesh = odm_in / "odm_meshing" / "trimmed.ply"
    openmvs_mesh.write_binary_ply_mesh(in_mesh, np.vstack([v_main, v_sky]), np.vstack([f_main, f_sky]))

    rep = openmvs_mesh.trim_mesh_outer_skirt(in_mesh, pc_ply, out_mesh)
    assert rep["camera_ceiling_applied"] is True
    assert rep["camera_count"] == len(cams)
    # 100% of sky-ghost shell stripped; 100% of ground + tree near takeoff preserved!
    assert rep["out_faces"] == len(f_main)
    assert rep["z_max_before"] == pytest.approx(210.0, abs=1e-2)
    assert rep["z_max_after"] == pytest.approx(110.0, abs=1e-2)
    assert rep["components_kept"] == 1


def test_trim_mesh_smart_component_rejection_and_legitimate_island_preservation(tmp_path: Path):
    """Smart component filter rejects inverted, high, and small overlapping shells while keeping legitimate islands."""
    # Point cloud covers two non-overlapping terrain patches:
    #   Patch A (primary): [0..160] x [0..160] at z=100 m
    #   Patch B (legitimate terrain island): [176..230] x [0..60] at z=100 m (within close_radius_m=16 so in main_comp!)
    px1, py1 = np.meshgrid(np.arange(0.0, 161.0, 2.0, dtype=np.float32), np.arange(0.0, 161.0, 2.0, dtype=np.float32))
    px2, py2 = np.meshgrid(np.arange(176.0, 231.0, 2.0, dtype=np.float32), np.arange(0.0, 61.0, 2.0, dtype=np.float32))
    pc_xyz = np.vstack([
        np.stack([px1.ravel(), py1.ravel(), np.full(px1.size, 100.0, dtype=np.float32)], axis=1),
        np.stack([px2.ravel(), py2.ravel(), np.full(px2.size, 100.0, dtype=np.float32)], axis=1),
    ])
    pc_ply = tmp_path / "pc.ply"
    _write_binary_ply_points(pc_ply, pc_xyz)

    # 1. Primary terrain component (40x40 cells -> 3200 faces, 25,600 m2)
    v_prim, f_prim = _build_grid_mesh(41, 41, x0=0.0, y0=0.0, step=4.0, z_base=100.0)
    verts_list = [v_prim]
    faces_list = [f_prim]
    off = len(v_prim)

    # 2. Legitimate non-overlapping terrain island (18x18 cells -> 648 faces >= 500, upward, z=100 m, non-overlapping!)
    v_legit, f_legit = _build_grid_mesh(19, 19, x0=176.0, y0=4.0, step=2.8, z_base=100.0)
    verts_list.append(v_legit)
    faces_list.append(f_legit + off)
    off += len(v_legit)

    # 3. Upside-down floating shell (18x18 cells -> 648 faces >= 500, inverted normals, z=104 m -> within z_ceil!)
    v_inv, f_inv = _build_grid_mesh(19, 19, x0=10.0, y0=10.0, step=1.5, z_base=104.0)
    verts_list.append(v_inv)
    faces_list.append(f_inv[:, ::-1] + off)
    off += len(v_inv)

    # 4. Small overlapping duplicate upward sheet (18x18 cells -> 648 faces >= 500, area=100 m2 < 2% of 28,000 m2, 100% XY overlap)
    v_dup, f_dup = _build_grid_mesh(19, 19, x0=80.0, y0=80.0, step=0.5, z_base=103.0)
    verts_list.append(v_dup)
    faces_list.append(f_dup + off)
    off += len(v_dup)

    # 5. High floating upward shell (18x18 cells -> 648 faces >= 500, z=125 m > ground+20 m; raise above_max_m so z_ceil lets it reach comp filter)
    v_hi, f_hi = _build_grid_mesh(19, 19, x0=110.0, y0=20.0, step=1.5, z_base=125.0)
    verts_list.append(v_hi)
    faces_list.append(f_hi + off)

    in_mesh = tmp_path / "in.ply"
    out_mesh = tmp_path / "out.ply"
    openmvs_mesh.write_binary_ply_mesh(in_mesh, np.vstack(verts_list), np.vstack(faces_list))

    rep = openmvs_mesh.trim_mesh_outer_skirt(
        in_mesh,
        pc_ply,
        out_mesh,
        above_max_m=30.0,
        min_component_faces=500,
    )
    assert rep["components_kept"] == 2  # Primary + legitimate non-overlapping island!
    assert rep["rejected_components_by_reason"]["inverted_normals"] == 1
    assert rep["rejected_components_by_reason"]["overlapping_sheet"] == 1
    assert rep["rejected_components_by_reason"]["high_above_ground"] == 1
    assert rep["out_faces"] == len(f_prim) + len(f_legit)


def test_trim_mesh_tighter_max_edge_deletes_boundary_and_bisects_interior_flat(tmp_path: Path):
    """Default max_edge_m=12m deletes outer >12m spanning tris and conformingly bisects manifold interior flat tris."""
    px, py = np.meshgrid(np.arange(0.0, 121.0, 2.0, dtype=np.float32), np.arange(0.0, 121.0, 2.0, dtype=np.float32))
    pc_xyz = np.stack([px.ravel(), py.ravel(), np.full(px.size, 100.0, dtype=np.float32)], axis=1)
    pc_ply = tmp_path / "pc.ply"
    _write_binary_ply_points(pc_ply, pc_xyz)

    # Manifold 7x7 grid with step=20 m -> interior faces have 20*sqrt(2)=28.3 m > 12 m edges,
    # outer border faces have boundary edges -> interior flat faces get bisected cleanly, outer rim deleted!
    # Better: build a 120x120 grid with coarse 16 m interior cell surrounded by 6 m rim so deep interior faces are manifold & >12m
    xs = np.array([0, 6, 12, 18, 24, 30, 46, 62, 78, 94, 100, 106, 112, 120], dtype=np.float32)
    ys = xs.copy()
    xx, yy = np.meshgrid(xs, ys)
    verts = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 100.0, dtype=np.float32)], axis=1)
    nx = len(xs)
    faces = []
    for j in range(nx - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = j * nx + i + 1
            v01 = (j + 1) * nx + i
            v11 = (j + 1) * nx + i + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    faces_arr = np.asarray(faces, dtype=np.int32)

    # Also add an outer boundary-bridging 20 m triangle near the rim
    v_bnd = np.array([[0.0, 0.0, 100.0], [20.0, 0.0, 100.0], [0.0, 10.0, 100.0]], dtype=np.float32)
    off = len(verts)
    f_bnd = np.array([[off, off + 1, off + 2]], dtype=np.int32)

    in_mesh = tmp_path / "in.ply"
    out_mesh = tmp_path / "out.ply"
    openmvs_mesh.write_binary_ply_mesh(in_mesh, np.vstack([verts, v_bnd]), np.vstack([faces_arr, f_bnd]))

    rep = openmvs_mesh.trim_mesh_outer_skirt(in_mesh, pc_ply, out_mesh, max_edge_m=12.0, min_component_faces=50)
    assert rep["trimmed_by_max_edge_faces"] >= 1
    assert rep["subdivided_interior_long_edge_faces"] > 0

    diag = openmvs_mesh.compute_mesh_diagnostics(out_mesh)
    assert diag["max_edge_m"] <= 12.0 + 1e-3
    assert diag["down_normal_area_pct"] == 0.0
    # Verify watertight conforming split: 0 non-manifold edges!
    from scene_recon.region.odm_v2.mesh_quality import compute_mesh_topology

    vo, fo = read_ply_mesh(out_mesh)
    topo = compute_mesh_topology(vo, fo)
    assert topo["n_nonmanifold_edges"] == 0


def test_build_openmvs_mesh_reuses_unified_dense_mvs_and_logs_intermediate_stats(tmp_path: Path):
    """When Stage 7 wrote scene_dense_full.mvs, Stage 8 reuses it (skipping DensifyPointCloud) and logs intermediate_stats."""
    ws = tmp_path / "ws"
    mvs_dir = ws / "odm_input" / "opensfm" / "undistorted" / "openmvs"
    (mvs_dir / "depthmaps").mkdir(parents=True)
    (mvs_dir / "scene.mvs").write_bytes(b"MVS")
    (mvs_dir / "depthmaps" / "depth0000.dmap").write_bytes(b"DMAP")
    # Pre-built unified dense archive from run_openmvs_dense.py
    (mvs_dir / "scene_dense_full.mvs").write_bytes(b"UNIFIED_DENSE_MVS_ARCHIVE")

    pc_xyz = np.stack(
        list(
            np.meshgrid(
                np.arange(0.0, 41.0, 2.0, dtype=np.float32),
                np.arange(0.0, 41.0, 2.0, dtype=np.float32),
            )
        )
        + [np.full((21, 21), 50.0, dtype=np.float32)],
        axis=-1,
    ).reshape(-1, 3)
    _write_binary_ply_points(ws / "odm_input" / "odm_filterpoints" / "point_cloud.ply", pc_xyz)

    calls: list[tuple[str, list[str]]] = []

    def fake_docker(image, workspace, inner_cmd, *, entrypoint, gpus, memory, log_path):
        calls.append((entrypoint, inner_cmd))
        work_host = ws / ".tmp" / "openmvs_mesh"
        if entrypoint == openmvs_mesh.OPENMVS_RECONSTRUCT_BIN:
            (work_host / "graphcut.mvs").write_bytes(b"GC_MVS")
            v, f = _build_grid_mesh(25, 25, x0=0.0, y0=0.0, step=1.5, z_base=50.0)
            openmvs_mesh.write_binary_ply_mesh(work_host / "graphcut.ply", v, f)
        elif entrypoint == openmvs_mesh.OPENMVS_REFINE_BIN:
            (work_host / "refined_L1.mvs").write_bytes(b"REF_MVS")
            v, f = _build_grid_mesh(25, 25, x0=0.0, y0=0.0, step=1.5, z_base=50.0)
            openmvs_mesh.write_binary_ply_mesh(work_host / "refined_L1.ply", v, f)

    summary = openmvs_mesh.build_openmvs_mesh(
        ws,
        target_faces=1000,
        refine_mesh=True,
        trim_outer_skirt=True,
        cleanup_intermediates=True,
        docker_exec=fake_docker,
    )
    # DensifyPointCloud MUST be skipped because scene_dense_full.mvs was reused!
    assert [c[0] for c in calls] == [
        openmvs_mesh.OPENMVS_RECONSTRUCT_BIN,
        openmvs_mesh.OPENMVS_REFINE_BIN,
    ]
    assert "/datasets/odm_input/opensfm/undistorted/openmvs/scene_dense_full.mvs" in calls[0][1]
    assert summary["reused_dense_mvs"] == str(mvs_dir / "scene_dense_full.mvs")
    # Intermediate diagnostics recorded BEFORE cleanup_intermediates removed .tmp/openmvs_mesh!
    assert not (ws / ".tmp" / "openmvs_mesh").exists()
    istats = summary["intermediate_stats"]
    for stage in ("graphcut", "graphcut_taubin", "refined_L1"):
        assert stage in istats
        for key in (
            "n_verts",
            "n_faces",
            "z_p01",
            "z_p50",
            "z_p99",
            "z_max",
            "down_normal_area_pct",
            "huge_tri_gt5m_area_pct",
            "max_edge_m",
            "n_components",
        ):
            assert key in istats[stage]
    assert summary["final_mesh_stats"]["n_faces"] == 24 * 24 * 2


def test_run_openmvs_dense_subscene_failure_triggers_unified_fallback_and_ceiling_filter(tmp_path: Path):
    """Failed sub-scene tile triggers automatic unified DensifyPointCloud fallback + camera ceiling filter."""
    import subprocess
    from scene_recon.region.odm_v2 import run_openmvs_dense as rod

    odm_in = tmp_path / "odm_input"
    mvs_dir = odm_in / "opensfm" / "undistorted" / "openmvs"
    dmaps_dir = mvs_dir / "depthmaps"
    dmaps_dir.mkdir(parents=True)
    (mvs_dir / "scene.mvs").write_bytes(b"SCENE_MVS")
    (dmaps_dir / "depth0000.dmap").write_bytes(b"DMAP")

    # Cruise cameras at z=185 m
    cams = np.array([[0.0, 0.0, 185.0], [50.0, 0.0, 185.0], [0.0, 50.0, 185.0], [50.0, 50.0, 185.0]])
    _write_fake_recon_json(odm_in / "opensfm" / "undistorted" / "reconstruction.json", cams)

    def _make_cloud(path: Path, n_gnd: int, n_sky: int) -> None:
        g_xyz = np.column_stack([
            np.linspace(0.0, 50.0, n_gnd),
            np.linspace(0.0, 50.0, n_gnd),
            np.full(n_gnd, 100.0),
        ]).astype(np.float32)
        s_xyz = np.column_stack([
            np.linspace(5.0, 45.0, n_sky),
            np.linspace(5.0, 45.0, n_sky),
            np.full(n_sky, 210.0),
        ]).astype(np.float32)
        xyz = np.vstack([g_xyz, s_xyz]) if n_sky > 0 else g_xyz
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
        views = np.full(len(xyz), 4, dtype=np.uint8)
        _write_rich_binary_ply_points(path, xyz, rgb, views)

    invoked: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        invoked.append(list(cmd))
        if "--fusion-mode" in cmd:
            return
        if "--sub-scene-area" in cmd and cmd[cmd.index("--sub-scene-area") + 1] != "0":
            # Emit 3 sub-scenes; scene_0001.mvs will fail fusion!
            (mvs_dir / "scene_0000.mvs").write_bytes(b"TILE0" * 100)
            (mvs_dir / "scene_0001.mvs").write_bytes(b"BAD")
            (mvs_dir / "scene_0002.mvs").write_bytes(b"TILE2" * 100)
            return
        if "-o" in cmd and cmd[cmd.index("-o") + 1].endswith("scene_dense_full.mvs"):
            # Unified fallback fusion writes both scene_dense_full.mvs and scene_dense_full.ply (with 900 ground + 100 sky pts)
            (mvs_dir / "scene_dense_full.mvs").write_bytes(b"UNIFIED_MVS_ARCHIVE")
            _make_cloud(mvs_dir / "scene_dense_full.ply", n_gnd=900, n_sky=100)
            return
        # Per-tile fusion
        sf = Path(cmd[1])
        if sf.name == "scene_0001.mvs":
            raise subprocess.CalledProcessError(1, cmd)
        _make_cloud(sf.with_name(sf.stem + "_dense.ply"), n_gnd=300, n_sky=0)
        sf.with_name(sf.stem + "_dense.mvs").write_bytes(b"TILE_DENSE_MVS")

    sum_path = tmp_path / "openmvs_dense_summary.json"
    ap = rod.build_arg_parser()
    args = ap.parse_args([
        "--openmvs-dir", str(mvs_dir),
        "--depthmap-resolution", "1280",
        "--sub-scene-area", "120000",
        "--summary-json", str(sum_path),
    ])
    summary = rod.run_dense_pipeline(args, run_cmd_fn=fake_run, densify_bin="/fake/DensifyPointCloud")

    assert summary["subscenes_total"] == 3
    assert summary["failed_subscenes"] == ["scene_0001.mvs"]
    assert summary["used_unified_fallback"] is True
    assert summary["subscenes_merged"] == 1
    assert summary["unified_dense_mvs"] == str(mvs_dir / "scene_dense_full.mvs")
    assert (mvs_dir / "scene_dense_full.mvs").is_file()
    # Camera ceiling filter stripped all 100 sky-ghost points (10%) and kept all 900 ground points!
    assert summary["ceiling_filter_applied"] is True
    assert summary["ceiling_stripped_pts"] == 100
    assert summary["ceiling_stripped_pct"] == pytest.approx(10.0, abs=1e-3)
    assert summary["raw_vertices"] == 900
    assert summary["filtered_vertices"] == 900
    assert rod.ply_vertex_count(mvs_dir / "scene_dense.ply") == 900
    assert rod.ply_vertex_count(mvs_dir / "scene_dense_dense_filtered.ply") == 900

    # Verify --no-unified-fallback refuses to silently skip a failed tile
    args_strict = ap.parse_args([
        "--openmvs-dir", str(mvs_dir),
        "--depthmap-resolution", "1280",
        "--sub-scene-area", "120000",
        "--no-unified-fallback",
        "--summary-json", str(sum_path),
    ])
    with pytest.raises(RuntimeError, match="scene_0001.mvs"):
        rod.run_dense_pipeline(args_strict, run_cmd_fn=fake_run, densify_bin="/fake/DensifyPointCloud")


def test_detect_cached_dmap_resolution_prevents_k_scale_mismatch(tmp_path: Path) -> None:
    """OpenMVS `.dmap` headers encode (img_w, img_h, dmap_w, dmap_h); auto-detection must match."""
    import struct
    from scene_recon.region.odm_v2 import openmvs_mesh as om

    d960 = tmp_path / "d960"
    d960.mkdir()
    (d960 / "depth0000.dmap").write_bytes(b"DR" + struct.pack("<H4I", 15, 960, 540, 960, 540))
    assert om.detect_cached_dmap_resolution(d960) == 960
    assert om._resolve_dense_res_args(960) == (1, 1920)

    d1280 = tmp_path / "d1280"
    d1280.mkdir()
    (d1280 / "depth0000.dmap").write_bytes(b"DR" + struct.pack("<H4I", 15, 1280, 720, 1280, 720))
    assert om.detect_cached_dmap_resolution(d1280) == 1280
    assert om._resolve_dense_res_args(1280) == (0, 1280)

    d_bad = tmp_path / "d_bad"
    d_bad.mkdir()
    (d_bad / "depth0000.dmap").write_bytes(b"NOT_A_DMAP_HEADER_AT_ALL")
    assert om.detect_cached_dmap_resolution(d_bad) is None


