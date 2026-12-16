"""Unit tests for Tier 2 modules: `radiometric_norm.py`, `atlas_repack.py`, and `tiled_refine.py`."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scene_recon.region.odm_v2 import atlas_repack, openmvs_mesh, radiometric_norm, tiled_refine


# ---------------------------------------------------------------------------
# 1. Ceiling 2A: radiometric_norm.py tests
# ---------------------------------------------------------------------------
def test_srgb_linear_roundtrip_and_soft_knee():
    vals = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    lin = radiometric_norm.srgb_to_linear(vals)
    back = radiometric_norm.linear_to_srgb(lin)
    np.testing.assert_allclose(back, vals, atol=1e-7)

    # Soft knee is strictly linear below knee and monotonically bounded in [knee, 1.0) above knee
    x = np.array([-0.1, 0.0, 0.5, 0.90, 0.93, 1.0, 1.5, 3.0], dtype=np.float64)
    y = radiometric_norm.soft_knee_linear(x, knee=0.93)
    assert y[0] == 0.0
    np.testing.assert_allclose(y[1:5], x[1:5], atol=1e-12)
    assert np.all(np.diff(y[4:]) >= 0.0)
    assert y[5] < 1.0
    assert np.all(y <= 1.0)


def test_parse_flight_and_temporal_pairs_never_cross_flights():
    rel_paths = [
        "images/0052_dvira_2__S0055__000200.png.tif",
        "images/0051_dvira_1__S0054__000100.png.tif",
        "images/0051_dvira_1__S0054__000150.png.tif",
        "images/0052_dvira_2__S0055__000100.png.tif",
        "images/0051_dvira_1__S0054__000050.png.tif",
    ]
    pairs, flight_views = radiometric_norm.build_within_flight_temporal_pairs(rel_paths)
    assert flight_views["0051_dvira_1__S0054"] == [4, 1, 2]
    assert flight_views["0052_dvira_2__S0055"] == [3, 0]
    assert pairs == [(4, 1), (1, 2), (3, 0)]


def test_solve_radiometric_gains_recovers_exact_cross_flight_gains_with_outliers():
    rng = np.random.default_rng(42)
    n_views = 18  # 3 flights x 6 views
    n_faces = 400
    # True camera exposure/WB scale per flight (mean log-scale = 0)
    true_cam_scale = np.zeros((n_views, 3), dtype=np.float64)
    true_cam_scale[0:6] = [0.86, 0.92, 1.05]   # cool/dark-red flight 1
    true_cam_scale[6:12] = [1.00, 1.00, 1.00]  # neutral flight 2
    true_cam_scale[12:18] = [1.16, 1.09, 0.95] # warm/bright flight 3
    # Normalize geometric mean of true camera scales to 1.0 per channel
    true_cam_scale /= np.exp(np.mean(np.log(true_cam_scale), axis=0, keepdims=True))
    expected_gains = 1.0 / true_cam_scale

    # True face linear albedos in [0.15, 0.60]
    albedos = rng.uniform(0.15, 0.60, size=(n_faces, 3))

    f_list, v_list, rgb_list, w_list = [], [], [], []
    for f in range(n_faces):
        # Each face observed by 6 random views spanning multiple flights
        vids = rng.choice(n_views, size=6, replace=False)
        for vi in vids:
            obs = albedos[f] * true_cam_scale[vi]
            # Inject 3% gross photometric outliers (clouds/shadows) to test Huber robustness
            if rng.random() < 0.03:
                obs = obs * rng.choice([0.45, 1.85])
            f_list.append(f)
            v_list.append(vi)
            rgb_list.append(np.clip(obs, 1e-3, 0.95))
            w_list.append(1.0)

    rel_paths = [f"images/fl{vi // 6}__S00{vi // 6}__{vi % 6:04d}.png.tif" for vi in range(n_views)]
    pairs, fl_views = radiometric_norm.build_within_flight_temporal_pairs(rel_paths)

    sol = radiometric_norm.solve_radiometric_gains(
        np.asarray(f_list),
        np.asarray(v_list),
        np.asarray(rgb_list),
        np.asarray(w_list),
        n_views=n_views,
        temporal_pairs=pairs,
        flight_views=fl_views,
        gain_min=0.70,
        gain_max=1.40,
        prior_weight=1e-3,
        temporal_weight=0.5,
        n_irls_iters=8,
    )
    gains = sol["gains"]
    np.testing.assert_allclose(gains, expected_gains, rtol=0.02, atol=0.015)
    assert sol["after"]["mae_srgb"] < 0.4 * sol["before"]["mae_srgb"]
    assert sol["after"]["median_srgb"] < 0.25 * sol["before"]["median_srgb"]


# ---------------------------------------------------------------------------
# 2. Ceiling 2C: atlas_repack.py tests
# ---------------------------------------------------------------------------
def test_pack_rects_shelf_heap_disjoint_and_in_bounds():
    rng = np.random.default_rng(7)
    ws = rng.integers(8, 350, size=400, dtype=np.int32)
    hs = rng.integers(8, 250, size=400, dtype=np.int32)
    pad = 2
    bids, dx, dy, bdims = atlas_repack.pack_rects_shelf_heap(
        ws, hs, atlas_size=1024, pad_px=pad, shrink_last_sheet=True
    )
    assert len(bdims) >= 1
    # Verify every padded rectangle is strictly inside its bin and pairwise disjoint
    for bi, (bw, bh) in enumerate(bdims):
        occ = np.zeros((bh, bw), dtype=np.int32)
        idxs = np.flatnonzero(bids == bi)
        for i in idxs:
            x0, y0 = int(dx[i]) - pad, int(dy[i]) - pad
            x1, y1 = int(dx[i]) + int(ws[i]) + pad, int(dy[i]) + int(hs[i]) + pad
            assert x0 >= 0 and y0 >= 0 and x1 <= bw and y1 <= bh
            assert not np.any(occ[y0:y1, x0:x1] > 0)
            occ[y0:y1, x0:x1] = 1


def test_edge_bleed_atlas_preserves_valid_pixels_exactly():
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=bool)
    img[5:11, 5:11] = (40, 120, 210)
    mask[5:11, 5:11] = True

    bled = atlas_repack.edge_bleed_atlas(img, mask, iters=3)
    np.testing.assert_array_equal(bled[mask], img[mask])
    # 3 pixels outside the valid box should now be filled with exact (40, 120, 210)
    assert tuple(bled[2, 7].tolist()) == (40, 120, 210)
    assert tuple(bled[13, 7].tolist()) == (40, 120, 210)
    # 4+ pixels outside remains black
    assert tuple(bled[0, 0].tolist()) == (0, 0, 0)


def test_repack_textured_obj_atlases_lossless_end_to_end(tmp_path: Path):
    # Create a synthetic OBJ referencing 12 fragmented 256x256 PNGs (each with 2 triangles & unique color)
    tex_dir = tmp_path / "odm_texturing"
    tex_dir.mkdir()
    stem = "odm_textured_model_geo"
    n_orig = 12
    mtl_lines = []
    obj_lines = [f"mtllib {stem}.mtl"]

    expected_colors_bgr: list[tuple[int, int, int]] = []
    # Vertices + UVs
    for k in range(n_orig):
        x0 = float(k * 2)
        obj_lines.append(f"v {x0:.3f} 0.000 10.000")
        obj_lines.append(f"v {x0+1.0:.3f} 0.000 10.000")
        obj_lines.append(f"v {x0+1.0:.3f} 1.000 10.000")
        obj_lines.append(f"v {x0:.3f} 1.000 10.000")
        obj_lines.append("vn 0.000 0.000 1.000")
        obj_lines.append("vn 0.000 0.000 1.000")
        obj_lines.append("vn 0.000 0.000 1.000")
        obj_lines.append("vn 0.000 0.000 1.000")

    # Source patch in each 256x256 PNG sits at px [20..84) x [30..94) -> 64x64 chart
    u0, u1 = 20.0 / 256.0, 84.0 / 256.0
    v_top, v_bot = 1.0 - 30.0 / 256.0, 1.0 - 94.0 / 256.0
    for k in range(n_orig):
        obj_lines.append(f"vt {u0:.8f} {v_bot:.8f}")
        obj_lines.append(f"vt {u1:.8f} {v_bot:.8f}")
        obj_lines.append(f"vt {u1:.8f} {v_top:.8f}")
        obj_lines.append(f"vt {u0:.8f} {v_top:.8f}")

        bgr = (20 + k * 17, 60 + k * 11, 220 - k * 12)
        expected_colors_bgr.append(bgr)
        im = np.zeros((256, 256, 3), dtype=np.uint8)
        im[28:96, 18:86] = bgr
        pname = f"{stem}_material{k:04d}_map_Kd.png"
        cv2.imwrite(str(tex_dir / pname), im)
        mtl_lines.extend([f"newmtl material{k:04d}", f"map_Kd {pname}"])

    for k in range(n_orig):
        b = k * 4 + 1
        obj_lines.append(f"usemtl material{k:04d}")
        obj_lines.append(f"f {b}/{b}/{b} {b+1}/{b+1}/{b+1} {b+2}/{b+2}/{b+2}")
        obj_lines.append(f"f {b}/{b}/{b} {b+2}/{b+2}/{b+2} {b+3}/{b+3}/{b+3}")

    obj_p = tex_dir / f"{stem}.obj"
    mtl_p = tex_dir / f"{stem}.mtl"
    obj_p.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    mtl_p.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    rep = atlas_repack.repack_textured_obj_atlases(obj_p, atlas_size=1024, pad_px=2, bleed_iters=4)
    assert rep["orig_atlases"] == 12
    assert rep["repacked_atlases"] == 1
    assert (tex_dir / "odm_textured_model.mtl").is_file()
    assert len(list(tex_dir.glob("*_map_Kd.png"))) == 1

    # Re-parse repacked OBJ & sample exact texel at centroid of every quad -> must match exact BGR color & exact 64x64 UV px area!
    new_tex = atlas_repack.parse_mtl_textures(mtl_p)
    atlas_im = cv2.imread(str(new_tex["material0000"]), cv2.IMREAD_COLOR)
    Hd, Wd = atlas_im.shape[:2]

    new_vt = []
    for ln in obj_p.read_text().splitlines():
        if ln.startswith("vt "):
            p = ln.split()
            new_vt.append((float(p[1]), float(p[2])))
    new_vt_arr = np.asarray(new_vt, dtype=np.float64)
    assert len(new_vt_arr) == n_orig * 4

    for k in range(n_orig):
        quad_uv = new_vt_arr[k * 4 : (k + 1) * 4]
        du_px = (quad_uv[1, 0] - quad_uv[0, 0]) * Wd
        dv_px = (quad_uv[2, 1] - quad_uv[0, 1]) * Hd
        assert du_px == pytest.approx(64.0, abs=1e-4)
        assert dv_px == pytest.approx(64.0, abs=1e-4)
        cx = int(round(np.mean(quad_uv[:, 0]) * Wd))
        cy = int(round((1.0 - np.mean(quad_uv[:, 1])) * Hd))
        assert tuple(atlas_im[cy, cx].tolist()) == expected_colors_bgr[k]


# ---------------------------------------------------------------------------
# 3. Ceiling 2B: tiled_refine.py tests
# ---------------------------------------------------------------------------
def test_tiled_refine_partition_of_unity_and_seamless_displacement_blend():
    # Build a 61x61 terrain grid spanning [0..240] x [0..240] m
    xs = np.linspace(0.0, 240.0, 61, dtype=np.float32)
    ys = np.linspace(0.0, 240.0, 61, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    verts = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 100.0, dtype=np.float32)], axis=1)
    faces = []
    for j in range(60):
        for i in range(60):
            v00 = j * 61 + i
            faces.append((v00, v00 + 1, v00 + 62))
            faces.append((v00, v00 + 62, v00 + 61))
    faces_arr = np.asarray(faces, dtype=np.int32)

    tiles = tiled_refine.compute_balanced_xy_tiles(verts, nx=2, ny=2, halo_m=40.0)
    assert len(tiles) == 4

    # Smooth ground-truth 3D displacement field to recover seamlessly across all 4 tiles
    true_disp = np.column_stack(
        [
            0.15 * np.sin(verts[:, 0] / 35.0),
            0.10 * np.cos(verts[:, 1] / 30.0),
            0.35 * np.sin(verts[:, 0] / 40.0) * np.cos(verts[:, 1] / 40.0),
        ]
    )

    tile_results = []
    w_sum = np.zeros(len(verts), dtype=np.float64)
    for tile in tiles:
        sv, sf, orig_ids = tiled_refine.extract_tile_submesh(verts, faces_arr, tile["halo_bounds"])
        # Inject wild +50 m boundary garbage in the outer 10 m dead-guard rim of each tile!
        sv_ref = sv + true_disp[orig_ids].astype(np.float32)
        w = tiled_refine.compute_tile_feather_weights(sv[:, :2], tile, fade_half_m=25.0)
        # Verify dead-guard boundary rim has exact weight 0.0
        rim = w == 0.0
        if np.any(rim):
            sv_ref[rim, 2] += 1.5  # boundary distortion within max_disp_m should still get weight 0.0!
        w_sum[orig_ids] += w
        disp, valid, mode = tiled_refine.compute_tile_displacement(sv, sf, sv_ref, sf, max_disp_m=2.0)
        assert mode == "exact_topology"
        tile_results.append({"tile": tile, "orig_vert_ids": orig_ids, "disp": disp, "valid": valid})

    # Exact Partition of Unity across the ENTIRE mesh!
    np.testing.assert_allclose(w_sum, 1.0, atol=1e-12)

    blended, stats = tiled_refine.blend_tiled_refinements(verts, tile_results, fade_half_m=25.0)
    assert stats["covered_pct"] == 100.0
    np.testing.assert_allclose(blended, verts + true_disp, atol=1e-4)

    # Also verify KDTree fallback mode when refined mesh has slightly different vertex order
    sv0, sf0, orig0 = tiled_refine.extract_tile_submesh(verts, faces_arr, tiles[0]["halo_bounds"])
    perm = np.arange(len(sv0))[::-1]
    sv0_shuf = sv0[perm] + np.array([0.05, -0.03, 0.12], dtype=np.float32)
    disp_kd, valid_kd, mode_kd = tiled_refine.compute_tile_displacement(sv0, sf0, sv0_shuf, sf0[:-1], max_disp_m=2.0)
    assert mode_kd == "kdtree_transfer"
    assert np.all(valid_kd)
    np.testing.assert_allclose(disp_kd, np.broadcast_to(np.array([0.05, -0.03, 0.12]), disp_kd.shape), atol=1e-4)


def test_openmvs_dense_res_args_and_ibfs_truncation_retry(tmp_path: Path):
    assert openmvs_mesh._resolve_dense_res_args(960, 1920) == (1, 1920)
    assert openmvs_mesh._resolve_dense_res_args(1280, 1920) == (0, 1280)
    assert openmvs_mesh._resolve_dense_res_args(1920, 1920) == (0, 1920)

    ws = tmp_path / "ws_ibfs"
    mvs_dir = ws / "odm_input" / "opensfm" / "undistorted" / "openmvs"
    (mvs_dir / "depthmaps").mkdir(parents=True)
    (mvs_dir / "scene.mvs").write_bytes(b"MVS")
    (mvs_dir / "depthmaps" / "depth0000.dmap").write_bytes(b"DMAP")

    mpd_tried: list[str] = []

    def fake_docker(image, workspace, inner_cmd, *, entrypoint, gpus, memory, log_path):
        work_host = ws / ".tmp" / "openmvs_mesh"
        if entrypoint == openmvs_mesh.OPENMVS_DENSIFY_BIN:
            (work_host / "scene_dense_full.mvs").write_bytes(b"DENSE")
        elif entrypoint == openmvs_mesh.OPENMVS_RECONSTRUCT_BIN:
            mpd_val = inner_cmd[inner_cmd.index("--min-point-distance") + 1]
            mpd_tried.append(mpd_val)
            (work_host / "graphcut.mvs").write_bytes(b"GC")
            # First attempt simulates 32-bit IBFS truncation (<45% of 1_000_000 target faces -> tiny 2-face PLY)
            if float(mpd_val) < 3.1:
                v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
                f = np.array([[0, 1, 2]], dtype=np.int32)
            else:
                # Second attempt succeeds (simulate full mesh >= 45% of target)
                v = np.zeros((4, 3), dtype=np.float32)
                f = np.tile(np.array([[0, 1, 2]], dtype=np.int32), (500_000, 1))
            openmvs_mesh.write_binary_ply_mesh(work_host / "graphcut.ply", v, f)

    rep = openmvs_mesh.build_openmvs_mesh(
        ws,
        target_faces=1_000_000,
        min_point_distance=2.8,
        taubin_iters=0,
        refine_mesh=False,
        trim_outer_skirt=False,
        cleanup_intermediates=True,
        docker_exec=fake_docker,
    )
    assert mpd_tried == ["2.8", "3.1"]
    assert rep["effective_min_point_distance"] == pytest.approx(3.1)

