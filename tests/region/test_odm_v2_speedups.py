"""Unit tests verifying strictly lossless mathematical parity for region odm_v2 speedups."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from scene_recon.region.odm_v2 import (
    fast_create_tracks as fct,
    fast_match_features as fmf,
    fast_triangulate as ft,
)
from scene_recon.region.odm_v2.fast_reconstruct import IncrementalErrorTable


def _cpu_exact_l2_match(
    d1: np.ndarray, d2: np.ndarray, lowes_ratio: float = 0.8, symmetric: bool = True
) -> set[tuple[int, int]]:
    a = d1.astype(np.float64)
    b = d2.astype(np.float64)
    D2 = np.maximum(
        0.0,
        np.sum(a * a, axis=1, keepdims=True)
        + np.sum(b * b, axis=1, keepdims=True).T
        - 2.0 * (a @ b.T),
    )
    r2 = lowes_ratio * lowes_ratio

    p12 = np.argpartition(D2, 1, axis=1)[:, :2]
    rows = np.arange(len(a))
    v0 = D2[rows, p12[:, 0]]
    v1 = D2[rows, p12[:, 1]]
    sw1 = v1 < v0
    i1_12 = np.where(sw1, p12[:, 1], p12[:, 0])
    d1_12 = np.where(sw1, v1, v0)
    d2_12 = np.where(sw1, v0, v1)
    g12 = d1_12 < r2 * d2_12

    p21 = np.argpartition(D2, 1, axis=0)[:2, :]
    cols = np.arange(len(b))
    w0 = D2[p21[0, :], cols]
    w1 = D2[p21[1, :], cols]
    sw2 = w1 < w0
    i1_21 = np.where(sw2, p21[1, :], p21[0, :])
    d1_21 = np.where(sw2, w1, w0)
    d2_21 = np.where(sw2, w0, w1)
    g21 = d1_21 < r2 * d2_21

    if not symmetric:
        j = np.flatnonzero(g21)
        return set(zip(i1_21[j].tolist(), j.tolist()))
    ic = np.flatnonzero(g12)
    jc = i1_12[ic]
    mut = g21[jc] & (i1_21[jc] == ic)
    return set(zip(ic[mut].tolist(), jc[mut].tolist()))


@pytest.mark.skipif(not fmf.cuda_gpu_available(), reason="CUDA GPU not available")
def test_gpu_l2_matcher_exact_parity_symmetric_and_tiled() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(700, 128)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    # Create 350 noisy true correspondences + distractors
    d1 = np.vstack([base[:350], rng.normal(size=(260, 128)).astype(np.float32)])
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    d2 = np.vstack(
        [
            base[:350] + rng.normal(0, 0.08, size=(350, 128)).astype(np.float32),
            rng.normal(size=(300, 128)).astype(np.float32),
        ]
    )
    d2 /= np.linalg.norm(d2, axis=1, keepdims=True)

    ref_sym = _cpu_exact_l2_match(d1, d2, lowes_ratio=0.8, symmetric=True)
    ref_asym = _cpu_exact_l2_match(d1, d2, lowes_ratio=0.8, symmetric=False)
    assert len(ref_sym) > 250

    with fmf.GpuL2Matcher(tile_rows=3072, tile_cols=3072) as gm:
        got_sym = set(map(tuple, gm.match_descriptors(d1, d2, 0.8, True, "im1", "im2").tolist()))
        got_sym_cached = set(map(tuple, gm.match_descriptors(d1, d2, 0.8, True, "im1", "im2").tolist()))
        got_asym = set(map(tuple, gm.match_descriptors(d1, d2, 0.8, False, "im1", "im2").tolist()))

    assert got_sym == got_sym_cached
    assert got_sym == ref_sym
    assert got_asym == ref_asym

    # Force multi-tile accumulation (512 < 610, 650) and verify bit-for-bit identical output
    with fmf.GpuL2Matcher(tile_rows=512, tile_cols=512) as gm_tiled:
        got_tiled = set(map(tuple, gm_tiled.match_descriptors(d1, d2, 0.8, True).tolist()))
    assert got_tiled == got_sym


@pytest.mark.skipif(not ft.is_cpp_available(), reason="C++ compiler not available")
def test_fast_triangulate_full_and_robust_exact_recovery() -> None:
    rng = np.random.default_rng(42)
    n_shots = 12
    origins = rng.uniform([-40, -40, 85], [40, 40, 105], size=(n_shots, 3))
    pts_gt = rng.uniform([-25, -25, 0], [25, 25, 8], size=(60, 3))

    offsets = [0]
    sidx = []
    bw = []
    for t in range(len(pts_gt)):
        k = 6
        shots = rng.choice(n_shots, size=k, replace=False)
        rays = pts_gt[t] - origins[shots]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        # Inject one gross outlier into observation 0 for the second half of tracks
        if t >= 30:
            rays[0] = np.array([0.0, 0.0, -1.0])
            rays[0] = rays[0] + np.array([0.35, -0.25, 0.0])
            rays[0] /= np.linalg.norm(rays[0])
        sidx.extend(shots.tolist())
        bw.append(rays)
        offsets.append(len(sidx))

    offsets_a = np.array(offsets, dtype=np.int32)
    sidx_a = np.array(sidx, dtype=np.int32)
    bw_a = np.vstack(bw)

    v_full, x_full, _ = ft.triangulate_tracks_batch(
        offsets_a, sidx_a, bw_a, origins, 0.006, 1.0, 10, mode="FULL", num_threads=4
    )
    assert np.all(v_full[:30] == 1)
    assert np.max(np.linalg.norm(x_full[:30] - pts_gt[:30], axis=1)) < 1e-9

    v_rob, x_rob, inl_rob = ft.triangulate_tracks_batch(
        offsets_a, sidx_a, bw_a, origins, 0.006, 1.0, 10, mode="ROBUST", seed=99, num_threads=4
    )
    assert np.all(v_rob == 1)
    assert np.max(np.linalg.norm(x_rob - pts_gt, axis=1)) < 1e-9
    # Verify gross outlier at local index 0 was rejected on tracks 30..59
    for t in range(30, 60):
        assert inl_rob[offsets_a[t]] == 0
        assert np.all(inl_rob[offsets_a[t] + 1 : offsets_a[t + 1]] == 1)


@pytest.mark.skipif(not ft.is_cpp_available(), reason="C++ compiler not available")
def test_selfcal_brown_stage2_and_final_exact_parity() -> None:
    rng = np.random.default_rng(17)
    fx, fy = 1.185, 1.186
    cx, cy = -0.007, -0.024
    k1, k2, k3, p1, p2 = -0.019, 0.13, 0.60, -0.011, -0.001
    cam_t = (fx, fy, cx, cy, k1, k2, k3, p1, p2)
    scale = 1920.0

    def py_project_brown(Xc: np.ndarray) -> np.ndarray:
        x, y = Xc[0] / Xc[2], Xc[1] / Xc[2]
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
        return np.array([fx * xd + cx, fy * yd + cy])

    # 8 nadir-ish cameras
    n_shots = 8
    shot_R = np.zeros((n_shots, 3, 3), dtype=np.float64)
    shot_C = rng.uniform([-30, -30, 90], [30, 30, 100], size=(n_shots, 3))
    shot_t = np.zeros((n_shots, 3), dtype=np.float64)
    R_nadir = np.diag([1.0, -1.0, -1.0])
    for i in range(n_shots):
        shot_R[i] = R_nadir
        shot_t[i] = -shot_R[i] @ shot_C[i]

    pts_gt = rng.uniform([-15, -15, 0], [15, 15, 5], size=(40, 3))
    offsets = [0]
    sidx = []
    uv = []
    bw = []
    for X in pts_gt:
        for si in range(n_shots):
            Xc = shot_R[si] @ X + shot_t[si]
            pr = py_project_brown(Xc)
            d = X - shot_C[si]
            d /= np.linalg.norm(d)
            sidx.append(si)
            uv.append(pr)
            bw.append(d)
        offsets.append(len(sidx))

    offsets_a = np.array(offsets, dtype=np.int32)
    sidx_a = np.array(sidx, dtype=np.int32)
    uv_a = np.array(uv, dtype=np.float64)
    bw_a = np.array(bw, dtype=np.float64)

    tv2, xyz2, ov2 = ft.selfcal_stage2_retriangulate(
        offsets_a, sidx_a, uv_a, bw_a, shot_R, shot_t, shot_C, cam_t, scale, 3.5, 1.0, 1.0, 4
    )
    assert np.all(tv2 == 1)
    assert np.all(ov2 == 1)
    assert np.max(np.linalg.norm(xyz2 - pts_gt, axis=1)) < 1e-10

    tv3, ov3, errs3 = ft.selfcal_final_filter(
        offsets_a, xyz2, sidx_a, uv_a, shot_R, shot_t, shot_C, cam_t, scale, 3.0, 1.0, 1.0, 4
    )
    assert np.all(tv3 == 1)
    assert np.all(ov3 == 1)
    assert np.max(errs3) < 1e-9


def test_incremental_error_table_exact_parity() -> None:
    rng = np.random.default_rng(2026)

    class _DummyLM:
        def __init__(self, errs: dict[str, np.ndarray]) -> None:
            self.reprojection_errors = errs

    def _ref_distribution(points: dict[str, _DummyLM]) -> tuple[np.ndarray, float]:
        all_errors = []
        for lm in points.values():
            all_errors += list(lm.reprojection_errors.values())
        robust_mean = np.median(all_errors, axis=0)
        robust_std = 1.486 * float(np.median(np.linalg.norm(np.array(all_errors) - robust_mean, axis=1)))
        return robust_mean, robust_std

    pts = {
        str(i): _DummyLM({f"s{j}": rng.normal(0.0, 0.002, size=2) for j in range(int(rng.integers(2, 6)))})
        for i in range(500)
    }
    tbl = IncrementalErrorTable(initial_cap=128)
    tbl.rebuild_from_points(pts)

    # Apply mixed updates, insertions, and deletions
    for i in range(0, 120):
        pts[str(i)] = _DummyLM({f"s{j}": rng.normal(0.0, 0.004, size=2) for j in range(3)})
        tbl.update_track(str(i), pts[str(i)].reprojection_errors.values())
    for i in range(120, 210):
        del pts[str(i)]
        tbl.remove_track(str(i))
    for i in range(500, 560):
        pts[str(i)] = _DummyLM({f"s{j}": rng.normal(0.0, 0.001, size=2) for j in range(5)})
        tbl.update_track(str(i), pts[str(i)].reprojection_errors.values())

    ref_mean, ref_std = _ref_distribution(pts)
    got_mean, got_std = tbl.get_error_distribution()
    assert np.max(np.abs(ref_mean - got_mean)) < 1e-15
    assert abs(ref_std - got_std) < 1e-15

    cfg_auto = {"bundle_outlier_filtering_type": "AUTO", "bundle_outlier_auto_ratio": 3.0}
    ref_th = 3.0 * float(np.linalg.norm(ref_mean + ref_std))
    assert abs(tbl.get_actual_threshold(cfg_auto) - ref_th) < 1e-15


def test_fast_create_tracks_exact_equivalence_classes() -> None:
    images = ["im0.png", "im1.png", "im2.png", "im3.png"]
    n_feats = [10, 10, 10, 10]
    matches = {
        # Good 3-view track: (0,1)-(1,2)-(2,3)
        ("im0.png", "im1.png"): np.array([[1, 2], [4, 5], [7, 8]], dtype=np.int32),
        ("im1.png", "im2.png"): np.array([[2, 3], [5, 6]], dtype=np.int32),
        # Corrupt track with duplicate image im0: (0,4)-(1,5)-(2,6)-(0,9) -> must be rejected!
        ("im2.png", "im0.png"): np.array([[6, 9]], dtype=np.int32),
        # Good 2-view track: (0,7)-(1,8) -> kept for min_length=2, dropped for min_length=3
    }

    tids2, ims2, fids2, nt2 = fct.build_good_tracks_from_matches(images, n_feats, matches, min_length=2)
    assert nt2 == 2
    groups2: dict[int, set[tuple[str, int]]] = {}
    for t, ii, fi in zip(tids2.tolist(), ims2.tolist(), fids2.tolist()):
        groups2.setdefault(t, set()).add((images[ii], fi))
    expected2 = {
        frozenset({("im0.png", 1), ("im1.png", 2), ("im2.png", 3)}),
        frozenset({("im0.png", 7), ("im1.png", 8)}),
    }
    assert {frozenset(g) for g in groups2.values()} == expected2

    tids3, ims3, fids3, nt3 = fct.build_good_tracks_from_matches(images, n_feats, matches, min_length=3)
    assert nt3 == 1
    assert set(zip([images[i] for i in ims3.tolist()], fids3.tolist())) == {
        ("im0.png", 1),
        ("im1.png", 2),
        ("im2.png", 3),
    }


def test_brown_outlier_engine_cpp_kernels_exact_parity() -> None:
    if not ft.is_cpp_available():
        pytest.skip("g++ / OpenMP unavailable")
    rng = np.random.default_rng(77)

    fx, fy, cx, cy = 1.15, 1.151, -0.005, 0.012
    k1, k2, k3, p1, p2 = -0.105, 0.145, 0.08, 0.0018, -0.0006
    cam_t = (fx, fy, cx, cy, k1, k2, k3, p1, p2)

    shot_R = np.zeros((5, 3, 3), dtype=np.float64)
    shot_t = np.zeros((5, 3), dtype=np.float64)
    for s in range(5):
        ang = 0.08 * (s - 2)
        c, sn = np.cos(ang), np.sin(ang)
        R = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]], dtype=np.float64)
        C = np.array([10.0 * s - 20.0, 3.0 * np.sin(s), 0.0], dtype=np.float64)
        shot_R[s] = R
        shot_t[s] = -(R @ C)

    pts = rng.uniform([-12.0, -8.0, 30.0], [12.0, 8.0, 60.0], size=(80, 3))
    n_obs = 80 * 5
    slots = np.arange(n_obs, dtype=np.int32)
    lpt = np.repeat(np.arange(80, dtype=np.int32), 5)
    sidx = np.tile(np.arange(5, dtype=np.int32), 80)

    ref_proj = np.empty((n_obs, 2), dtype=np.float64)
    for k in range(n_obs):
        Xc = shot_R[sidx[k]] @ pts[lpt[k]] + shot_t[sidx[k]]
        xn, yn = Xc[0] / Xc[2], Xc[1] / Xc[2]
        r2 = xn * xn + yn * yn
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + 2.0 * p2 * xn * yn + p1 * (r2 + 2.0 * yn * yn)
        ref_proj[k, 0] = fx * xd + cx
        ref_proj[k, 1] = fy * yd + cy

    noise = rng.normal(0.0, 0.0015, size=(n_obs, 2))
    obs_uv = ref_proj - noise
    errs_out = np.zeros((n_obs, 2), dtype=np.float64)

    ft.update_reproj_errors_brown(
        slots, lpt, sidx, obs_uv, pts, shot_R, shot_t, cam_t, errs_out, num_threads=4
    )
    assert np.max(np.abs(errs_out - noise)) < 1e-14

    for m in (n_obs, n_obs - 1):
        sub = errs_out[:m]
        ref_mean = np.median(sub, axis=0)
        ref_std = 1.486 * float(np.median(np.linalg.norm(sub - ref_mean, axis=1)))
        got_mean, got_std = ft.exact_error_distribution(sub, m)
        assert np.max(np.abs(ref_mean - got_mean)) < 1e-15
        assert abs(ref_std - got_std) < 1e-15


@pytest.mark.skipif(not ft.is_cpp_available(), reason="C++ compiler not available")
def test_prebuilt_so_loads_without_compiler(tmp_path: Path) -> None:
    """Verify host-prebuilt `.so` files load when `g++` is absent (stock ODM 3.6.1-gpu)."""
    tri_so = ft.prebuild_so(str(tmp_path))
    uf_so = fct.prebuild_so(str(tmp_path))
    assert tri_so and os.path.exists(tri_so)
    assert uf_so and os.path.exists(uf_so)

    old_tri_cache = ft._LIB_CACHE
    old_uf_cache = fct._UF_LIB_CACHE
    try:
        ft._LIB_CACHE = None
        fct._UF_LIB_CACHE = None
        with (
            mock.patch.dict(os.environ, {"TMPDIR": str(tmp_path)}),
            mock.patch("shutil.which", return_value=None),
        ):
            assert ft.is_cpp_available()
            assert fct._get_uf_lib() is not None
    finally:
        ft._LIB_CACHE = old_tri_cache
        fct._UF_LIB_CACHE = old_uf_cache
