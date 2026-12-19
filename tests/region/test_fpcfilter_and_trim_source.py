"""Unit tests for Stacking Win A: FPCFilter threshold and trim_mesh_outer_skirt point-cloud source."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scene_recon.region.odm_v2 import openmvs_mesh, runner
from scene_recon.region.odm_v2.mesh_quality import read_ply_mesh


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


def _write_fake_recon_json(path: Path, cam_centers: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shots = {}
    for i, c in enumerate(cam_centers):
        shots[f"img_{i:04d}.jpg"] = {
            "rotation": [0.0, 0.0, 0.0],
            "translation": [-float(c[0]), -float(c[1]), -float(c[2])],
        }
    path.write_text(json.dumps([{"shots": shots, "points": {}}]), encoding="utf-8")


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
            v10 = v00 + 1
            v01 = (j + 1) * nx + i
            v11 = v01 + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    return verts, np.asarray(faces, dtype=np.int32)


def test_resolve_trim_point_cloud_prefers_scene_dense_with_filterpoints_fallback(tmp_path: Path):
    odm_in = tmp_path / "odm_input"
    dense_ply = odm_in / "opensfm" / "undistorted" / "openmvs" / "scene_dense.ply"
    filt_ply = odm_in / "odm_filterpoints" / "point_cloud.ply"

    # Neither exists -> FileNotFoundError mentioning both paths
    with pytest.raises(FileNotFoundError, match="scene_dense.ply"):
        openmvs_mesh.resolve_trim_point_cloud(odm_in)

    # Only filterpoints exists -> fallback cleanly
    _write_binary_ply_points(filt_ply, np.array([[0.0, 0.0, 100.0]], dtype=np.float32))
    assert openmvs_mesh.resolve_trim_point_cloud(odm_in) == filt_ply

    # Empty 0-byte scene_dense.ply -> still falls back to filterpoints
    dense_ply.parent.mkdir(parents=True, exist_ok=True)
    dense_ply.write_bytes(b"")
    assert openmvs_mesh.resolve_trim_point_cloud(odm_in) == filt_ply

    # Valid non-empty scene_dense.ply -> strictly preferred over filterpoints
    _write_binary_ply_points(dense_ply, np.array([[0.0, 0.0, 100.0]], dtype=np.float32))
    assert openmvs_mesh.resolve_trim_point_cloud(odm_in) == dense_ply


def test_build_openmvs_mesh_trims_with_scene_dense_preserving_low_density_ground_and_rejecting_sky_ghosts(
    tmp_path: Path,
):
    """When both scene_dense.ply and filterpoints exist, build_openmvs_mesh trims against scene_dense.ply.

    Simulates the Bislah/Dvira/Raba bug:
      - Dense core covers [0..100] x [0..100] at z=100 m (present in both clouds).
      - Valid low-density ground patch covers [100..180] x [0..100] at z=100 m
        (present in scene_dense.ply, completely erased from odm_filterpoints/point_cloud.ply!).
      - Raw OpenMVS mesh covers the full [0..180] x [0..100] terrain PLUS a floating
        sky-ghost shell above cruise cameras (z=210 m) and an underground plunge (z=40 m).
    """
    ws = tmp_path / "ws"
    odm_in = ws / "odm_input"
    mvs_dir = odm_in / "opensfm" / "undistorted" / "openmvs"
    (mvs_dir / "depthmaps").mkdir(parents=True)
    (mvs_dir / "scene.mvs").write_bytes(b"MVS")
    (mvs_dir / "depthmaps" / "depth0000.dmap").write_bytes(b"DMAP")

    # Cruise cameras at z=185 m across [0..180] x [0..100]
    cx, cy = np.meshgrid(np.arange(10.0, 175.0, 20.0), np.arange(10.0, 95.0, 20.0))
    cams = np.column_stack([cx.ravel(), cy.ravel(), np.full(cx.size, 185.0)])
    _write_fake_recon_json(odm_in / "opensfm" / "undistorted" / "reconstruction.json", cams)

    # Dense core [0..100] x [0..100]
    px_core, py_core = np.meshgrid(
        np.arange(0.0, 101.0, 2.0, dtype=np.float32),
        np.arange(0.0, 101.0, 2.0, dtype=np.float32),
    )
    core_pts = np.stack([px_core.ravel(), py_core.ravel(), np.full(px_core.size, 100.0, dtype=np.float32)], axis=1)

    # Sparse valid ground patch [102..180] x [0..100] (erased by old FPCFilter --pc-filter 3.0!)
    px_sp, py_sp = np.meshgrid(
        np.arange(102.0, 181.0, 2.0, dtype=np.float32),
        np.arange(0.0, 101.0, 2.0, dtype=np.float32),
    )
    sparse_pts = np.stack([px_sp.ravel(), py_sp.ravel(), np.full(px_sp.size, 100.0, dtype=np.float32)], axis=1)

    # Add a few isolated sky/underground outlier points inside scene_dense.ply to confirm
    # estimate_ground_and_footprint's ceiling + p05 + 60m opening stays immune without FPCFilter
    outliers = np.array(
        [
            [50.0, 50.0, 220.0],
            [60.0, 60.0, 215.0],
            [50.0, 50.0, 20.0],
        ],
        dtype=np.float32,
    )

    dense_ply = mvs_dir / "scene_dense.ply"
    filt_ply = odm_in / "odm_filterpoints" / "point_cloud.ply"
    _write_binary_ply_points(dense_ply, np.vstack([core_pts, sparse_pts, outliers]))
    _write_binary_ply_points(filt_ply, core_pts)

    # Full terrain mesh [0..180] x [0..100] + sky-ghost shell (z=210 m) + underground plunge (z=40 m)
    v_terr, f_terr = _build_grid_mesh(46, 26, x0=0.0, y0=0.0, step=4.0, z_base=100.0)
    v_sky, f_sky = _build_grid_mesh(15, 15, x0=30.0, y0=20.0, step=3.0, z_base=210.0)
    f_sky = f_sky[:, ::-1] + len(v_terr)
    v_plg, f_plg = _build_grid_mesh(8, 8, x0=120.0, y0=30.0, step=3.0, z_base=40.0)
    f_plg = f_plg + len(v_terr) + len(v_sky)
    v_all = np.vstack([v_terr, v_sky, v_plg])
    f_all = np.vstack([f_terr, f_sky, f_plg])

    def fake_docker(image, workspace, inner_cmd, *, entrypoint, gpus, memory, log_path):
        work_host = ws / ".tmp" / "openmvs_mesh"
        if entrypoint == openmvs_mesh.OPENMVS_DENSIFY_BIN:
            (work_host / "scene_dense_full.mvs").write_bytes(b"DENSE_MVS")
        elif entrypoint == openmvs_mesh.OPENMVS_RECONSTRUCT_BIN:
            (work_host / "graphcut.mvs").write_bytes(b"GC_MVS")
            openmvs_mesh.write_binary_ply_mesh(work_host / "graphcut.ply", v_all, f_all)

    summary = openmvs_mesh.build_openmvs_mesh(
        ws,
        target_faces=5000,
        taubin_iters=0,
        refine_mesh=False,
        trim_outer_skirt=True,
        cleanup_intermediates=True,
        docker_exec=fake_docker,
    )

    trim_sum = summary["trim_summary"]
    assert Path(trim_sum["point_cloud"]).resolve() == dense_ply.resolve()
    assert trim_sum["camera_ceiling_applied"] is True
    assert trim_sum["out_faces"] == len(f_terr)
    assert trim_sum["z_min_after"] == pytest.approx(100.0, abs=1e-2)
    assert trim_sum["z_max_after"] == pytest.approx(100.0, abs=1e-2)
    assert trim_sum["components_kept"] == 1

    # Confirm 100% of the low-density ground patch [100..180] survived (zero hole punched!)
    v_out, f_out = read_ply_mesh(odm_in / "odm_meshing" / "odm_mesh.ply")
    cents = v_out[f_out].mean(axis=1)
    assert int(np.sum(cents[:, 0] >= 100.0)) == int(np.sum(v_terr[f_terr].mean(axis=1)[:, 0] >= 100.0))
    assert float(v_out[:, 2].max()) == pytest.approx(100.0, abs=1e-2)


def test_runner_pc_filter_default_and_stage8_stage10_wiring(tmp_path: Path, monkeypatch):
    ap = runner.build_arg_parser()
    base = [
        "--site", "bislah",
        "--workspace", str(tmp_path / "ws"),
        "--images-dir", str(tmp_path),
        "--geo-txt", str(tmp_path / "geo.txt"),
        "--cameras-json", str(tmp_path / "cameras.json"),
    ]
    args = ap.parse_args(base)
    assert args.pc_filter == pytest.approx(15.0)

    # Explicit override to 0 (disable statistical filter) or custom threshold still works
    assert ap.parse_args(base + ["--pc-filter", "0"]).pc_filter == pytest.approx(0.0)
    assert ap.parse_args(base + ["--pc-filter", "20.0"]).pc_filter == pytest.approx(20.0)

    # Verify Stage 8 passes --pc-filter 15.0 to ODM, legacy poisson path uses scene_dense.ply for trim,
    # and Stage 10 provenance records pc_filter=15.0 and fpc15.
    ws = tmp_path / "ws"
    odm_in = ws / "odm_input"
    georef = odm_in / "odm_georeferencing"
    georef.mkdir(parents=True)
    (georef / "coords.txt").write_text("WGS84 UTM 36N\n679439 3425302\n")
    (georef / "proj.txt").write_text("+proj=utm +zone=36 +datum=WGS84 +units=m +no_defs\n")
    (odm_in / "odm_meshing").mkdir(parents=True)
    (odm_in / "odm_meshing" / "odm_mesh.ply").write_bytes(b"PLY")

    dense_ply = odm_in / "opensfm" / "undistorted" / "openmvs" / "scene_dense.ply"
    filt_ply = odm_in / "odm_filterpoints" / "point_cloud.ply"
    _write_binary_ply_points(dense_ply, np.array([[0.0, 0.0, 100.0]], dtype=np.float32))
    _write_binary_ply_points(filt_ply, np.array([[0.0, 0.0, 100.0]], dtype=np.float32))

    docker_calls: list[list[str]] = []
    trim_pc_seen: list[Path] = []

    def fake_docker_run(image, workspace, inner_cmd, entrypoint=None, gpus=False, memory="54g", **kwargs):
        docker_calls.append(list(inner_cmd))

    def fake_trim(in_mesh, pc_ply, out_mesh, **kwargs):
        trim_pc_seen.append(Path(pc_ply))
        Path(out_mesh).write_bytes(b"TRIMMED")
        return {"point_cloud": str(pc_ply)}

    monkeypatch.setattr(runner, "docker_run", fake_docker_run)
    monkeypatch.setattr(openmvs_mesh, "trim_mesh_outer_skirt", fake_trim)

    runner.main(
        base
        + [
            "--mesh-method", "poisson",
            "--no-custom-texrecon-datacost",
            "--from-stage", "mesh_ortho",
            "--stop-after", "mesh_ortho",
        ]
    )

    assert len(docker_calls) >= 1
    first_cmd = docker_calls[0]
    assert "--pc-filter" in first_cmd
    assert first_cmd[first_cmd.index("--pc-filter") + 1] == "15.0"
    assert trim_pc_seen == [dense_ply]

    runner.main(
        base
        + [
            "--mesh-method", "poisson",
            "--no-custom-texrecon-datacost",
            "--from-stage", "provenance",
            "--stop-after", "provenance",
        ]
    )

    prov = json.loads((odm_in / "provenance.json").read_text(encoding="utf-8"))
    assert prov["dense_mesh_recipe"]["pc_filter"] == pytest.approx(15.0)
    assert "-fpc15-" in prov["cloud_role"]


def test_camera_ceiling_filter_strips_far_horizon_xy_specks(tmp_path: Path) -> None:
    """Far-horizon XY specks (> max_xy_pad_m outside camera bbox) must be stripped so
    `odm_25dmeshing` never bloats `mesh_dsm.tif` under relaxed `--pc-filter 15.0`."""
    from scene_recon.region.odm_v2.run_openmvs_dense import filter_ply_by_camera_ceiling

    rng = np.random.default_rng(7)
    cams = np.column_stack([
        rng.uniform(-100.0, 100.0, size=40),
        rng.uniform(-100.0, 100.0, size=40),
        np.full(40, 100.0),
    ])
    good = np.column_stack([
        rng.uniform(-150.0, 150.0, size=500),
        rng.uniform(-150.0, 150.0, size=500),
        rng.uniform(10.0, 20.0, size=500),
    ])
    sky = np.array([[0.0, 0.0, 120.0], [10.0, -10.0, 95.0]])
    far_horizon = np.array([[900.0, 950.0, 15.0], [-700.0, 10.0, 14.0], [0.0, -800.0, 16.0]])
    pts = np.vstack([good, sky, far_horizon])

    ply_path = tmp_path / "scene_dense.ply"
    _write_binary_ply_points(ply_path, pts)

    res = filter_ply_by_camera_ceiling(ply_path, cams, ceiling_margin_m=10.0, max_xy_pad_m=350.0)
    assert res["applied"] is True
    assert res["rewrote_file"] is True
    assert res["n_before"] == len(pts)
    assert res["n_after"] == len(good)
    assert res["z_stripped_pts"] == len(sky)
    assert res["xy_stripped_pts"] == len(far_horizon)

