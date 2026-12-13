"""Unit tests for region-odm-v2 package, stage ordering, and stock image command construction."""
from __future__ import annotations

import ast
import json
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


def test_roll_flip_detector_relative_to_median():
    """Dominant oblique poses (R12>0) must not be mass-marked bad under relative gates."""
    src = (PKG / "repair_rolled_shots.py").read_text()
    # Absolute nadir-only gates retired
    assert "r12_hi = min(-0.2" not in src
    assert "R[2, 2]) >= 0.0" not in src or "accept_r22" in src
    assert "r12_med - 0.30" in src
    assert "r12_med + 0.30" in src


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
    ):
        assert (PKG / name).is_file(), name
        # Scripts must parse as Python
        ast.parse((PKG / name).read_text())
