"""Unit tests for Wave 1A synthetic flight camera undistortion, defaults, and WebODM 4K texture import."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_brown_camera_priority_and_fallback(tmp_path):
    rw = _load_module("render_worker_test", REPO_ROOT / "tools/synthetic_flights/render_worker.py")

    # 1. Absent -> None
    assert rw.parse_brown_camera(tmp_path) is None

    # 2. Fallback to opensfm/reconstruction.json when cameras.json absent
    (tmp_path / "opensfm").mkdir()
    rec_cam = {
        "v2   1920 1080 brown 0.85": {
            "projection_type": "brown",
            "width": 1920,
            "height": 1080,
            "focal_x": 1.12,
            "focal_y": 1.13,
            "c_x": 0.005,
            "c_y": 0.011,
            "k1": -0.11,
            "k2": 0.17,
            "p1": 0.0005,
            "p2": 0.0004,
            "k3": 0.05,
        }
    }
    (tmp_path / "opensfm/reconstruction.json").write_text(json.dumps([{"cameras": rec_cam}]))
    cam = rw.parse_brown_camera(tmp_path)
    assert cam is not None
    assert cam["focal_x"] == pytest.approx(1.12)
    assert cam["c_y"] == pytest.approx(0.011)
    assert cam["k3"] == pytest.approx(0.05)

    # 3. cameras.json takes precedence over opensfm/reconstruction.json
    cams_json = {
        "cam0": {
            "projection_type": "brown",
            "width": 1920,
            "height": 1080,
            "focal_x": 1.1263,
            "focal_y": 1.1273,
            "c_x": 0.0061,
            "c_y": 0.0110,
            "k1": -0.1102,
            "k2": 0.1744,
            "p1": 0.00058,
            "p2": 0.00057,
            "k3": 0.0576,
        }
    }
    (tmp_path / "cameras.json").write_text(json.dumps(cams_json))
    cam2 = rw.parse_brown_camera(tmp_path)
    assert cam2 is not None
    assert cam2["focal_x"] == pytest.approx(1.1263)
    assert cam2["c_x"] == pytest.approx(0.0061)


def test_brown_to_pinhole_undistort_subpixel_alignment():
    """Synthesize a Brown-distorted frame with Eitan's refined camera (~21px vertical shift + k1/k2/k3)
    and verify undistortion aligns every projected landmark to its exact pinhole coordinate."""
    rw = _load_module("render_worker_undist_test", REPO_ROOT / "tools/synthetic_flights/render_worker.py")

    w, h = 1920, 1080
    brown_cam = {
        "projection_type": "brown",
        "width": w,
        "height": h,
        "focal_x": 1.1263174864,
        "focal_y": 1.1272560922,
        "c_x": 0.0061140421,   # ~+11.7 px horizontal shift
        "c_y": 0.0109940245,   # ~+21.1 px vertical shift
        "k1": -0.1102309818,
        "k2": 0.1744487287,
        "p1": 0.0005807274,
        "p2": 0.0005759868,
        "k3": 0.0576110886,
    }
    persp_cam = {"width": w, "height": h, "focal": 1.1267867893}
    K_pinhole = rw.build_intrinsics(persp_cam, w, h)
    K_brown, dist_brown = rw.brown_camera_matrices(brown_cam)

    # Create 3D grid of points at Z=1.0 spanning the FOV
    xs = np.linspace(-0.32, 0.32, 5)
    ys = np.linspace(-0.18, 0.18, 3)
    pts_3d = np.array([[x, y, 1.0] for y in ys for x in xs], dtype=np.float64)

    # Exact distorted pixel locations (where raw drone video sees them)
    rvec = np.zeros(3, dtype=np.float64)
    tvec = np.zeros(3, dtype=np.float64)
    pts_brown, _ = cv2.projectPoints(pts_3d, rvec, tvec, K_brown, dist_brown)
    pts_brown = pts_brown.reshape(-1, 2)

    # Exact pinhole pixel locations (where MeshRenderer renders them)
    pts_pinhole, _ = cv2.projectPoints(pts_3d, rvec, tvec, K_pinhole, np.zeros(5))
    pts_pinhole = pts_pinhole.reshape(-1, 2)

    # Sanity check: raw vs pinhole originally differs by > 20 px!
    raw_err = np.linalg.norm(pts_brown - pts_pinhole, axis=1)
    assert float(np.median(raw_err)) > 20.0

    # Paint crisp Gaussian blobs at each distorted position on a raw 1920x1080 frame
    raw_img = np.zeros((h, w, 3), dtype=np.uint8)
    for bx, by in pts_brown:
        cv2.circle(raw_img, (int(round(bx)), int(round(by))), 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    # Undistort using our LUT at native 1920x1080
    m1, m2 = rw.build_brown_to_pinhole_undistort_maps(brown_cam, K_pinhole, w, h)
    undist_img = cv2.remap(raw_img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # Measure centroid of each undistorted blob vs exact pinhole projection
    errs = []
    gray = undist_img[:, :, 0].astype(np.float64)
    for px, py in pts_pinhole:
        ix, iy = int(round(px)), int(round(py))
        patch = gray[iy - 10 : iy + 11, ix - 10 : ix + 11]
        assert patch.sum() > 0.0
        yy, xx = np.mgrid[iy - 10 : iy + 11, ix - 10 : ix + 11]
        cx = float((xx * patch).sum() / patch.sum())
        cy = float((yy * patch).sum() / patch.sum())
        errs.append(float(np.hypot(cx - px, cy - py)))
    assert float(np.max(errs)) < 0.65

    # Also verify SBS 960x540 downscale path via RawVideoSegmentReader._undistort_and_resize
    K_sbs = rw.build_intrinsics(persp_cam, 960, 540)
    reader = object.__new__(rw.RawVideoSegmentReader)
    reader.brown_cam = brown_cam
    reader.K_synth = K_sbs
    reader._remap_key = None
    reader._remap_maps = None
    reader._remap_at_native = False

    sbs_img = reader._undistort_and_resize(raw_img, 960, 540)
    assert sbs_img.shape == (540, 960, 3)
    gray_sbs = sbs_img[:, :, 0].astype(np.float64)
    pts_sbs, _ = cv2.projectPoints(pts_3d, rvec, tvec, K_sbs, np.zeros(5))
    pts_sbs = pts_sbs.reshape(-1, 2)
    sbs_errs = []
    for px, py in pts_sbs:
        ix, iy = int(round(px)), int(round(py))
        patch = gray_sbs[iy - 6 : iy + 7, ix - 6 : ix + 7]
        assert patch.sum() > 0.0
        yy, xx = np.mgrid[iy - 6 : iy + 7, ix - 6 : ix + 7]
        cx = float((xx * patch).sum() / patch.sum())
        cy = float((yy * patch).sum() / patch.sum())
        sbs_errs.append(float(np.hypot(cx - px, cy - py)))
    assert float(np.max(sbs_errs)) < 0.65


def test_synthetic_flights_cli_defaults():
    sf = _load_module("synthetic_flights_test", REPO_ROOT / "tools/synthetic_flights/synthetic_flights.py")
    args = sf.parse_args(["--site", "eitan", "--odm-dir", "/tmp/odm", "--output-dir", "/tmp/out"])
    assert args.width == 1920
    assert args.height == 1080
    assert args.sbs_panel_width == 960
    assert args.sbs_panel_height == 540

    args_ovr = sf.parse_args([
        "--site", "eitan", "--odm-dir", "/tmp/odm", "--output-dir", "/tmp/out",
        "--width", "1280", "--height", "720",
    ])
    assert args_ovr.width == 1280
    assert args_ovr.height == 720


@pytest.mark.parametrize(
    ("spec_override", "sizes_in", "expected_sizes"),
    [
        # Default 4096: preserves 4096x4096 and 3000x2000; downscales 5000x2500 -> 4096x2048
        (
            {},
            {"a_4k.png": (4096, 4096), "b_3k.png": (3000, 2000), "c_5k.png": (5000, 2500)},
            {"a_4k.png": (4096, 4096), "b_3k.png": (3000, 2000), "c_5k.png": (4096, 2048)},
        ),
        # Explicit max_texture_size=1024 overrides threshold
        (
            {"max_texture_size": 1024},
            {"a_2k.png": (2048, 1024), "b_small.png": (512, 512)},
            {"a_2k.png": (1024, 512), "b_small.png": (512, 512)},
        ),
    ],
)
def test_webodm_import_experiment_preserves_4k_textures(
    tmp_path, monkeypatch, spec_override, sizes_in, expected_sizes
):
    """Execute tools/webodm_review/scripts/import_experiment.py with stubbed Django/WebODM modules."""
    native = tmp_path / "native"
    media = tmp_path / "media"
    task_root = tmp_path / "task_dir"
    for folder in ("odm_orthophoto", "odm_georeferencing", "odm_texturing", "odm_report", "images"):
        (native / folder).mkdir(parents=True)
    (media / "review-sites").mkdir(parents=True)

    (native / "provenance.json").write_text(json.dumps({"mesh_sha256": "abc123", "cloud_role": "test"}))
    (native / "images.json").write_text("[]")
    (native / "cameras.json").write_text("{}")
    (native / "odm_report" / "shots.geojson").write_text(json.dumps({"features": [{"id": 1}]}))

    for fname, (w, h) in sizes_in.items():
        Image.new("RGB", (w, h), color=(40, 120, 60)).save(native / "odm_texturing" / fname, compress_level=1)

    (media / "review-sites" / "eitan.json").write_text(json.dumps({"site": "eitan", "tasks": {}}))

    spec = {
        "site": "eitan",
        "project": 1,
        "variant": "exp_v1",
        "name": "Exp 4K",
        "label": "Exp 4K",
        "source": str(native),
        **spec_override,
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    monkeypatch.setenv("REVIEW_IMPORT_SPEC", str(spec_path))
    monkeypatch.setattr("time.sleep", lambda _s: None)

    # Build lightweight stub modules for django / app / nodeodm / worker
    class _FakeStatus:
        RUNNING = 20
        COMPLETED = 40

    class _FakeProject:
        pk = 1

        class objects:
            @staticmethod
            def get(pk):
                return _FakeProject()

    class _FakeTask:
        def __init__(self, name):
            self.pk = "task-uuid-1"
            self.name = name
            self.partial = True
            self.status = _FakeStatus.RUNNING
            self.last_error = None
            self.pending_action = None
            self.images_count = 0

        def create_task_directories(self):
            (task_root / "assets").mkdir(parents=True, exist_ok=True)

        def assets_path(self, *parts):
            return str(task_root / "assets" / Path(*parts))

        def task_path(self, *parts):
            return str(task_root / Path(*parts))

        def save(self):
            pass

        def refresh_from_db(self):
            self.status = _FakeStatus.COMPLETED

        class objects:
            @staticmethod
            def get_or_create(project, name, defaults=None):
                return _FakeTask(name), True

    django_mod = types.ModuleType("django")
    django_conf = types.ModuleType("django.conf")
    django_conf.settings = types.SimpleNamespace(MEDIA_ROOT=str(media))
    app_mod = types.ModuleType("app")
    app_models = types.ModuleType("app.models")
    app_models.Project = _FakeProject
    app_models.Task = _FakeTask
    app_pending = types.ModuleType("app.pending_actions")
    app_pending.IMPORT = 1
    app_mod.pending_actions = app_pending
    nodeodm_mod = types.ModuleType("nodeodm")
    nodeodm_sc = types.ModuleType("nodeodm.status_codes")
    nodeodm_sc.RUNNING = _FakeStatus.RUNNING
    nodeodm_sc.COMPLETED = _FakeStatus.COMPLETED
    nodeodm_mod.status_codes = nodeodm_sc
    worker_mod = types.ModuleType("worker")
    worker_tasks = types.ModuleType("worker.tasks")
    worker_tasks.process_task = types.SimpleNamespace(delay=lambda _pk: None)

    for mod_name, mod_obj in {
        "django": django_mod,
        "django.conf": django_conf,
        "app": app_mod,
        "app.models": app_models,
        "app.pending_actions": app_pending,
        "nodeodm": nodeodm_mod,
        "nodeodm.status_codes": nodeodm_sc,
        "worker": worker_mod,
        "worker.tasks": worker_tasks,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    script_path = REPO_ROOT / "tools/webodm_review/scripts/import_experiment.py"
    ns: dict = {}
    exec(compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec"), ns)

    for fname, exp_wh in expected_sizes.items():
        dst_png = task_root / "assets" / "odm_texturing" / fname
        assert dst_png.is_file()
        with Image.open(dst_png) as im:
            assert im.size == exp_wh
