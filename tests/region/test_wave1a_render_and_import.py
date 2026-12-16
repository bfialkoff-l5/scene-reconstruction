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
    assert args.crosshatch_duration_s == pytest.approx(120.0)
    assert args.crosshatch_angles == 4
    assert args.crosshatch_legs == 2
    assert args.crosshatch_alt_low == pytest.approx(22.0)
    assert args.crosshatch_alt_high == pytest.approx(75.0)
    assert args.crosshatch_alt_cycles == pytest.approx(5.0)
    assert args.crosshatch_pitch_low == pytest.approx(-27.0)
    assert args.crosshatch_pitch_high == pytest.approx(-37.0)
    assert args.crosshatch_inward_bias == pytest.approx(0.22)

    clips = sf.build_default_clips(args)
    assert [c["id"] for c in clips] == ["gt_original", "novel_crosshatch"]
    assert clips[0]["mode"] == "gt_original"
    assert clips[0]["duration_s"] == pytest.approx(30.0)
    assert clips[1]["mode"] == "novel_crosshatch"
    assert clips[1]["group"] == "novel"
    assert clips[1]["duration_s"] == pytest.approx(120.0)
    assert clips[1]["n_angles"] == 4
    assert clips[1]["legs_per_angle"] == 2
    assert clips[1]["alt_low_m"] == pytest.approx(22.0)
    assert clips[1]["alt_high_m"] == pytest.approx(75.0)
    assert clips[1]["alt_cycles"] == pytest.approx(5.0)
    assert clips[1]["pitch_low_deg"] == pytest.approx(-27.0)
    assert clips[1]["pitch_high_deg"] == pytest.approx(-37.0)
    assert clips[1]["min_agl_m"] >= 18.0

    # Deprecated --alt-deltas / --figure8-* flags remain accepted for backward compatibility
    args_ovr = sf.parse_args([
        "--site", "eitan", "--odm-dir", "/tmp/odm", "--output-dir", "/tmp/out",
        "--width", "1280", "--height", "720",
        "--alt-deltas", "-25", "-42",
        "--figure8-alt-high", "55",
    ])
    assert args_ovr.width == 1280
    assert args_ovr.height == 720
    assert [c["id"] for c in sf.build_default_clips(args_ovr)] == ["gt_original", "novel_crosshatch"]


def _make_synthetic_dsm(rw, radius_m: float = 280.0, axis_rad: float = 0.35, add_canopy_bump: bool = True):
    """Build a realistic in-memory LocalDSM with elliptical core, gentle terrain slope, and canopy obstacle."""
    from scipy import ndimage

    res = 2.0
    half_ext = max(radius_m + 60.0, 140.0)
    x0, y0 = -half_ext, -half_ext
    nx = int(round((2.0 * half_ext) / res)) + 1
    ny = int(round((2.0 * half_ext) / res)) + 1
    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = y0 + (np.arange(ny) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)

    core_mask = (xx / radius_m) ** 2 + (yy / (radius_m * 0.85)) ** 2 <= 1.0
    core_dist_m = (ndimage.distance_transform_edt(core_mask) * res).astype(np.float32)

    z_smooth = (100.0 + 0.02 * xx - 0.015 * yy).astype(np.float32)
    z_canopy = (z_smooth + 2.0).astype(np.float32)
    if add_canopy_bump:
        bump = 12.0 * np.exp(-((xx - 15.0) ** 2 + (yy + 10.0) ** 2) / (2.0 * 18.0 ** 2))
        z_canopy = (z_canopy + bump).astype(np.float32)

    dsm = object.__new__(rw.LocalDSM)
    dsm.res = res
    dsm.x0 = x0
    dsm.y0 = y0
    dsm.nx = nx
    dsm.ny = ny
    dsm.z_med = z_smooth.copy()
    dsm.z_p90 = z_canopy.copy()
    dsm.z_smooth = z_smooth
    dsm.z_canopy = z_canopy
    dsm.counts = np.where(core_mask, 10, 0).astype(np.int32)
    dsm.valid_mask = core_mask.copy()
    dsm.core_mask = core_mask
    dsm.core_dist_m = core_dist_m
    dsm.core_center = np.array([0.0, 0.0], dtype=np.float64)
    dsm.core_radius_m = float(core_dist_m.max())
    dsm.core_axis_rad = float(axis_rad)
    dsm.core_major_m = float(2.0 * radius_m)
    dsm.core_minor_m = float(2.0 * radius_m * 0.85)
    dsm.bounds_local = np.array([-radius_m, -radius_m * 0.85, radius_m, radius_m * 0.85], dtype=np.float64)
    dsm.mesh_outline = np.zeros((0, 2), dtype=np.float64)
    dsm.core_outline = np.zeros((0, 2), dtype=np.float64)
    return dsm


def test_build_novel_crosshatch_trajectory_geometry_safety_and_cycling():
    rw = _load_module("render_worker_crosshatch_test", REPO_ROOT / "tools/synthetic_flights/render_worker.py")
    dsm = _make_synthetic_dsm(rw, radius_m=280.0, axis_rad=0.35, add_canopy_bump=True)

    traj = rw.build_novel_crosshatch_trajectory(
        dsm=dsm,
        duration_s=120.0,
        fps=30,
        n_angles=4,
        legs_per_angle=2,
        alt_low_m=22.0,
        alt_high_m=75.0,
        alt_cycles=5.0,
        min_agl_m=18.0,
        pitch_low_deg=-27.0,
        pitch_high_deg=-37.0,
        inward_bias=0.22,
        max_bank_deg=18.0,
        edge_margin_m=45.0,
    )
    assert len(traj["t"]) == 3600

    # 1. Stays strictly inside dense core mask with generous safety margin
    core_dists = dsm.core_distance(traj["x"], traj["y"])
    assert float(core_dists.min()) >= 45.0 * 0.85

    # 1b. Wide footprint: spans >= 55% of the synthetic core diameter (prevents tiny crosshatches!)
    core_diam = 2.0 * dsm.core_radius_m
    span_x = float(traj["x"].max() - traj["x"].min())
    span_y = float(traj["y"].max() - traj["y"].min())
    assert span_x / core_diam >= 0.55
    assert span_y / core_diam >= 0.55

    # 2. Clears canopy + min_agl_m strictly at every frame
    canopy_z = dsm.canopy(traj["x"], traj["y"])
    assert float((traj["z"] - canopy_z).min()) >= 18.0 - 1e-6

    # 3. Smooth realistic horizontal speed across wide core (no stalling/teleporting)
    dt_step = 1.0 / 30.0
    v_horiz = np.hypot(np.gradient(traj["x"], dt_step), np.gradient(traj["y"], dt_step))
    assert 20.0 <= float(v_horiz.mean()) <= 50.0
    assert float(np.percentile(v_horiz, 95) - np.percentile(v_horiz, 5)) <= 3.0

    # 4. Multi-angle yaw diversity across all 4 quadrants of [0, 2*pi)
    yaw_mod = np.mod(traj["yaw"], 2.0 * np.pi)
    quad_counts = [int(np.sum((yaw_mod >= q * np.pi / 2) & (yaw_mod < (q + 1) * np.pi / 2))) for q in range(4)]
    assert all(c >= 300 for c in quad_counts), f"Expected all 4 yaw quadrants well covered, got {quad_counts}"

    # 5. Periodic Low (~22m) <-> Med (~48m) <-> High (~75m) AGL cycling over 5 cycles
    agl = traj["agl"]
    assert float(agl.min()) <= 25.0
    assert float(agl.max()) >= 72.0
    assert 42.0 <= float(agl.mean()) <= 56.0
    # Count full Low troughs (below 32 m) and High peaks (above 65 m)
    low_runs = np.diff((agl < 32.0).astype(np.int32))
    high_runs = np.diff((agl > 65.0).astype(np.int32))
    n_low_dips = int(np.sum(low_runs == 1)) + int(agl[0] < 32.0)
    n_high_peaks = int(np.sum(high_runs == 1)) + int(agl[0] > 65.0)
    assert n_low_dips >= 5
    assert n_high_peaks >= 5

    # 6. Bank angle clamped and pitch altitude-adaptive
    roll_deg = np.degrees(traj["roll"])
    pitch_deg = np.degrees(traj["pitch"])
    assert float(np.max(np.abs(roll_deg))) <= 18.0 + 1e-3
    assert float(pitch_deg.min()) == pytest.approx(-37.0, abs=0.5)
    assert float(pitch_deg.max()) >= -28.0

    # 7. Small-core graceful shrink stays inside core_mask
    small_dsm = _make_synthetic_dsm(rw, radius_m=75.0, axis_rad=0.0, add_canopy_bump=False)
    traj_small = rw.build_novel_crosshatch_trajectory(dsm=small_dsm, duration_s=30.0, fps=10, edge_margin_m=20.0)
    assert float(small_dsm.core_distance(traj_small["x"], traj_small["y"]).min()) > 0.0


def test_publish_viewer_prunes_stale_video_files(tmp_path):
    from scene_recon.region.odm_v2.viewer_publish import publish_workspace_to_review_viewer

    ws = tmp_path / "ws"
    (ws / "odm_input").mkdir(parents=True)
    (ws / "odm_input" / "provenance.json").write_text(json.dumps({"mesh_sha256": "same_sha"}))
    synth = ws / "synthetic_flights"
    synth.mkdir(parents=True)
    for name in ("gt_original.mp4", "gt_original.jpg", "novel_crosshatch.mp4", "novel_crosshatch.jpg", "contact-eitan.png"):
        (synth / name).write_bytes(b"new_data")
    (synth / "eitan-videos.json").write_text(
        json.dumps({"clips": [{"id": "gt_original"}, {"id": "novel_crosshatch"}]})
    )

    rev = tmp_path / "recon-review"
    rev.mkdir()
    (rev / "compose.yml").write_text("services: {}\n")
    cat = rev / "data" / "media" / "review-sites"
    cat.mkdir(parents=True)
    (cat / "eitan.json").write_text(
        json.dumps({"site": "eitan", "project": 1, "tasks": {"odm_v2_visual_opt": {"id": "t1"}}})
    )
    meta = rev / "data" / "media" / "project" / "1" / "task" / "t1" / "assets"
    meta.mkdir(parents=True)
    (meta / "review-import.json").write_text(json.dumps({"mesh_sha256": "same_sha"}))

    # Pre-populate review-videos/eitan with stale retired clip files
    dst_vids = rev / "data" / "media" / "review-videos" / "eitan"
    dst_vids.mkdir(parents=True)
    for stale in (
        "gt_lower_1.mp4", "gt_lower_1.jpg",
        "gt_lower_2.mp4", "gt_lower_2.jpg",
        "novel_figure8.mp4", "novel_figure8.jpg",
        "wave1a_gt_original.mp4",
    ):
        (dst_vids / stale).write_bytes(b"stale")

    res = publish_workspace_to_review_viewer(
        ws, "eitan", review_dir=rev, variant="odm_v2_visual_opt", publish_videos=True
    )
    assert res["status"] == "completed"
    assert res["viewer_import"]["status"] == "already_imported"
    remaining = sorted(p.name for p in dst_vids.iterdir())
    assert remaining == ["gt_original.jpg", "gt_original.mp4", "novel_crosshatch.jpg", "novel_crosshatch.mp4"]
    assert sorted(res["videos_pruned"]) == [
        "gt_lower_1.jpg", "gt_lower_1.mp4",
        "gt_lower_2.jpg", "gt_lower_2.mp4",
        "novel_figure8.jpg", "novel_figure8.mp4",
        "wave1a_gt_original.mp4",
    ]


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
