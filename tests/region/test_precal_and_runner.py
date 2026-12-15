"""Unit tests for Pillar 1 (`precal_intrinsics.py`) and unified `runner.py` integration."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scene_recon.region.odm_v2 import STAGES
from scene_recon.region.odm_v2.pose_io import pixel_params_to_brown_dict
from scene_recon.region.odm_v2.precal_intrinsics import (
    evaluate_precal_promotion,
    prepare_precal_workspace,
    promote_precal_camera,
    select_precal_subset,
)
from scene_recon.region.odm_v2.runner import build_arg_parser, discover_flight_records


# ---------------------------------------------------------------------------
# 1. select_precal_subset stratification tests
# ---------------------------------------------------------------------------


def test_select_precal_subset_multiflight_balanced_and_deterministic():
    images = []
    geo = {}
    flight_sizes = {
        "0088_eitan_1": 100,
        "0089_eitan_2": 80,
        "0090_eitan_3": 90,
        "0091_eitan_4": 120,
        "0092_eitan_5": 110,
    }
    for f_idx, (fl, n) in enumerate(flight_sizes.items()):
        stream = f"AvatarS00{93 + f_idx}"
        for i in range(n):
            name = f"{fl}__{stream}__{1000 + i * 10:06d}.png"
            images.append(name)
            # Non-uniform motion: hover for first 20 frames, cruise smoothly thereafter
            x = 664500.0 + (0.0 if i < 20 else (i - 20) * 5.0)
            y = 3492500.0 + f_idx * 40.0 + 30.0 * np.sin(i / 10.0)
            geo[name] = np.array([x, y, 225.0], dtype=np.float64)

    sub1, diag1 = select_precal_subset(images, geo, max_images=100, return_diagnostics=True)
    sub2 = select_precal_subset(list(reversed(images)), geo, max_images=100)

    assert sub1 == sub2  # Strictly deterministic regardless of input order
    assert len(sub1) == 100
    assert diag1["num_flights"] == 5
    assert diag1["total_available"] == 500
    assert diag1["total_selected"] == 100
    assert all(cnt == 20 for cnt in diag1["per_flight_counts"].values())

    # Each flight should select an overlap-safe monotonically ordered segment near the multi-flight core
    for fl in flight_sizes:
        fl_sel = [nm for nm in sub1 if nm.startswith(fl + "__")]
        frames = [int(nm.rsplit("__", 1)[1].split(".")[0]) for nm in fl_sel]
        assert frames == sorted(frames)
        # Consecutive selected frames remain within overlap-safe spacing (<= 25 m)
        coords = np.array([geo[nm][:2] for nm in fl_sel], dtype=np.float64)
        steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        assert float(np.median(steps)) <= 25.0

    # Without GPS (or when uniform spacing is already <= 15 m), full-span uniform sampling covers endpoints
    sub_nogps = select_precal_subset(images, geo_coords=None, max_images=100)
    for fl in flight_sizes:
        fl_sel = [nm for nm in sub_nogps if nm.startswith(fl + "__")]
        frames = [int(nm.rsplit("__", 1)[1].split(".")[0]) for nm in fl_sel]
        assert frames[0] == 1000
        assert frames[-1] == 1000 + (flight_sizes[fl] - 1) * 10


def test_select_precal_subset_unbalanced_flight_waterfilling():
    images = (
        [f"f_tiny__S1__{i:06d}.png" for i in range(10)]
        + [f"f_bigA__S2__{i:06d}.png" for i in range(200)]
        + [f"f_bigB__S3__{i:06d}.png" for i in range(200)]
    )
    sub, diag = select_precal_subset(images, geo_coords=None, max_images=100, return_diagnostics=True)
    assert len(sub) == 100
    assert diag["per_flight_counts"] == {"f_bigA": 45, "f_bigB": 45, "f_tiny": 10}


def test_select_precal_subset_single_flight_fallback_and_small_passthrough():
    names = [f"img_{i:05d}.png" for i in range(150)]
    sub, diag = select_precal_subset(names, geo_coords=None, max_images=60, return_diagnostics=True)
    assert len(sub) == 60
    assert diag["num_flights"] == 1
    assert diag["per_flight_counts"] == {"default": 60}
    assert sub[0] == "img_00000.png"
    assert sub[-1] == "img_00149.png"

    # When total <= max_images, return every image untouched
    small = names[:40]
    assert select_precal_subset(small, geo_coords=None, max_images=180) == small


def test_select_precal_subset_preserves_crossing_headings_and_stride1_density():
    """Multi-flight oblique pre-cal must NOT force all flights into one collinear heading
    or drop to stride-2 spacing (~9-12 m), which creates a folded 1D-corridor degeneracy."""
    images = []
    geo = {}
    # Flight A flies East through (0, 0); Flight B flies South through (0, 0) (90° crossing!)
    # Flight C flies West through (0, 0) (180° opposing!). Each has 200 frames at 4.5 m step.
    for i in range(200):
        nm_a = f"flA__S1__{i:06d}.png"
        nm_b = f"flB__S2__{i:06d}.png"
        nm_c = f"flC__S3__{i:06d}.png"
        images.extend([nm_a, nm_b, nm_c])
        geo[nm_a] = np.array([664500.0 + (i - 100) * 4.5, 3492500.0, 225.0], dtype=np.float64)
        geo[nm_b] = np.array([664500.0, 3492500.0 - (i - 100) * 4.5, 225.0], dtype=np.float64)
        geo[nm_c] = np.array([664500.0 - (i - 100) * 4.5, 3492500.0 + 15.0, 225.0], dtype=np.float64)

    sub = select_precal_subset(images, geo, max_images=90)
    assert len(sub) == 90
    hdgs = []
    for fl in ("flA", "flB", "flC"):
        fl_sel = sorted(nm for nm in sub if nm.startswith(fl + "__"))
        assert len(fl_sel) == 30
        coords = np.array([geo[nm][:2] for nm in fl_sel], dtype=np.float64)
        steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        # Tight stride-1 spacing (~4.5 m), NOT stride-2 (~9 m)
        assert float(np.median(steps)) <= 5.5
        net = coords[-1] - coords[0]
        hdgs.append(float(np.degrees(np.arctan2(net[1], net[0]))))
    # Crossing / opposing headings preserved around the shared intersection
    assert max(hdgs) - min(hdgs) >= 90.0


# ---------------------------------------------------------------------------
# 2. prepare_precal_workspace hardlink & filtering tests
# ---------------------------------------------------------------------------


def test_prepare_precal_workspace_hardlinks_features_and_filters_metadata(tmp_path: Path):
    ws = tmp_path / "main_ws"
    odm_input = ws / "odm_input"
    osfm = odm_input / "opensfm"
    imgs = odm_input / "images"
    feats = osfm / "features"
    exif = osfm / "exif"
    georef = odm_input / "odm_georeferencing"
    tmp_so_dir = ws / ".tmp"

    for d in (imgs, feats, exif, georef, tmp_so_dir):
        d.mkdir(parents=True)

    all_names = [f"fl1__S1__{i:06d}.png" for i in range(10)]
    geo_lines = ["WGS84 UTM 36N"]
    img_list_lines = []
    images_json = []
    for i, nm in enumerate(all_names):
        (imgs / nm).write_bytes(f"PNG_DATA_{i}".encode())
        (feats / f"{nm}.features.npz").write_bytes(f"FEAT_NPZ_{i}".encode())
        (exif / f"{nm}.exif").write_text(json.dumps({"width": 1920, "height": 1080}))
        geo_lines.append(f"{nm} {664500.0 + i} {3492500.0 + i} 225.0")
        img_list_lines.append(f"/datasets/odm_input/images/{nm}")
        images_json.append({"filename": nm, "width": 1920, "height": 1080})

    (odm_input / "geo.txt").write_text("\n".join(geo_lines) + "\n")
    (odm_input / "images.json").write_text(json.dumps(images_json))
    (osfm / "image_list.txt").write_text("\n".join(img_list_lines) + "\n")
    (osfm / "config.yaml").write_text("vlad_file: /datasets/sift_vlad_64.npz\n")
    (osfm / "camera_models.json").write_text(json.dumps({"cam": {"width": 1920}}))
    (osfm / "camera_models_overrides.json").write_text(json.dumps({"cam": {"width": 1920}}))
    (osfm / "reference_lla.json").write_text(json.dumps({"latitude": 31.5, "longitude": 34.7, "altitude": 0.0}))
    (georef / "coords.txt").write_text("WGS84 UTM 36N\n664500 3492500\n")
    (georef / "proj.txt").write_text("+proj=utm +zone=36 +datum=WGS84 +units=m +no_defs\n")
    (ws / "cameras.lab_seed.json").write_text(json.dumps({"cam": {"width": 1920}}))
    (ws / "sift_vlad_64.npz").write_bytes(b"VLAD_CODEBOOK")
    (tmp_so_dir / "odm_v2_fast_triangulate_abc.so").write_bytes(b"ELF_SO_MOCK")

    subset = [all_names[0], all_names[3], all_names[7], all_names[9]]
    precal_ws = ws / ".precal_tmp"
    info = prepare_precal_workspace(odm_input, precal_ws, subset)

    assert info["subset_size"] == 4
    assert info["images_linked"] == 4
    assert info["features_linked"] == 4
    assert info["exif_linked"] == 4
    assert info["kernels_linked"] == 1
    assert info["vlad_linked"] is True
    assert info["geo_rows_kept"] == 4

    # Verify zero-copy hardlink inode equality on images, features, VLAD, and .so kernel
    for nm in subset:
        assert os.stat(imgs / nm).st_ino == os.stat(precal_ws / "odm_input" / "images" / nm).st_ino
        assert (
            os.stat(feats / f"{nm}.features.npz").st_ino
            == os.stat(precal_ws / "odm_input" / "opensfm" / "features" / f"{nm}.features.npz").st_ino
        )
        assert (
            os.stat(exif / f"{nm}.exif").st_ino
            == os.stat(precal_ws / "odm_input" / "opensfm" / "exif" / f"{nm}.exif").st_ino
        )
    assert os.stat(ws / "sift_vlad_64.npz").st_ino == os.stat(precal_ws / "sift_vlad_64.npz").st_ino
    assert (
        os.stat(tmp_so_dir / "odm_v2_fast_triangulate_abc.so").st_ino
        == os.stat(precal_ws / ".tmp" / "odm_v2_fast_triangulate_abc.so").st_ino
    )

    # Non-subset images must NOT exist in precal workspace
    assert len(list((precal_ws / "odm_input" / "images").iterdir())) == 4
    assert len(list((precal_ws / "odm_input" / "opensfm" / "features").iterdir())) == 4

    # Verify filtered image_list.txt, geo.txt, and images.json
    list_out = (precal_ws / "odm_input" / "opensfm" / "image_list.txt").read_text().splitlines()
    assert list_out == [f"/datasets/odm_input/images/{nm}" for nm in subset]

    geo_out = (precal_ws / "odm_input" / "geo.txt").read_text().splitlines()
    assert geo_out[0] == "WGS84 UTM 36N"
    assert [ln.split()[0] for ln in geo_out[1:]] == subset

    imgs_json_out = json.loads((precal_ws / "odm_input" / "images.json").read_text())
    assert [p["filename"] for p in imgs_json_out] == subset


# ---------------------------------------------------------------------------
# 3. evaluate_precal_promotion tests (promoted / small delta / gate rejected)
# ---------------------------------------------------------------------------


def _make_cam(fx: float, fy: float, cx: float, cy: float) -> dict:
    return {
        "v2   1920 1080 brown 0.85": pixel_params_to_brown_dict(
            width=1920, height=1080, fx=fx, fy=fy, cx=cx, cy=cy, k1=-0.05, k2=0.1, k3=0.05, p1=0.0, p2=0.0
        )
    }


def test_evaluate_precal_promotion_accepts_focus_breathing_shift():
    seed = _make_cam(2274.3, 2276.2, 945.9, 493.6)
    precal = _make_cam(2162.4, 2164.2, 971.0, 561.7)  # ~-4.9% fx, +25px cx, +68px cy
    gate = {
        "registered_shots": 176,
        "reprojection_px": {"neg_depth": 0, "median": 0.54},
    }
    rep = evaluate_precal_promotion(seed, precal, gate, total_subset_images=180)
    assert rep["status"] == "promoted"
    assert rep["promoted"] is True
    assert rep["gates"]["passed"] is True
    assert rep["deltas"]["dfx_pct"] == pytest.approx(-4.9202, abs=0.05)
    assert rep["deltas"]["dcy_px"] == pytest.approx(68.1, abs=0.2)


def test_evaluate_precal_promotion_keeps_seed_on_small_delta():
    seed = _make_cam(2162.0, 2164.0, 970.0, 560.0)
    precal = _make_cam(2168.0, 2170.0, 971.5, 562.0)  # +0.28% fx, < 5px pp
    gate = {
        "registered_shots": 178,
        "reprojection_px": {"neg_depth": 0, "median": 0.48},
    }
    rep = evaluate_precal_promotion(seed, precal, gate, total_subset_images=180)
    assert rep["status"] == "kept_seed_small_delta"
    assert rep["promoted"] is False
    assert rep["gates"]["passed"] is True


@pytest.mark.parametrize(
    "gate_override,precal_override,expected_failed_gate",
    [
        ({"registered_shots": 100, "reprojection_px": {"neg_depth": 0, "median": 0.5}}, None, "registration_fraction"),
        ({"registered_shots": 175, "reprojection_px": {"neg_depth": 3, "median": 0.5}}, None, "neg_depth"),
        ({"registered_shots": 175, "reprojection_px": {"neg_depth": 0, "median": 1.35}}, None, "reproj_med_px"),
        (
            {"registered_shots": 175, "reprojection_px": {"neg_depth": 0, "median": 0.5}},
            _make_cam(1800.0, 1800.0, 970.0, 560.0),  # -20.8% fx > 12%
            "focal_delta_pct",
        ),
        (
            {"registered_shots": 175, "reprojection_px": {"neg_depth": 0, "median": 0.5}},
            _make_cam(2162.0, 2164.0, 970.0, 700.0),  # +206px cy > 120px
            "principal_point_delta_px",
        ),
    ],
)
def test_evaluate_precal_promotion_rejects_on_gate_violation(
    gate_override, precal_override, expected_failed_gate
):
    seed = _make_cam(2274.3, 2276.2, 945.9, 493.6)
    precal = precal_override or _make_cam(2162.4, 2164.2, 971.0, 561.7)
    rep = evaluate_precal_promotion(seed, precal, gate_override, total_subset_images=180)
    assert rep["status"] == "rejected_gates"
    assert rep["promoted"] is False
    assert rep["gates"]["passed"] is False
    assert expected_failed_gate in rep["gates"]["failed_gates"]


# ---------------------------------------------------------------------------
# 4. promote_precal_camera file writes (untouched lab seed)
# ---------------------------------------------------------------------------


def test_promote_precal_camera_writes_priors_and_preserves_lab_seed(tmp_path: Path):
    ws = tmp_path / "ws"
    odm_input = ws / "odm_input"
    osfm = odm_input / "opensfm"
    osfm.mkdir(parents=True)

    seed = _make_cam(2274.3, 2276.2, 945.9, 493.6)
    precal = _make_cam(2162.4, 2164.2, 971.0, 561.7)

    lab_seed_path = ws / "cameras.lab_seed.json"
    raw_seed_path = ws / "cameras.seed_raw.json"
    lab_seed_text = json.dumps(seed, indent=2)
    raw_seed_text = json.dumps(seed, indent=2)
    lab_seed_path.write_text(lab_seed_text)
    raw_seed_path.write_text(raw_seed_text)
    (osfm / "camera_models.json").write_text(lab_seed_text)

    out_paths = promote_precal_camera(odm_input, precal)

    # Lab seed & raw seed must remain byte-for-byte untouched
    assert lab_seed_path.read_text() == lab_seed_text
    assert raw_seed_path.read_text() == raw_seed_text

    # camera_models.json & camera_models_overrides.json must have promoted K + *_prior keys
    cid = "v2   1920 1080 brown 0.85"
    for p in (out_paths["camera_models_json"], out_paths["camera_models_overrides_json"]):
        doc = json.loads(Path(p).read_text())
        assert cid in doc
        assert doc[cid]["focal_x"] == pytest.approx(2162.4 / 1920.0)
        assert doc[cid]["focal_x_prior"] == pytest.approx(2162.4 / 1920.0)
        assert doc[cid]["c_y_prior"] == pytest.approx(doc[cid]["c_y"])
        assert doc[cid]["k1_prior"] == pytest.approx(doc[cid]["k1"])

    # cameras.precal.json in workspace root has clean Brown dict (no *_prior clutter)
    precal_root = json.loads(Path(out_paths["cameras_precal_json"]).read_text())
    assert precal_root[cid]["focal_x"] == pytest.approx(2162.4 / 1920.0)
    assert "focal_x_prior" not in precal_root[cid]


# ---------------------------------------------------------------------------
# 5. Flight record auto-discovery & runner CLI flag parsing
# ---------------------------------------------------------------------------


def test_discover_flight_records_from_raw_dir_and_explicit_records(tmp_path: Path):
    raw_dir = tmp_path / "eitan_raw"
    # Flight 1 uses _derived_v2/gt_<stream>.csv
    f1 = raw_dir / "0088_20260122_eitan_1"
    (f1 / "_derived_v2").mkdir(parents=True)
    (f1 / "AvatarS0093.mp4").write_bytes(b"mp4")
    (f1 / "_derived_v2" / "gt_AvatarS0093.csv").write_text("TimeUS,FrameNumber\n")

    # Flight 3 uses fallback root gt_<stream>.csv, passed explicitly via --flight-records
    f3 = tmp_path / "custom_f3_dir"
    f3.mkdir(parents=True)
    (f3 / "AvatarS0095.mp4").write_bytes(b"mp4")
    (f3 / "gt_AvatarS0095.csv").write_text("TimeUS,FrameNumber\n")

    # Flight 2 missing video -> should be skipped cleanly
    f2 = raw_dir / "0089_20260122_eitan_2"
    (f2 / "_derived_v2").mkdir(parents=True)
    (f2 / "_derived_v2" / "gt_AvatarS0094.csv").write_text("TimeUS,FrameNumber\n")

    rec = {
        "shots": {
            "0088_20260122_eitan_1__AvatarS0093__001000.png": {},
            "0088_20260122_eitan_1__AvatarS0093__001050.png": {},
            "0089_20260122_eitan_2__AvatarS0094__001000.png": {},
            "0089_20260122_eitan_2__AvatarS0094__001050.png": {},
            "0090_20260122_eitan_3__AvatarS0095__001000.png": {},
            "0090_20260122_eitan_3__AvatarS0095__001050.png": {},
        }
    }

    found = discover_flight_records(
        rec,
        flight_records=[str(f3), str(f1)],  # Also verifies deduplication when f1 is in both!
        raw_flights_dir=str(raw_dir),
    )
    assert len(found) == 2
    by_stream = {r["stream"]: r for r in found}
    assert set(by_stream.keys()) == {"AvatarS0093", "AvatarS0095"}
    assert by_stream["AvatarS0093"]["flight_slug"] == "0088_20260122_eitan_1"
    assert by_stream["AvatarS0093"]["gt_csv"].endswith("_derived_v2/gt_AvatarS0093.csv")
    assert by_stream["AvatarS0095"]["flight_slug"] == "0090_20260122_eitan_3"
    assert by_stream["AvatarS0095"]["gt_csv"].endswith("/gt_AvatarS0095.csv")


def test_runner_cli_flags_and_stages_ordering():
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
        "quality",
        "synthetic_flights",
        "publish_viewer",
    ]
    ap = build_arg_parser()
    args = ap.parse_args(
        [
            "--site", "eitan",
            "--workspace", "/tmp/ws",
            "--images-dir", "/tmp/imgs",
            "--geo-txt", "/tmp/geo.txt",
            "--cameras-json", "/tmp/cameras.json",
            "--force-precal-pass",
            "--precal-max-images", "90",
            "--precal-min-images", "220",
            "--reference-ortho-gpkg", "/data/ref.gpkg",
            "--reference-dtm-gpkg", "/data/dtm.gpkg",
            "--flight-records", "/raw/f1", "/raw/f3",
            "--raw-flights-dir", "/raw",
            "--skip-gt-refinement",
            "--review-dir", "/tmp/review",
            "--review-variant", "odm_v2_test",
            "--review-label", "Test Run",
            "--from-stage", "geolock",
            "--stop-after", "publish_viewer",
        ]
    )
    assert args.no_precal_pass is False
    assert args.force_precal_pass is True
    assert args.precal_max_images == 90
    assert args.precal_min_images == 220
    assert args.reference_ortho_gpkg == "/data/ref.gpkg"
    assert args.reference_dtm_gpkg == "/data/dtm.gpkg"
    assert args.flight_records == ["/raw/f1", "/raw/f3"]
    assert args.raw_flights_dir == "/raw"
    assert args.skip_gt_refinement is True
    assert args.review_dir == "/tmp/review"
    assert args.review_variant == "odm_v2_test"
    assert args.review_label == "Test Run"
    assert args.from_stage == "geolock"
    assert args.stop_after == "publish_viewer"


def test_select_best_flight_for_synth_prefers_highest_lock_with_video(tmp_path):
    from scene_recon.region.odm_v2.viewer_publish import select_best_flight_for_synth

    ws = tmp_path / "site_ws"
    cal = ws / "calibrated_camera"
    cal.mkdir(parents=True)
    f1_csv = cal / "gt_S1.refined.csv"
    f2_csv = cal / "gt_S2.refined.csv"
    f1_csv.write_text("TimeUS\n")
    f2_csv.write_text("TimeUS\n")
    f1_vid = tmp_path / "S1.mp4"
    f1_vid.write_bytes(b"mp4")

    report = {
        "per_flight_localization": {
            "f1": {
                "stream": "S1",
                "airborne_visual_localization_pct": 92.5,
                "video_path": str(f1_vid),
                "artifacts": {"refined_csv": str(f1_csv)},
            },
            "f2": {
                "stream": "S2",
                "airborne_visual_localization_pct": 99.0,
                "video_path": str(tmp_path / "missing.mp4"),
                "artifacts": {"refined_csv": str(f2_csv)},
            },
        }
    }
    (cal / "camera_calibration_report.json").write_text(json.dumps(report))

    csv_p, vid_p, reason = select_best_flight_for_synth(ws)
    assert csv_p == f1_csv
    assert vid_p == f1_vid
    assert "f1" in reason


def test_publish_viewer_idempotent_video_copy_and_skip_on_matching_mesh(tmp_path):
    from scene_recon.region.odm_v2.viewer_publish import publish_workspace_to_review_viewer

    ws = tmp_path / "ws"
    (ws / "odm_input").mkdir(parents=True)
    (ws / "odm_input" / "provenance.json").write_text(json.dumps({"mesh_sha256": "abc123"}))
    (ws / "synthetic_flights").mkdir(parents=True)
    (ws / "synthetic_flights" / "gt_original.mp4").write_bytes(b"fake_mp4")
    (ws / "synthetic_flights" / "eitan-videos.json").write_text('{"clips": []}')

    rev = tmp_path / "recon-review"
    (rev / "compose.yml").parent.mkdir(parents=True)
    (rev / "compose.yml").write_text("services: {}\n")
    cat = rev / "data" / "media" / "review-sites"
    cat.mkdir(parents=True)
    (cat / "eitan.json").write_text(
        json.dumps({"site": "eitan", "project": 1, "tasks": {"odm_v2_main": {"id": "t1"}}})
    )
    meta = rev / "data" / "media" / "project" / "1" / "task" / "t1" / "assets"
    meta.mkdir(parents=True)
    (meta / "review-import.json").write_text(json.dumps({"mesh_sha256": "abc123"}))

    res = publish_workspace_to_review_viewer(ws, "eitan", review_dir=rev, variant="odm_v2_main")
    assert res["status"] == "completed"
    assert res["viewer_import"]["status"] == "already_imported"
    assert (rev / "data" / "media" / "review-videos" / "eitan" / "gt_original.mp4").is_file()
    assert (cat / "eitan-videos.json").is_file()


def test_publish_viewer_inline_django_script_is_valid_python(tmp_path, monkeypatch):
    """Ensure the inline script passed to `manage.py shell -c` compiles cleanly (no `; if` SyntaxError)."""
    from types import SimpleNamespace
    from scene_recon.region.odm_v2 import viewer_publish

    ws = tmp_path / "ws"
    (ws / "odm_input").mkdir(parents=True)
    (ws / "odm_input" / "provenance.json").write_text(json.dumps({"mesh_sha256": "new_sha"}))
    rev = tmp_path / "recon-review"
    rev.mkdir()
    (rev / "compose.yml").write_text("services: {}\n")

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return SimpleNamespace(returncode=0, stdout='{"status": "imported"}\n', stderr="")

    monkeypatch.setattr(viewer_publish.subprocess, "run", fake_run)
    res = viewer_publish.publish_workspace_to_review_viewer(ws, "eitan", review_dir=rev, variant="odm_v2_wave3")
    assert res["status"] == "completed"
    c_idx = captured["cmd"].index("-c")
    inline_code = captured["cmd"][c_idx + 1]
    compile(inline_code, "<viewer_publish_inline>", "exec")
