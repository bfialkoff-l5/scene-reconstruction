from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scene_recon.calibration import paths as calibration_paths
from scene_recon.calibration.paths import UnsafeCalibrationPathError


def test_calibration_paths_rooted_under_calibration_results(tmp_path: Path) -> None:
    slug = "0088_test"
    slug_path = calibration_paths.slug_dir(tmp_path, slug)
    run_ts = calibration_paths.stamp_run_ts(
        datetime(2026, 7, 29, 12, 0, 0, tzinfo=timezone.utc)
    )
    run_path = calibration_paths.run_dir(slug_path, run_ts)
    root = calibration_paths.calibration_results_dir(tmp_path).resolve()

    all_paths = [
        root,
        slug_path,
        calibration_paths.cache_dir(slug_path),
        calibration_paths.scan_cache_dir(slug_path),
        calibration_paths.descriptors_cache_dir(slug_path),
        calibration_paths.pair_geometry_cache_dir(slug_path),
        calibration_paths.features_cache_dir(slug_path),
        calibration_paths.runs_dir(slug_path),
        run_path,
        calibration_paths.summary_json(run_path),
        calibration_paths.frames_csv(run_path),
        calibration_paths.previews_dir(run_path),
        calibration_paths.preview_video(calibration_paths.previews_dir(run_path)),
        calibration_paths.bank_contact_sheet(
            calibration_paths.previews_dir(run_path), "bank_01"
        ),
        calibration_paths.internal_dir(run_path),
        calibration_paths.calibrate_json(run_path),
        calibration_paths.scan_csv(run_path),
        calibration_paths.pair_edges_parquet(run_path),
        calibration_paths.selection_csv(run_path),
        calibration_paths.intrinsic_k_seed(run_path),
        calibration_paths.intrinsic_k_candidate(run_path),
        calibration_paths.intrinsic_k_accepted(run_path),
        calibration_paths.phase4_summary_json(run_path),
        calibration_paths.phase4_comparison_csv(run_path),
        calibration_paths.phase4_internal_dir(run_path),
        calibration_paths.phase4_projects_dir(run_path),
        calibration_paths.phase4_report_dir(run_path),
        calibration_paths.frame_extract_cache_dir(slug_path),
        calibration_paths.trials_dir(run_path),
        calibration_paths.validation_dir(run_path),
        calibration_paths.calibration_report_dir(run_path),
        calibration_paths.contracts_json(calibration_paths.calibration_report_dir(run_path)),
        calibration_paths.intrinsic_roundtrip_json(
            calibration_paths.calibration_report_dir(run_path)
        ),
    ]

    for path in all_paths:
        resolved = path.resolve()
        assert resolved.is_relative_to(root)
        assert "calibration-results" in resolved.parts
        assert "odm-results" not in resolved.parts

    assert calibration_paths.cache_dir(slug_path).name == ".cache"


@pytest.mark.parametrize(
    "malicious_slug",
    [
        "../escape",
        "..",
        "foo/bar",
        "foo\\bar",
        "/abs/path",
        "",
        ".",
        "has space",
    ],
)
def test_slug_dir_rejects_unsafe_slugs(tmp_path: Path, malicious_slug: str) -> None:
    with pytest.raises(UnsafeCalibrationPathError):
        calibration_paths.slug_dir(tmp_path, malicious_slug)


@pytest.mark.parametrize(
    "malicious_run_ts",
    [
        "../other",
        "20260729120000/../../../etc",
        "not-digits",
        "2026072912000",
        "202607291200001",
        "",
        "20260729T120000",
    ],
)
def test_run_dir_rejects_unsafe_run_ts(tmp_path: Path, malicious_run_ts: str) -> None:
    slug_path = calibration_paths.slug_dir(tmp_path, "safe_slug")
    with pytest.raises(UnsafeCalibrationPathError):
        calibration_paths.run_dir(slug_path, malicious_run_ts)


def test_resolve_run_rejects_unsafe_run_ts(tmp_path: Path) -> None:
    slug_path = calibration_paths.slug_dir(tmp_path, "safe_slug")
    with pytest.raises(UnsafeCalibrationPathError):
        calibration_paths.resolve_run(slug_path, "../escape")


def test_resolved_paths_cannot_escape_via_symlink(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "marker").write_text("escaped")

    symlink_slug = data_root / "calibration-results" / "linked"
    symlink_slug.parent.mkdir(parents=True)
    symlink_slug.symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafeCalibrationPathError):
        calibration_paths.slug_dir(data_root, "linked")


def test_runs_resolution(tmp_path: Path) -> None:
    slug_path = calibration_paths.slug_dir(tmp_path, "0088_test")
    ts = calibration_paths.stamp_run_ts(datetime(2026, 6, 16, 14, 0, 0, tzinfo=timezone.utc))
    run_path = calibration_paths.run_dir(slug_path, ts)
    run_path.mkdir(parents=True)

    assert calibration_paths.list_runs(slug_path) == [run_path]
    assert calibration_paths.latest_run(slug_path) == run_path
    assert calibration_paths.resolve_run(slug_path) == run_path
    assert calibration_paths.resolve_run(slug_path, ts) == run_path


def test_resolve_run_missing(tmp_path: Path) -> None:
    slug_path = calibration_paths.slug_dir(tmp_path, "0088_test")
    with pytest.raises(FileNotFoundError):
        calibration_paths.latest_run(slug_path)


def test_write_json_atomic_creates_complete_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "payload.json"
    calibration_paths.write_json_atomic(path, {"ok": True})
    assert path.read_text() == json.dumps({"ok": True}, indent=2) + "\n"
