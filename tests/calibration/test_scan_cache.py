from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.manifest import ScanManifest
from scene_recon.calibration.scan import (
    SCANNER_SCHEMA_VERSION,
    SCANNER_VERSION,
    ScanParams,
    build_scan_manifest,
    scan_video,
    sha256_file,
    write_csv_atomic,
)
from scene_recon.calibration.scan_cache import (
    cache_entry_dir,
    invalidate_cache_for_video,
    load_cached_scan,
    recover_cache_entry,
    run_cached_scan,
    save_scan_to_cache,
    scan_cache_key,
)
from scene_recon.calibration.scan_synthetic import write_phase2_evidence_video


@pytest.fixture
def video_and_cache(tmp_path: Path) -> tuple[Path, Path, str]:
    video = tmp_path / "clip.mp4"
    write_phase2_evidence_video(video, width=640, height=480)
    cache_root = tmp_path / "cache" / "scan"
    return video, cache_root, sha256_file(video)


def test_cache_hit_on_second_scan(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, digest = video_and_cache
    params = ScanParams()
    first = run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=params)
    second = run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=params)
    assert not first.cache_hit
    assert second.cache_hit
    assert [frame.to_row() for frame in first.frames] == [frame.to_row() for frame in second.frames]


def test_parameter_change_invalidates_cache(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, _digest = video_and_cache
    loose = ScanParams(min_sharpness=0.01)
    strict = ScanParams(min_sharpness=0.99)
    first = run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=loose)
    second = run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=strict)
    assert not first.cache_hit
    assert not second.cache_hit
    key_loose = scan_cache_key(
        video_sha256=first.video_sha256,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=loose.to_dict(),
    )
    key_strict = scan_cache_key(
        video_sha256=second.video_sha256,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=strict.to_dict(),
    )
    assert key_loose != key_strict
    assert recover_cache_entry(
        cache_entry_dir(cache_root, key_loose),
        expected_width=640,
        expected_height=480,
        expected_params=loose,
    )
    assert recover_cache_entry(
        cache_entry_dir(cache_root, key_strict),
        expected_width=640,
        expected_height=480,
        expected_params=strict,
    )


def test_content_change_invalidates_cache(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, _digest = video_and_cache
    params = ScanParams()
    first = run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=params)
    video.write_bytes(video.read_bytes() + b"tail")
    second = run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=params)
    assert not second.cache_hit
    assert second.video_sha256 != first.video_sha256


def test_recover_cache_entry_removes_partial_writes(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    key = "a" * 64
    entry = cache_entry_dir(cache_root, key)
    entry.mkdir(parents=True)
    (entry / "scan.csv").write_text("frame_number\n0\n", encoding="utf-8")
    assert not recover_cache_entry(entry)
    assert not entry.exists()


def test_recover_cache_entry_accepts_complete_entry(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, digest = video_and_cache
    params = ScanParams()
    result = scan_video(video, width=640, height=480, video_sha256=digest)
    save_scan_to_cache(cache_root, result)
    key = scan_cache_key(
        video_sha256=digest,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=params.to_dict(),
    )
    assert recover_cache_entry(
        cache_entry_dir(cache_root, key),
        expected_width=640,
        expected_height=480,
        expected_params=params,
    )


def test_recover_rejects_schema_version_mismatch(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, digest = video_and_cache
    params = ScanParams()
    result = scan_video(video, width=640, height=480, video_sha256=digest)
    save_scan_to_cache(cache_root, result)
    key = scan_cache_key(
        video_sha256=digest,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=params.to_dict(),
    )
    entry = cache_entry_dir(cache_root, key)
    manifest = ScanManifest.from_dict(
        __import__("json").loads((entry / "manifest.json").read_text(encoding="utf-8"))
    )
    payload = manifest.to_dict()
    payload["scanner_schema_version"] = "999"
    (entry / "manifest.json").write_text(__import__("json").dumps(payload), encoding="utf-8")
    assert not recover_cache_entry(
        entry,
        expected_width=640,
        expected_height=480,
        expected_params=params,
    )


def test_interrupted_manifest_write_is_recovered(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    key = "b" * 64
    entry = cache_entry_dir(cache_root, key)
    entry.mkdir(parents=True)
    write_csv_atomic(entry / "scan.csv", [{"frame_number": 0}], ("frame_number",))
    (entry / ".manifest.json.tmp").write_text("{}", encoding="utf-8")
    assert not recover_cache_entry(entry)
    assert not entry.exists()


def test_force_rescan_bypasses_cache(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, _digest = video_and_cache
    params = ScanParams()
    run_cached_scan(video, width=640, height=480, cache_root=cache_root, params=params)
    forced = run_cached_scan(
        video,
        width=640,
        height=480,
        cache_root=cache_root,
        params=params,
        force_rescan=True,
    )
    assert not forced.cache_hit


def test_invalidate_cache_for_video(video_and_cache: tuple[Path, Path, str]) -> None:
    video, cache_root, digest = video_and_cache
    run_cached_scan(video, width=640, height=480, cache_root=cache_root)
    removed = invalidate_cache_for_video(cache_root, digest)
    assert removed == 1
    assert load_cached_scan(
        cache_root,
        video_sha256=digest,
        width=640,
        height=480,
        params=ScanParams(),
        video_path=video,
    ) is None


def test_cache_key_includes_dimensions_and_schema(video_and_cache: tuple[Path, Path, str]) -> None:
    _video, _cache_root, digest = video_and_cache
    params = ScanParams().to_dict()
    key_a = scan_cache_key(
        video_sha256=digest,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=params,
    )
    key_b = scan_cache_key(
        video_sha256=digest,
        width=1280,
        height=720,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=params,
    )
    key_c = scan_cache_key(
        video_sha256=digest,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version="999",
        parameters=params,
    )
    assert key_a != key_b
    assert key_a != key_c


def test_deterministic_cache_key_for_same_inputs(video_and_cache: tuple[Path, Path, str]) -> None:
    _video, _cache_root, digest = video_and_cache
    params = ScanParams().to_dict()
    first = scan_cache_key(
        video_sha256=digest,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=params,
    )
    second = scan_cache_key(
        video_sha256=digest,
        width=640,
        height=480,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=dict(params),
    )
    assert first == second


def test_manifest_persists_dimensions_and_schema() -> None:
    from datetime import datetime, timezone

    manifest = build_scan_manifest(
        video_sha256="abc",
        width=640,
        height=480,
        frame_count=3,
        params=ScanParams(),
        scanned_at=datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc),
    )
    assert manifest.width == 640
    assert manifest.height == 480
    assert manifest.scanner_schema_version == SCANNER_SCHEMA_VERSION
