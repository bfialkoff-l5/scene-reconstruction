from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.geometry_candidates import (
    GeometryCandidateParams,
    candidate_policy_fingerprint,
    select_initial_geometry_candidates,
)
from scene_recon.calibration.manifest import PairGeometryManifest
from scene_recon.calibration.pair_geometry import PairGeometryParams, build_pair_geometry, scan_cache_fingerprint
from scene_recon.calibration.pair_geometry_cache import (
    cache_entry_dir,
    pair_geometry_cache_key,
    recover_cache_entry,
    run_cached_pair_geometry,
    save_pair_geometry_to_cache,
)
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.scan import scan_video
from tests.calibration.test_pair_geometry import SYNTHETIC_PAIR_PARAMS, SYNTHETIC_SCAN_PARAMS

CANDIDATE_PARAMS = GeometryCandidateParams(
    target_candidates=80,
    min_candidates=40,
    max_candidates=100,
    hard_cap_candidates=120,
    temporal_bins=10,
)


def test_pair_geometry_cache_round_trip(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_translation_video(video, width=640, height=480, frame_count=25)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=SYNTHETIC_PAIR_PARAMS,
        candidate_params=CANDIDATE_PARAMS,
    )
    cache_root = tmp_path / "pair_geometry"
    save_pair_geometry_to_cache(cache_root, result, candidate_params=CANDIDATE_PARAMS)
    candidate_fp = candidate_policy_fingerprint(CANDIDATE_PARAMS)
    key = pair_geometry_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        scan_cache_fingerprint=result.scan_cache_fingerprint,
        nominal_k_fingerprint=result.nominal_k_fingerprint,
        pair_geometry_version=result.manifest.pair_geometry_version,
        parameters=result.params.to_dict(),
        candidate_parameters=CANDIDATE_PARAMS.to_dict(),
    )
    assert recover_cache_entry(
        cache_entry_dir(cache_root, key),
        expected_scan_fingerprint=result.scan_cache_fingerprint,
        expected_nominal_k_fingerprint=result.nominal_k_fingerprint,
        expected_params=result.params,
        expected_candidate_params=CANDIDATE_PARAMS,
        expected_candidate_fingerprint=candidate_fp,
    )


def test_pair_geometry_cache_rejects_partial_entry(tmp_path: Path) -> None:
    cache_root = tmp_path / "pair_geometry"
    key = "c" * 64
    entry = cache_entry_dir(cache_root, key)
    entry.mkdir(parents=True)
    (entry / "manifest.json").write_text("{}", encoding="utf-8")
    assert not recover_cache_entry(
        entry,
        expected_scan_fingerprint="scan",
        expected_nominal_k_fingerprint="nominal",
        expected_params=PairGeometryParams(),
        expected_candidate_params=GeometryCandidateParams(),
        expected_candidate_fingerprint=candidate_policy_fingerprint(GeometryCandidateParams()),
    )
    assert not entry.exists()


def test_pair_geometry_cache_key_changes_with_scan_fingerprint(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_translation_video(video, width=640, height=480, frame_count=20)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=SYNTHETIC_PAIR_PARAMS,
        candidate_params=CANDIDATE_PARAMS,
    )
    key_a = pair_geometry_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        scan_cache_fingerprint=result.scan_cache_fingerprint,
        nominal_k_fingerprint=result.nominal_k_fingerprint,
        pair_geometry_version=result.manifest.pair_geometry_version,
        parameters=result.params.to_dict(),
        candidate_parameters=CANDIDATE_PARAMS.to_dict(),
    )
    key_b = pair_geometry_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        scan_cache_fingerprint="different",
        nominal_k_fingerprint=result.nominal_k_fingerprint,
        pair_geometry_version=result.manifest.pair_geometry_version,
        parameters=result.params.to_dict(),
        candidate_parameters=CANDIDATE_PARAMS.to_dict(),
    )
    assert key_a != key_b
    assert scan_cache_fingerprint(scan) == result.scan_cache_fingerprint


def test_force_recompute_bypasses_cache(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_translation_video(video, width=640, height=480, frame_count=20)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    cache_root = tmp_path / "pair_geometry"
    run_cached_pair_geometry(
        scan,
        cache_root=cache_root,
        params=SYNTHETIC_PAIR_PARAMS,
        candidate_params=CANDIDATE_PARAMS,
        video_path=video,
    )
    forced = run_cached_pair_geometry(
        scan,
        cache_root=cache_root,
        params=SYNTHETIC_PAIR_PARAMS,
        candidate_params=CANDIDATE_PARAMS,
        video_path=video,
        force_recompute=True,
    )
    assert not forced.cache_hit


def test_manifest_schema_version_enforced(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_translation_video(video, width=640, height=480, frame_count=20)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=SYNTHETIC_PAIR_PARAMS,
        candidate_params=CANDIDATE_PARAMS,
    )
    cache_root = tmp_path / "pair_geometry"
    save_pair_geometry_to_cache(cache_root, result, candidate_params=CANDIDATE_PARAMS)
    candidate_fp = candidate_policy_fingerprint(CANDIDATE_PARAMS)
    key = pair_geometry_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        scan_cache_fingerprint=result.scan_cache_fingerprint,
        nominal_k_fingerprint=result.nominal_k_fingerprint,
        pair_geometry_version=result.manifest.pair_geometry_version,
        parameters=result.params.to_dict(),
        candidate_parameters=CANDIDATE_PARAMS.to_dict(),
    )
    entry = cache_entry_dir(cache_root, key)
    manifest = PairGeometryManifest.from_dict(
        __import__("json").loads((entry / "manifest.json").read_text(encoding="utf-8"))
    )
    payload = manifest.to_dict()
    payload["pair_geometry_version"] = "999"
    (entry / "manifest.json").write_text(__import__("json").dumps(payload), encoding="utf-8")
    assert not recover_cache_entry(
        entry,
        expected_scan_fingerprint=result.scan_cache_fingerprint,
        expected_nominal_k_fingerprint=result.nominal_k_fingerprint,
        expected_params=result.params,
        expected_candidate_params=CANDIDATE_PARAMS,
        expected_candidate_fingerprint=candidate_fp,
    )
