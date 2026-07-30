from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scene_recon.calibration.manifest import MotionTimelineManifest
from scene_recon.calibration.motion_timeline import (
    MOTION_TIMELINE_SCHEMA_VERSION,
    MOTION_TIMELINE_VERSION,
    MotionTimelineParams,
    MotionTimelineResult,
    compute_motion_timeline,
    motion_timeline_cache_key,
    read_motion_timeline_csv,
    write_motion_timeline_csv,
)
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.scan import sha256_file


def cache_entry_dir(cache_root: Path, cache_key: str) -> Path:
    return cache_root / cache_key[:2] / cache_key


def _manifest_path(entry_dir: Path) -> Path:
    return entry_dir / "manifest.json"


def _timeline_csv_path(entry_dir: Path) -> Path:
    return entry_dir / "motion_timeline.csv"


def _cleanup_stale_temp_files(entry_dir: Path) -> None:
    if not entry_dir.is_dir():
        return
    for path in entry_dir.glob(".*.tmp"):
        path.unlink(missing_ok=True)


def validate_cached_motion_timeline(
    manifest: MotionTimelineManifest,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_params: MotionTimelineParams | None = None,
) -> None:
    if manifest.motion_timeline_version != MOTION_TIMELINE_VERSION:
        raise ValueError(
            f"motion_timeline_version mismatch: expected {MOTION_TIMELINE_VERSION!r}, "
            f"got {manifest.motion_timeline_version!r}"
        )
    if manifest.motion_timeline_schema_version != MOTION_TIMELINE_SCHEMA_VERSION:
        raise ValueError(
            "motion_timeline_schema_version mismatch: "
            f"expected {MOTION_TIMELINE_SCHEMA_VERSION!r}, "
            f"got {manifest.motion_timeline_schema_version!r}"
        )
    if expected_width is not None and manifest.width != expected_width:
        raise ValueError(f"manifest width mismatch: expected {expected_width}, got {manifest.width}")
    if expected_height is not None and manifest.height != expected_height:
        raise ValueError(
            f"manifest height mismatch: expected {expected_height}, got {manifest.height}"
        )
    params = MotionTimelineParams.from_dict(manifest.parameters)
    if expected_params is not None and params.to_dict() != expected_params.to_dict():
        raise ValueError("manifest parameters do not match expected motion timeline parameters")


def recover_cache_entry(
    entry_dir: Path,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_params: MotionTimelineParams | None = None,
) -> bool:
    if not entry_dir.exists():
        return False
    _cleanup_stale_temp_files(entry_dir)
    manifest_path = _manifest_path(entry_dir)
    timeline_path = _timeline_csv_path(entry_dir)
    if not manifest_path.is_file() or not timeline_path.is_file():
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False
    try:
        manifest = MotionTimelineManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        validate_cached_motion_timeline(
            manifest,
            expected_width=expected_width,
            expected_height=expected_height,
            expected_params=expected_params,
        )
        intervals = read_motion_timeline_csv(timeline_path)
        if len(intervals) != manifest.interval_count:
            raise ValueError("interval_count mismatch")
    except Exception:
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False
    return True


def load_cached_motion_timeline(
    cache_root: Path,
    *,
    video_sha256: str,
    width: int,
    height: int,
    params: MotionTimelineParams,
    video_path: Path,
) -> MotionTimelineResult | None:
    key = motion_timeline_cache_key(
        video_sha256=video_sha256,
        width=width,
        height=height,
        parameters=params.to_dict(),
    )
    entry_dir = cache_entry_dir(cache_root, key)
    if not recover_cache_entry(
        entry_dir,
        expected_width=width,
        expected_height=height,
        expected_params=params,
    ):
        return None

    manifest = MotionTimelineManifest.from_dict(
        json.loads(_manifest_path(entry_dir).read_text(encoding="utf-8"))
    )
    intervals = tuple(read_motion_timeline_csv(_timeline_csv_path(entry_dir)))
    return MotionTimelineResult(
        video_path=Path(video_path).resolve(),
        video_sha256=manifest.video_sha256,
        width=manifest.width,
        height=manifest.height,
        fps=manifest.fps,
        intervals=intervals,
        params=params,
        computed_at=manifest.computed_at,
        elapsed_s=manifest.elapsed_s,
        cache_hit=True,
    )


def store_motion_timeline_cache(
    cache_root: Path,
    result: MotionTimelineResult,
) -> Path:
    key = motion_timeline_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        parameters=result.params.to_dict(),
    )
    entry_dir = cache_entry_dir(cache_root, key)
    entry_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_temp_files(entry_dir)

    manifest = MotionTimelineManifest(
        version=MotionTimelineManifest.current_version(),
        motion_timeline_version=MOTION_TIMELINE_VERSION,
        motion_timeline_schema_version=MOTION_TIMELINE_SCHEMA_VERSION,
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        fps=result.fps,
        interval_count=len(result.intervals),
        computed_at=result.computed_at,
        elapsed_s=result.elapsed_s,
        parameters=result.params.to_dict(),
    )
    write_motion_timeline_csv(_timeline_csv_path(entry_dir), result.intervals)
    write_json_atomic(_manifest_path(entry_dir), manifest.to_dict())
    return entry_dir


def run_cached_motion_timeline(
    video_path: Path,
    *,
    width: int,
    height: int,
    cache_root: Path,
    params: MotionTimelineParams | None = None,
) -> MotionTimelineResult:
    params = params or MotionTimelineParams()
    resolved = Path(video_path).resolve()
    video_sha256 = sha256_file(resolved)
    cached = load_cached_motion_timeline(
        cache_root,
        video_sha256=video_sha256,
        width=width,
        height=height,
        params=params,
        video_path=resolved,
    )
    if cached is not None:
        return cached

    result = compute_motion_timeline(resolved, width=width, height=height, params=params)
    store_motion_timeline_cache(cache_root, result)
    return MotionTimelineResult(
        video_path=result.video_path,
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        fps=result.fps,
        intervals=result.intervals,
        params=result.params,
        computed_at=result.computed_at,
        elapsed_s=result.elapsed_s,
        cache_hit=False,
    )
