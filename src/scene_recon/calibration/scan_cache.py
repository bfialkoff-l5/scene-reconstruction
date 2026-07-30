from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scene_recon.calibration.manifest import ScanManifest
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.scan import (
    SCANNER_SCHEMA_VERSION,
    SCANNER_VERSION,
    ScanParams,
    ScanResult,
    metrics_from_csv_row,
    read_scan_csv,
    scan_video,
    sha256_file,
    validate_scan_csv_row,
    write_csv_atomic,
)
from scene_recon.calibration.schema import SCAN_CSV_COLUMNS


def scan_cache_key(
    *,
    video_sha256: str,
    width: int,
    height: int,
    scanner_version: str,
    scanner_schema_version: str,
    parameters: dict[str, Any],
) -> str:
    payload = {
        "video_sha256": video_sha256,
        "width": width,
        "height": height,
        "scanner_version": scanner_version,
        "scanner_schema_version": scanner_schema_version,
        "parameters": parameters,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cache_entry_dir(cache_root: Path, cache_key: str) -> Path:
    return cache_root / cache_key[:2] / cache_key


def _manifest_path(entry_dir: Path) -> Path:
    return entry_dir / "manifest.json"


def _scan_csv_path(entry_dir: Path) -> Path:
    return entry_dir / "scan.csv"


def _cleanup_stale_temp_files(entry_dir: Path) -> None:
    if not entry_dir.is_dir():
        return
    for path in entry_dir.glob(".*.tmp"):
        path.unlink(missing_ok=True)


def validate_cached_manifest(
    manifest: ScanManifest,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_params: ScanParams | None = None,
) -> None:
    if manifest.scanner_version != SCANNER_VERSION:
        raise ValueError(
            f"scanner_version mismatch: expected {SCANNER_VERSION!r}, got {manifest.scanner_version!r}"
        )
    if manifest.scanner_schema_version != SCANNER_SCHEMA_VERSION:
        raise ValueError(
            "scanner_schema_version mismatch: "
            f"expected {SCANNER_SCHEMA_VERSION!r}, got {manifest.scanner_schema_version!r}"
        )
    if expected_width is not None and manifest.width != expected_width:
        raise ValueError(f"manifest width mismatch: expected {expected_width}, got {manifest.width}")
    if expected_height is not None and manifest.height != expected_height:
        raise ValueError(
            f"manifest height mismatch: expected {expected_height}, got {manifest.height}"
        )
    params = ScanParams.from_dict(manifest.parameters)
    if expected_params is not None and params.to_dict() != expected_params.to_dict():
        raise ValueError("manifest parameters do not match expected scan parameters")


def validate_cached_scan_rows(rows: list[dict[str, str]], *, frame_count: int) -> None:
    if len(rows) != frame_count:
        raise ValueError(f"frame_count mismatch: manifest={frame_count}, csv={len(rows)}")
    for index, row in enumerate(rows):
        try:
            validate_scan_csv_row(row)
        except ValueError as exc:
            raise ValueError(f"invalid scan.csv row {index}: {exc}") from exc
        metrics_from_csv_row(row)


def recover_cache_entry(
    entry_dir: Path,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_params: ScanParams | None = None,
) -> bool:
    """Return True when a complete cache entry exists; otherwise remove partial data."""
    if not entry_dir.exists():
        return False

    _cleanup_stale_temp_files(entry_dir)
    manifest_path = _manifest_path(entry_dir)
    scan_path = _scan_csv_path(entry_dir)

    if not manifest_path.is_file() or not scan_path.is_file():
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False

    try:
        manifest = ScanManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        validate_cached_manifest(
            manifest,
            expected_width=expected_width,
            expected_height=expected_height,
            expected_params=expected_params,
        )
        rows = read_scan_csv(scan_path)
        validate_cached_scan_rows(rows, frame_count=manifest.frame_count)
    except Exception:
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False

    return True


def load_cached_scan(
    cache_root: Path,
    *,
    video_sha256: str,
    width: int,
    height: int,
    params: ScanParams,
    video_path: Path,
) -> ScanResult | None:
    key = scan_cache_key(
        video_sha256=video_sha256,
        width=width,
        height=height,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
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

    manifest = ScanManifest.from_dict(
        json.loads(_manifest_path(entry_dir).read_text(encoding="utf-8"))
    )
    frames = tuple(metrics_from_csv_row(row) for row in read_scan_csv(_scan_csv_path(entry_dir)))
    return ScanResult(
        video_path=video_path.resolve(),
        video_sha256=video_sha256,
        width=width,
        height=height,
        params=ScanParams.from_dict(manifest.parameters),
        frames=frames,
        manifest=manifest,
        cache_hit=True,
    )


def save_scan_to_cache(cache_root: Path, result: ScanResult) -> Path:
    key = scan_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        parameters=result.params.to_dict(),
    )
    entry_dir = cache_entry_dir(cache_root, key)
    if recover_cache_entry(
        entry_dir,
        expected_width=result.width,
        expected_height=result.height,
        expected_params=result.params,
    ):
        return entry_dir

    if entry_dir.exists():
        shutil.rmtree(entry_dir, ignore_errors=True)
    entry_dir.mkdir(parents=True, exist_ok=True)

    rows = [frame.to_row() for frame in result.frames]
    write_csv_atomic(_scan_csv_path(entry_dir), rows, SCAN_CSV_COLUMNS)
    write_json_atomic(_manifest_path(entry_dir), result.manifest.to_dict())
    return entry_dir


def run_cached_scan(
    video_path: Path,
    *,
    width: int,
    height: int,
    cache_root: Path,
    params: ScanParams | None = None,
    video_sha256: str | None = None,
    scanned_at: datetime | None = None,
    force_rescan: bool = False,
) -> ScanResult:
    params = params or ScanParams()
    digest = video_sha256 or sha256_file(video_path)

    if not force_rescan:
        cached = load_cached_scan(
            cache_root,
            video_sha256=digest,
            width=width,
            height=height,
            params=params,
            video_path=video_path,
        )
        if cached is not None:
            return cached

    result = scan_video(
        video_path,
        width=width,
        height=height,
        params=params,
        video_sha256=digest,
        scanned_at=scanned_at or datetime.now(timezone.utc),
    )
    save_scan_to_cache(cache_root, result)
    return result


def invalidate_cache_entry(cache_root: Path, cache_key: str) -> None:
    shutil.rmtree(cache_entry_dir(cache_root, cache_key), ignore_errors=True)


def invalidate_cache_for_video(cache_root: Path, video_sha256: str) -> int:
    removed = 0
    if not cache_root.is_dir():
        return removed
    for shard in cache_root.iterdir():
        if not shard.is_dir():
            continue
        for entry in shard.iterdir():
            manifest_path = entry / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifest = ScanManifest.from_dict(
                    json.loads(manifest_path.read_text(encoding="utf-8"))
                )
            except Exception:
                continue
            if manifest.video_sha256 == video_sha256:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
    return removed
