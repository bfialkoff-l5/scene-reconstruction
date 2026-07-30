from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.geometry_candidates import (
    GeometryCandidateParams,
    candidate_policy_fingerprint,
)
from scene_recon.calibration.manifest import PairGeometryManifest
from scene_recon.calibration.pair_geometry import (
    PAIR_GEOMETRY_VERSION,
    PairGeometryParams,
    PairGeometryResult,
    build_pair_geometry,
    edges_from_dataframe,
    edges_to_dataframe,
    nominal_k_fingerprint,
    scan_cache_fingerprint,
)
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.scan import ScanResult
from scene_recon.calibration.schema import PAIR_EDGE_COLUMNS


def pair_geometry_cache_key(
    *,
    video_sha256: str,
    width: int,
    height: int,
    scan_cache_fingerprint: str,
    nominal_k_fingerprint: str,
    pair_geometry_version: str,
    parameters: dict[str, Any],
    candidate_parameters: dict[str, Any],
) -> str:
    payload = {
        "video_sha256": video_sha256,
        "width": width,
        "height": height,
        "scan_cache_fingerprint": scan_cache_fingerprint,
        "nominal_k_fingerprint": nominal_k_fingerprint,
        "pair_geometry_version": pair_geometry_version,
        "parameters": parameters,
        "candidate_parameters": candidate_parameters,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cache_entry_dir(cache_root: Path, cache_key: str) -> Path:
    return cache_root / cache_key[:2] / cache_key


def _manifest_path(entry_dir: Path) -> Path:
    return entry_dir / "manifest.json"


def _edges_path(entry_dir: Path) -> Path:
    return entry_dir / "pair_edges.parquet"


def _cleanup_stale_temp_files(entry_dir: Path) -> None:
    if not entry_dir.is_dir():
        return
    for path in entry_dir.glob(".*.tmp"):
        path.unlink(missing_ok=True)


def validate_cached_manifest(
    manifest: PairGeometryManifest,
    *,
    expected_scan_fingerprint: str,
    expected_nominal_k_fingerprint: str,
    expected_params: PairGeometryParams,
    expected_candidate_params: GeometryCandidateParams,
    expected_candidate_fingerprint: str,
) -> None:
    if manifest.pair_geometry_version != PAIR_GEOMETRY_VERSION:
        raise ValueError(
            "pair_geometry_version mismatch: "
            f"expected {PAIR_GEOMETRY_VERSION!r}, got {manifest.pair_geometry_version!r}"
        )
    if manifest.scan_cache_fingerprint != expected_scan_fingerprint:
        raise ValueError("scan_cache_fingerprint mismatch")
    if manifest.nominal_k_fingerprint != expected_nominal_k_fingerprint:
        raise ValueError("nominal_k_fingerprint mismatch")
    if manifest.candidate_policy_fingerprint != expected_candidate_fingerprint:
        raise ValueError("candidate_policy_fingerprint mismatch")
    params = PairGeometryParams.from_dict(manifest.parameters)
    if params.to_dict() != expected_params.to_dict():
        raise ValueError("manifest parameters do not match expected pair geometry parameters")


def validate_cached_edges(frame: Any, *, edge_count: int) -> None:
    if len(frame) != edge_count:
        raise ValueError(f"edge_count mismatch: manifest={edge_count}, parquet={len(frame)}")
    missing = [column for column in PAIR_EDGE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"cached pair edges missing columns: {missing}")


def recover_cache_entry(
    entry_dir: Path,
    *,
    expected_scan_fingerprint: str,
    expected_nominal_k_fingerprint: str,
    expected_params: PairGeometryParams,
    expected_candidate_params: GeometryCandidateParams,
    expected_candidate_fingerprint: str,
) -> bool:
    if not entry_dir.exists():
        return False

    _cleanup_stale_temp_files(entry_dir)
    manifest_path = _manifest_path(entry_dir)
    edges_path = _edges_path(entry_dir)
    if not manifest_path.is_file() or not edges_path.is_file():
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False

    try:
        manifest = PairGeometryManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        validate_cached_manifest(
            manifest,
            expected_scan_fingerprint=expected_scan_fingerprint,
            expected_nominal_k_fingerprint=expected_nominal_k_fingerprint,
            expected_params=expected_params,
            expected_candidate_params=expected_candidate_params,
            expected_candidate_fingerprint=expected_candidate_fingerprint,
        )
        import pandas as pd

        frame = pd.read_parquet(edges_path)
        validate_cached_edges(frame, edge_count=manifest.edge_count)
    except Exception:
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False

    return True


def load_cached_pair_geometry(
    cache_root: Path,
    scan: ScanResult,
    *,
    params: PairGeometryParams,
    candidate_params: GeometryCandidateParams,
    nominal_k_fp: str,
    video_path: Path,
    fov_deg: float,
    fov_axis: FovAxis,
) -> PairGeometryResult | None:
    scan_fp = scan_cache_fingerprint(scan)
    candidate_fp = candidate_policy_fingerprint(candidate_params)
    key = pair_geometry_cache_key(
        video_sha256=scan.video_sha256,
        width=scan.width,
        height=scan.height,
        scan_cache_fingerprint=scan_fp,
        nominal_k_fingerprint=nominal_k_fp,
        pair_geometry_version=PAIR_GEOMETRY_VERSION,
        parameters=params.to_dict(),
        candidate_parameters=candidate_params.to_dict(),
    )
    entry_dir = cache_entry_dir(cache_root, key)
    if not recover_cache_entry(
        entry_dir,
        expected_scan_fingerprint=scan_fp,
        expected_nominal_k_fingerprint=nominal_k_fp,
        expected_params=params,
        expected_candidate_params=candidate_params,
        expected_candidate_fingerprint=candidate_fp,
    ):
        return None

    import pandas as pd

    from scene_recon.calibration.fov import seed_intrinsics

    manifest = PairGeometryManifest.from_dict(
        json.loads(_manifest_path(entry_dir).read_text(encoding="utf-8"))
    )
    edges = edges_from_dataframe(pd.read_parquet(_edges_path(entry_dir)))
    nominal = seed_intrinsics(
        width=scan.width,
        height=scan.height,
        fov_deg=fov_deg,
        axis=fov_axis,
    )
    from scene_recon.calibration.pair_geometry import PairGeometryTimings

    timings = PairGeometryTimings()
    if manifest.timings:
        for key, value in manifest.timings.items():
            if key in PairGeometryTimings.__dataclass_fields__:
                setattr(timings, key, value)
    return PairGeometryResult(
        video_path=video_path.resolve(),
        video_sha256=scan.video_sha256,
        width=scan.width,
        height=scan.height,
        params=PairGeometryParams.from_dict(manifest.parameters),
        nominal_intrinsics=nominal,
        scan_cache_fingerprint=manifest.scan_cache_fingerprint,
        nominal_k_fingerprint=manifest.nominal_k_fingerprint,
        candidate_frame_numbers=tuple(manifest.candidate_frame_numbers),
        edges=edges,
        frame_features=tuple(),
        manifest=manifest,
        timings=timings,
        cache_hit=True,
    )


def save_pair_geometry_to_cache(
    cache_root: Path,
    result: PairGeometryResult,
    *,
    candidate_params: GeometryCandidateParams,
) -> Path:
    key = pair_geometry_cache_key(
        video_sha256=result.video_sha256,
        width=result.width,
        height=result.height,
        scan_cache_fingerprint=result.scan_cache_fingerprint,
        nominal_k_fingerprint=result.nominal_k_fingerprint,
        pair_geometry_version=PAIR_GEOMETRY_VERSION,
        parameters=result.params.to_dict(),
        candidate_parameters=candidate_params.to_dict(),
    )
    candidate_fp = candidate_policy_fingerprint(candidate_params)
    entry_dir = cache_entry_dir(cache_root, key)
    if recover_cache_entry(
        entry_dir,
        expected_scan_fingerprint=result.scan_cache_fingerprint,
        expected_nominal_k_fingerprint=result.nominal_k_fingerprint,
        expected_params=result.params,
        expected_candidate_params=candidate_params,
        expected_candidate_fingerprint=candidate_fp,
    ):
        return entry_dir

    if entry_dir.exists():
        shutil.rmtree(entry_dir, ignore_errors=True)
    entry_dir.mkdir(parents=True, exist_ok=True)
    edges_to_dataframe(result.edges).to_parquet(_edges_path(entry_dir), index=False)
    write_json_atomic(_manifest_path(entry_dir), result.manifest.to_dict())
    return entry_dir


def run_cached_pair_geometry(
    scan: ScanResult,
    *,
    cache_root: Path,
    params: PairGeometryParams | None = None,
    candidate_params: GeometryCandidateParams | None = None,
    fov_deg: float = 73.7,
    fov_axis: FovAxis = FovAxis.HORIZONTAL,
    video_path: Path | None = None,
    descriptors_cache_root: Path | None = None,
    frame_reader: Any | None = None,
    capture_factory: Any | None = None,
    computed_at: datetime | None = None,
    force_recompute: bool = False,
) -> PairGeometryResult:
    params = params or PairGeometryParams()
    candidate_params = candidate_params or GeometryCandidateParams()
    resolved_video = Path(video_path or scan.video_path).resolve()
    from scene_recon.calibration.fov import seed_intrinsics

    nominal = seed_intrinsics(
        width=scan.width,
        height=scan.height,
        fov_deg=fov_deg,
        axis=fov_axis,
    )
    nominal_fp = nominal_k_fingerprint(nominal)

    if not force_recompute:
        cached = load_cached_pair_geometry(
            cache_root,
            scan,
            params=params,
            candidate_params=candidate_params,
            nominal_k_fp=nominal_fp,
            video_path=resolved_video,
            fov_deg=fov_deg,
            fov_axis=fov_axis,
        )
        if cached is not None:
            return cached

    result = build_pair_geometry(
        scan,
        video_path=resolved_video,
        params=params,
        candidate_params=candidate_params,
        fov_deg=fov_deg,
        fov_axis=fov_axis,
        descriptors_cache_root=descriptors_cache_root,
        frame_reader=frame_reader,
        capture_factory=capture_factory,
        computed_at=computed_at or datetime.now(timezone.utc),
    )
    save_pair_geometry_to_cache(cache_root, result, candidate_params=candidate_params)
    return result
