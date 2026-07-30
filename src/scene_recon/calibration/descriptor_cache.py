from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scene_recon.calibration.geometry_candidates import (
    GeometryCandidateParams,
    candidate_policy_fingerprint,
)
from scene_recon.calibration.manifest import DescriptorManifest
from scene_recon.calibration.pair_geometry import (
    FrameFeatures,
    PairGeometryParams,
    extract_frame_features,
    scan_cache_fingerprint,
)
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.scan import ScanResult, validate_frame_dimensions

DESCRIPTOR_SCHEMA_VERSION = "1"
FEATURE_SCHEMA_VERSION = "1.1.0"


class _SeekTrackingCapture:
    """Wrap VideoCapture to count random frame seeks (must stay zero in production path)."""

    def __init__(self, capture: Any) -> None:
        self._capture = capture
        self.random_seeks = 0

    def isOpened(self) -> bool:
        return self._capture.isOpened()

    def read(self) -> tuple[bool, Any]:
        return self._capture.read()

    def get(self, prop: int) -> float:
        return float(self._capture.get(prop))

    def set(self, prop: int, value: float) -> bool:
        import cv2

        if prop == cv2.CAP_PROP_POS_FRAMES and int(value) != int(self.get(prop)):
            self.random_seeks += 1
        return bool(self._capture.set(prop, value))

    def release(self) -> None:
        self._capture.release()


def descriptor_cache_key(
    *,
    video_sha256: str,
    width: int,
    height: int,
    scan_cache_fingerprint: str,
    candidate_policy_fingerprint: str,
    feature_schema_version: str,
    parameters: dict[str, Any],
) -> str:
    """Content key for the pooled descriptor cache (frame subsets are stored inside the entry)."""
    payload = {
        "video_sha256": video_sha256,
        "width": width,
        "height": height,
        "scan_cache_fingerprint": scan_cache_fingerprint,
        "candidate_policy_fingerprint": candidate_policy_fingerprint,
        "feature_schema_version": feature_schema_version,
        "parameters": parameters,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cache_entry_dir(cache_root: Path, cache_key: str) -> Path:
    return cache_root / cache_key[:2] / cache_key


def _manifest_path(entry_dir: Path) -> Path:
    return entry_dir / "manifest.json"


def _features_path(entry_dir: Path) -> Path:
    return entry_dir / "frame_features.parquet"


def _feature_params_dict(params: PairGeometryParams) -> dict[str, Any]:
    return {
        "scan_max_side": params.scan_max_side,
        "orb_n_features": params.orb_n_features,
        "orb_fast_threshold": params.orb_fast_threshold,
    }


def _serialize_keypoints(keypoints: tuple[tuple[float, float], ...]) -> bytes:
    if not keypoints:
        return b""
    array = np.array(keypoints, dtype=np.float32)
    return array.tobytes()


def _deserialize_keypoints(payload: bytes) -> tuple[tuple[float, float], ...]:
    if not payload:
        return tuple()
    array = np.frombuffer(payload, dtype=np.float32)
    if array.size == 0:
        return tuple()
    pairs = array.reshape(-1, 2)
    return tuple((float(x), float(y)) for x, y in pairs)


def features_to_dataframe(features: dict[int, FrameFeatures]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for frame_number in sorted(features):
        item = features[frame_number]
        rows.append(
            {
                "frame_number": int(item.frame_number),
                "time_s": float(item.time_s),
                "width": int(item.width),
                "height": int(item.height),
                "keypoint_count": int(len(item.keypoints)),
                "descriptor_count": int(len(item.descriptors)),
                "keypoints_blob": _serialize_keypoints(item.keypoints),
                "descriptors_blob": item.descriptors.tobytes(),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "frame_number",
                "time_s",
                "width",
                "height",
                "keypoint_count",
                "descriptor_count",
                "keypoints_blob",
                "descriptors_blob",
            ]
        )
    return pd.DataFrame(rows)


def features_from_dataframe(frame: pd.DataFrame) -> dict[int, FrameFeatures]:
    features: dict[int, FrameFeatures] = {}
    if frame.empty:
        return features
    for row in frame.to_dict(orient="records"):
        keypoint_count = int(row["keypoint_count"])
        descriptor_count = int(row["descriptor_count"])
        keypoints = _deserialize_keypoints(row["keypoints_blob"])
        descriptors = np.frombuffer(row["descriptors_blob"], dtype=np.uint8)
        if descriptor_count > 0:
            descriptors = descriptors.reshape(descriptor_count, -1)
        else:
            descriptors = np.empty((0, 32), dtype=np.uint8)
        features[int(row["frame_number"])] = FrameFeatures(
            frame_number=int(row["frame_number"]),
            time_s=float(row["time_s"]),
            width=int(row["width"]),
            height=int(row["height"]),
            keypoints=keypoints[:keypoint_count],
            descriptors=descriptors,
        )
    return features


def extract_features_sequential(
    video_path: Path,
    *,
    width: int,
    height: int,
    frame_numbers: set[int],
    frame_times: dict[int, float],
    params: PairGeometryParams,
    capture_factory: Any | None = None,
) -> tuple[dict[int, FrameFeatures], int, dict[str, float]]:
    """One-pass decode; ORB only on requested candidate frame numbers (no random seeks)."""
    if not frame_numbers:
        return {}, 0, {"decode_s": 0.0, "extract_s": 0.0}

    import cv2

    targets = set(frame_numbers)
    max_target = max(targets)
    features: dict[int, FrameFeatures] = {}
    seeks = 0
    decode_s = 0.0
    extract_s = 0.0

    def _factory(path: str) -> _SeekTrackingCapture:
        nonlocal seeks
        capture = _SeekTrackingCapture(cv2.VideoCapture(path))
        return capture

    factory = capture_factory or _factory
    capture = factory(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    try:
        frame_number = 0
        while frame_number <= max_target:
            read_start = time.perf_counter()
            ok, frame = capture.read()
            decode_s += time.perf_counter() - read_start
            if not ok:
                break
            if frame_number in targets:
                validate_frame_dimensions(frame, width, height)
                extract_start = time.perf_counter()
                features[frame_number] = extract_frame_features(
                    frame,
                    frame_number=frame_number,
                    time_s=frame_times.get(frame_number, frame_number / 30.0),
                    params=params,
                )
                extract_s += time.perf_counter() - extract_start
            frame_number += 1
        if isinstance(capture, _SeekTrackingCapture):
            seeks = capture.random_seeks
    finally:
        capture.release()

    missing = targets - set(features)
    if missing:
        raise RuntimeError(f"failed to decode candidate frames: {sorted(missing)[:8]}")

    return features, seeks, {"decode_s": decode_s, "extract_s": extract_s}


def recover_descriptor_cache_entry(
    entry_dir: Path,
    *,
    expected_scan_fingerprint: str,
    expected_candidate_fingerprint: str,
    expected_params: PairGeometryParams,
    required_frame_numbers: set[int] | None = None,
) -> bool:
    if not entry_dir.exists():
        return False

    manifest_path = _manifest_path(entry_dir)
    features_path = _features_path(entry_dir)
    if not manifest_path.is_file() or not features_path.is_file():
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False

    try:
        manifest = DescriptorManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        if manifest.scan_cache_fingerprint != expected_scan_fingerprint:
            raise ValueError("scan_cache_fingerprint mismatch")
        if manifest.candidate_policy_fingerprint != expected_candidate_fingerprint:
            raise ValueError("candidate_policy_fingerprint mismatch")
        params = PairGeometryParams.from_dict(
            {
                **expected_params.to_dict(),
                **{
                    key: manifest.parameters[key]
                    for key in _feature_params_dict(expected_params)
                    if key in manifest.parameters
                },
            }
        )
        if _feature_params_dict(params) != manifest.parameters:
            raise ValueError("feature parameters mismatch")
        frame = pd.read_parquet(features_path)
        loaded = features_from_dataframe(frame)
        cached_numbers = set(loaded)
        if required_frame_numbers is not None and not required_frame_numbers.issubset(cached_numbers):
            raise ValueError("cached feature frame set is not a superset of requested frames")
    except Exception:
        shutil.rmtree(entry_dir, ignore_errors=True)
        return False

    return True


def _descriptor_entry_dir(
    cache_root: Path,
    scan: ScanResult,
    *,
    candidate_params: GeometryCandidateParams,
    params: PairGeometryParams,
) -> tuple[Path, str]:
    scan_fp = scan_cache_fingerprint(scan)
    candidate_fp = candidate_policy_fingerprint(candidate_params)
    key = descriptor_cache_key(
        video_sha256=scan.video_sha256,
        width=scan.width,
        height=scan.height,
        scan_cache_fingerprint=scan_fp,
        candidate_policy_fingerprint=candidate_fp,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        parameters=_feature_params_dict(params),
    )
    return cache_entry_dir(cache_root, key), key


def load_cached_frame_features(
    cache_root: Path,
    scan: ScanResult,
    frame_numbers: tuple[int, ...],
    *,
    candidate_params: GeometryCandidateParams,
    params: PairGeometryParams,
    video_path: Path,
) -> dict[int, FrameFeatures] | None:
    del video_path
    entry_dir, _ = _descriptor_entry_dir(
        cache_root,
        scan,
        candidate_params=candidate_params,
        params=params,
    )
    requested = set(frame_numbers)
    if not recover_descriptor_cache_entry(
        entry_dir,
        expected_scan_fingerprint=scan_cache_fingerprint(scan),
        expected_candidate_fingerprint=candidate_policy_fingerprint(candidate_params),
        expected_params=params,
        required_frame_numbers=requested,
    ):
        return None

    frame = pd.read_parquet(_features_path(entry_dir))
    loaded = features_from_dataframe(frame)
    return {frame_number: loaded[frame_number] for frame_number in frame_numbers}


def load_cached_frame_features_partial(
    cache_root: Path,
    scan: ScanResult,
    frame_numbers: tuple[int, ...],
    *,
    candidate_params: GeometryCandidateParams,
    params: PairGeometryParams,
) -> tuple[dict[int, FrameFeatures], set[int]]:
    """Return cached features and the subset of frame numbers still missing from the pool entry."""
    entry_dir, _ = _descriptor_entry_dir(
        cache_root,
        scan,
        candidate_params=candidate_params,
        params=params,
    )
    requested = set(frame_numbers)
    if not recover_descriptor_cache_entry(
        entry_dir,
        expected_scan_fingerprint=scan_cache_fingerprint(scan),
        expected_candidate_fingerprint=candidate_policy_fingerprint(candidate_params),
        expected_params=params,
    ):
        return {}, requested

    frame = pd.read_parquet(_features_path(entry_dir))
    loaded = features_from_dataframe(frame)
    cached = {frame_number: loaded[frame_number] for frame_number in frame_numbers if frame_number in loaded}
    missing = requested - set(cached)
    return cached, missing


def save_frame_features_to_cache(
    cache_root: Path,
    scan: ScanResult,
    features: dict[int, FrameFeatures],
    *,
    candidate_params: GeometryCandidateParams,
    params: PairGeometryParams,
    computed_at: datetime,
) -> Path:
    entry_dir, _ = _descriptor_entry_dir(
        cache_root,
        scan,
        candidate_params=candidate_params,
        params=params,
    )
    scan_fp = scan_cache_fingerprint(scan)
    candidate_fp = candidate_policy_fingerprint(candidate_params)

    merged = dict(features)
    if entry_dir.is_dir() and _manifest_path(entry_dir).is_file() and _features_path(entry_dir).is_file():
        try:
            if recover_descriptor_cache_entry(
                entry_dir,
                expected_scan_fingerprint=scan_fp,
                expected_candidate_fingerprint=candidate_fp,
                expected_params=params,
            ):
                existing = features_from_dataframe(pd.read_parquet(_features_path(entry_dir)))
                merged = {**existing, **merged}
        except Exception:
            pass

    frame_numbers = tuple(sorted(merged))
    if recover_descriptor_cache_entry(
        entry_dir,
        expected_scan_fingerprint=scan_fp,
        expected_candidate_fingerprint=candidate_fp,
        expected_params=params,
        required_frame_numbers=set(frame_numbers),
    ):
        return entry_dir

    if entry_dir.exists():
        shutil.rmtree(entry_dir, ignore_errors=True)
    entry_dir.mkdir(parents=True, exist_ok=True)

    manifest = DescriptorManifest(
        version=DescriptorManifest.current_version(),
        descriptor_schema_version=DESCRIPTOR_SCHEMA_VERSION,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        video_sha256=scan.video_sha256,
        width=scan.width,
        height=scan.height,
        scan_cache_fingerprint=scan_fp,
        candidate_policy_fingerprint=candidate_fp,
        frame_count=len(frame_numbers),
        frame_numbers=list(frame_numbers),
        computed_at=computed_at,
        parameters=_feature_params_dict(params),
    )
    features_to_dataframe(merged).to_parquet(_features_path(entry_dir), index=False)
    write_json_atomic(_manifest_path(entry_dir), manifest.to_dict())
    return entry_dir


def run_cached_frame_features(
    scan: ScanResult,
    frame_numbers: tuple[int, ...],
    *,
    cache_root: Path,
    candidate_params: GeometryCandidateParams,
    params: PairGeometryParams,
    video_path: Path | None = None,
    capture_factory: Any | None = None,
    computed_at: datetime | None = None,
    force_recompute: bool = False,
) -> tuple[dict[int, FrameFeatures], bool, int, dict[str, float]]:
    """Load or extract frame features; returns (features, cache_hit, random_seeks, stage_timings)."""
    resolved_video = Path(video_path or scan.video_path).resolve()
    computed_at = computed_at or datetime.now(timezone.utc)
    requested = tuple(sorted(set(frame_numbers)))

    if not force_recompute:
        cached, missing = load_cached_frame_features_partial(
            cache_root,
            scan,
            requested,
            candidate_params=candidate_params,
            params=params,
        )
        if not missing:
            return cached, True, 0, {
                "decode_s": 0.0,
                "extract_s": 0.0,
                "cache_lookup_s": 0.0,
            }
        if cached:
            frame_times = {
                frame.frame_number: frame.time_s
                for frame in scan.frames
                if frame.frame_number in missing
            }
            new_features, seeks, stage_timings = extract_features_sequential(
                resolved_video,
                width=scan.width,
                height=scan.height,
                frame_numbers=missing,
                frame_times=frame_times,
                params=params,
                capture_factory=capture_factory,
            )
            merged = {**cached, **new_features}
            save_frame_features_to_cache(
                cache_root,
                scan,
                merged,
                candidate_params=candidate_params,
                params=params,
                computed_at=computed_at,
            )
            return merged, False, seeks, stage_timings

    frame_times = {
        frame.frame_number: frame.time_s
        for frame in scan.frames
        if frame.frame_number in set(requested)
    }
    features, seeks, stage_timings = extract_features_sequential(
        resolved_video,
        width=scan.width,
        height=scan.height,
        frame_numbers=set(requested),
        frame_times=frame_times,
        params=params,
        capture_factory=capture_factory,
    )
    save_frame_features_to_cache(
        cache_root,
        scan,
        features,
        candidate_params=candidate_params,
        params=params,
        computed_at=computed_at,
    )
    return features, False, seeks, stage_timings

