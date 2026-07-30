from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Iterator

import cv2
import numpy as np

from scene_recon.calibration.scan import resize_for_scan, sha256_file
from scene_recon.calibration.schema import MOTION_TIMELINE_COLUMNS

MOTION_TIMELINE_VERSION = "2.0.0"
MOTION_TIMELINE_SCHEMA_VERSION = "2"


@dataclass(frozen=True)
class MotionTimelineParams:
    """Video-only optical-flow timeline configuration (no poses/IMU/GPS)."""

    sample_hz: float = 8.0
    max_side: int = 384
    farneback_pyr_scale: float = 0.5
    farneback_levels: int = 3
    farneback_winsize: int = 15
    farneback_iterations: int = 3
    farneback_poly_n: int = 5
    farneback_poly_sigma: float = 1.2
    flow_grid_stride: int = 8
    min_flow_magnitude_frac: float = 0.08
    irls_iterations: int = 5
    irls_huber_k: float = 1.345
    timeline_version: str = MOTION_TIMELINE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MotionTimelineParams:
        return cls(
            sample_hz=float(data.get("sample_hz", cls.sample_hz)),
            max_side=int(data.get("max_side", cls.max_side)),
            farneback_pyr_scale=float(data.get("farneback_pyr_scale", cls.farneback_pyr_scale)),
            farneback_levels=int(data.get("farneback_levels", cls.farneback_levels)),
            farneback_winsize=int(data.get("farneback_winsize", cls.farneback_winsize)),
            farneback_iterations=int(
                data.get("farneback_iterations", cls.farneback_iterations)
            ),
            farneback_poly_n=int(data.get("farneback_poly_n", cls.farneback_poly_n)),
            farneback_poly_sigma=float(data.get("farneback_poly_sigma", cls.farneback_poly_sigma)),
            flow_grid_stride=int(data.get("flow_grid_stride", cls.flow_grid_stride)),
            min_flow_magnitude_frac=float(
                data.get("min_flow_magnitude_frac", cls.min_flow_magnitude_frac)
            ),
            irls_iterations=int(data.get("irls_iterations", cls.irls_iterations)),
            irls_huber_k=float(data.get("irls_huber_k", cls.irls_huber_k)),
            timeline_version=str(data.get("timeline_version", cls.timeline_version)),
        )


@dataclass(frozen=True)
class MotionInterval:
    interval_index: int
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    flow_rms: float
    affine_tx: float
    affine_ty: float
    rotation_deg: float
    divergence: float
    shear: float
    residual_flow_rms: float
    spatial_coverage_frac: float
    flow_reliability: float

    def to_row(self) -> dict[str, str | int | float]:
        return {
            "interval_index": self.interval_index,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time_s": f"{self.start_time_s:.6f}",
            "end_time_s": f"{self.end_time_s:.6f}",
            "flow_rms": f"{self.flow_rms:.6f}",
            "affine_tx": f"{self.affine_tx:.6f}",
            "affine_ty": f"{self.affine_ty:.6f}",
            "rotation_deg": f"{self.rotation_deg:.6f}",
            "divergence": f"{self.divergence:.6f}",
            "shear": f"{self.shear:.6f}",
            "residual_flow_rms": f"{self.residual_flow_rms:.6f}",
            "spatial_coverage_frac": f"{self.spatial_coverage_frac:.6f}",
            "flow_reliability": f"{self.flow_reliability:.6f}",
        }


@dataclass(frozen=True)
class MotionTimelineResult:
    video_path: Path
    video_sha256: str
    width: int
    height: int
    fps: float
    intervals: tuple[MotionInterval, ...]
    params: MotionTimelineParams
    computed_at: datetime
    elapsed_s: float
    cache_hit: bool = False

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "video_sha256": self.video_sha256,
            "width": self.width,
            "height": self.height,
            "motion_timeline_version": MOTION_TIMELINE_VERSION,
            "motion_timeline_schema_version": MOTION_TIMELINE_SCHEMA_VERSION,
            "parameters": self.params.to_dict(),
        }

    def fingerprint(self) -> str:
        canonical = json.dumps(self.fingerprint_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def motion_timeline_cache_key(
    *,
    video_sha256: str,
    width: int,
    height: int,
    parameters: dict[str, Any],
) -> str:
    payload = {
        "video_sha256": video_sha256,
        "width": width,
        "height": height,
        "motion_timeline_version": MOTION_TIMELINE_VERSION,
        "motion_timeline_schema_version": MOTION_TIMELINE_SCHEMA_VERSION,
        "parameters": parameters,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _to_gray_resized(frame: np.ndarray, max_side: int) -> np.ndarray:
    resized = resize_for_scan(frame, max_side)
    if resized.ndim == 3:
        return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return resized


def _compute_farneback_flow(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    params: MotionTimelineParams,
) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        params.farneback_pyr_scale,
        params.farneback_levels,
        params.farneback_winsize,
        params.farneback_iterations,
        params.farneback_poly_n,
        params.farneback_poly_sigma,
        0,
    )


def _huber_weights(residuals: np.ndarray, *, huber_k: float) -> np.ndarray:
    abs_residual = np.abs(residuals)
    weights = np.ones_like(abs_residual)
    large = abs_residual > huber_k
    weights[large] = huber_k / np.maximum(abs_residual[large], 1e-12)
    return weights


def _irls_affine_coefficients(
    xn: np.ndarray,
    yn: np.ndarray,
    values: np.ndarray,
    *,
    weights: np.ndarray,
    iterations: int,
    huber_k: float,
) -> np.ndarray:
    design = np.stack([xn, yn, np.ones_like(xn)], axis=1)
    current_weights = weights.copy()
    coeff = np.zeros(3, dtype=np.float64)
    for _ in range(max(1, iterations)):
        weighted_design = design * current_weights[:, None]
        weighted_values = values * current_weights
        coeff, _, _, _ = np.linalg.lstsq(weighted_design, weighted_values, rcond=None)
        residual = values - design @ coeff
        current_weights = weights * _huber_weights(residual, huber_k=huber_k)
    return coeff


def fit_affine_flow_metrics(
    flow: np.ndarray,
    *,
    params: MotionTimelineParams,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Robust IRLS global affine fit."""
    height, width = flow.shape[:2]
    stride = max(1, params.flow_grid_stride)
    ys = np.arange(0, height, stride)
    xs = np.arange(0, width, stride)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    u = flow[grid_y, grid_x, 0].astype(np.float64).ravel()
    v = flow[grid_y, grid_x, 1].astype(np.float64).ravel()
    xn = (grid_x.astype(np.float64).ravel() - (width - 1) * 0.5) / max(width * 0.5, 1.0)
    yn = (grid_y.astype(np.float64).ravel() - (height - 1) * 0.5) / max(height * 0.5, 1.0)

    magnitude = np.sqrt(u * u + v * v)
    if magnitude.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    flow_rms = float(np.sqrt(np.mean(magnitude * magnitude)))
    med_mag = float(np.median(magnitude))
    threshold = max(1e-6, med_mag * params.min_flow_magnitude_frac)
    valid = magnitude >= threshold
    coverage = float(np.mean(valid))
    if not np.any(valid):
        return flow_rms, 0.0, 0.0, 0.0, 0.0, 0.0, flow_rms, coverage, 0.0

    base_weights = np.ones(int(valid.sum()), dtype=np.float64)
    coeff_u = _irls_affine_coefficients(
        xn[valid],
        yn[valid],
        u[valid],
        weights=base_weights,
        iterations=params.irls_iterations,
        huber_k=params.irls_huber_k,
    )
    coeff_v = _irls_affine_coefficients(
        xn[valid],
        yn[valid],
        v[valid],
        weights=base_weights,
        iterations=params.irls_iterations,
        huber_k=params.irls_huber_k,
    )

    pred_u = coeff_u[0] * xn + coeff_u[1] * yn + coeff_u[2]
    pred_v = coeff_v[0] * xn + coeff_v[1] * yn + coeff_v[2]
    residual = np.sqrt((u - pred_u) ** 2 + (v - pred_v) ** 2)
    residual_rms = float(np.sqrt(np.mean(residual[valid] ** 2)))

    a, b, tx_norm = coeff_u
    c, d, ty_norm = coeff_v
    rotation_deg = float(np.degrees(np.arctan2(c - b, a + d) * 0.5))
    divergence = float(a + d)
    shear = float(0.5 * (b + c))
    tx_px = float(tx_norm * width * 0.5)
    ty_px = float(ty_norm * height * 0.5)

    reliability = float(coverage * min(1.0, flow_rms / max(med_mag, 1e-6)))
    return flow_rms, tx_px, ty_px, rotation_deg, divergence, shear, residual_rms, coverage, reliability


def _fit_affine_flow_metrics(
    flow: np.ndarray,
    *,
    params: MotionTimelineParams,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    return fit_affine_flow_metrics(flow, params=params)


def _sample_frame_indices(frame_count: int, fps: float, sample_hz: float) -> list[int]:
    if frame_count <= 1:
        return [0]
    if sample_hz <= 0.0 or fps <= 0.0:
        return list(range(frame_count))
    step = max(1, int(round(fps / sample_hz)))
    indices = list(range(0, frame_count, step))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return sorted(set(indices))


def compute_motion_timeline(
    video_path: Path,
    *,
    width: int,
    height: int,
    params: MotionTimelineParams | None = None,
    computed_at: datetime | None = None,
) -> MotionTimelineResult:
    params = params or MotionTimelineParams()
    resolved = Path(video_path).resolve()
    video_sha256 = sha256_file(resolved)
    start = time.perf_counter()

    capture = cv2.VideoCapture(str(resolved))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {resolved}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_indices = _sample_frame_indices(frame_count, fps, params.sample_hz)

    intervals: list[MotionInterval] = []
    prev_gray: np.ndarray | None = None
    prev_frame_number = 0
    prev_time_s = 0.0

    for sample_index, frame_number in enumerate(sample_indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        gray = _to_gray_resized(frame, params.max_side)
        time_s = frame_number / fps if fps > 0 else float(frame_number)

        if prev_gray is not None and sample_index > 0:
            flow = _compute_farneback_flow(prev_gray, gray, params)
            (
                flow_rms,
                affine_tx,
                affine_ty,
                rotation_deg,
                divergence,
                shear,
                residual_flow_rms,
                spatial_coverage_frac,
                flow_reliability,
            ) = _fit_affine_flow_metrics(flow, params=params)
            intervals.append(
                MotionInterval(
                    interval_index=len(intervals),
                    start_frame=prev_frame_number,
                    end_frame=frame_number,
                    start_time_s=prev_time_s,
                    end_time_s=time_s,
                    flow_rms=flow_rms,
                    affine_tx=affine_tx,
                    affine_ty=affine_ty,
                    rotation_deg=rotation_deg,
                    divergence=divergence,
                    shear=shear,
                    residual_flow_rms=residual_flow_rms,
                    spatial_coverage_frac=spatial_coverage_frac,
                    flow_reliability=flow_reliability,
                )
            )

        prev_gray = gray
        prev_frame_number = frame_number
        prev_time_s = time_s

    capture.release()
    computed = computed_at or datetime.now(timezone.utc)
    return MotionTimelineResult(
        video_path=resolved,
        video_sha256=video_sha256,
        width=width,
        height=height,
        fps=fps,
        intervals=tuple(intervals),
        params=params,
        computed_at=computed,
        elapsed_s=time.perf_counter() - start,
    )


def write_motion_timeline_csv(path: Path, intervals: Iterable[MotionInterval]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        delete=False,
        prefix=f".{path.name}.",
        suffix=".tmp",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=MOTION_TIMELINE_COLUMNS)
        writer.writeheader()
        for interval in intervals:
            writer.writerow(interval.to_row())
        temp_path = handle.name
    os.replace(temp_path, path)


def read_motion_timeline_csv(path: Path) -> list[MotionInterval]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"motion_timeline.csv missing header: {path}")
        if tuple(reader.fieldnames) != MOTION_TIMELINE_COLUMNS:
            raise ValueError(
                f"motion_timeline.csv columns mismatch in {path}: "
                f"expected {MOTION_TIMELINE_COLUMNS}, got {tuple(reader.fieldnames)}"
            )
        rows: list[MotionInterval] = []
        for row in reader:
            rows.append(
                MotionInterval(
                    interval_index=int(row["interval_index"]),
                    start_frame=int(row["start_frame"]),
                    end_frame=int(row["end_frame"]),
                    start_time_s=float(row["start_time_s"]),
                    end_time_s=float(row["end_time_s"]),
                    flow_rms=float(row["flow_rms"]),
                    affine_tx=float(row["affine_tx"]),
                    affine_ty=float(row["affine_ty"]),
                    rotation_deg=float(row["rotation_deg"]),
                    divergence=float(row["divergence"]),
                    shear=float(row["shear"]),
                    residual_flow_rms=float(row["residual_flow_rms"]),
                    spatial_coverage_frac=float(row["spatial_coverage_frac"]),
                    flow_reliability=float(row["flow_reliability"]),
                )
            )
        return rows
