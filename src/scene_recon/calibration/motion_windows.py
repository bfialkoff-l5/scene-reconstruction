from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import numpy as np

from scene_recon.calibration.motion_signature import (
    scaled_signature_distance,
    temporal_spread_diagnostics,
)
from scene_recon.calibration.motion_timeline import MotionInterval, MotionTimelineResult
from scene_recon.calibration.scan import FrameMetrics
from scene_recon.calibration.schema import MOTION_WINDOW_COLUMNS, MOTION_WINDOW_REJECT_REASONS

MOTION_WINDOW_VERSION = "1.0.0"


@dataclass(frozen=True)
class MotionWindowParams:
    window_s: float = 6.0
    hop_s: float = 3.0
    min_windows: int = 8
    max_windows: int = 12
    min_flow_rms: float = 0.35
    min_affine_diversity: float = 0.08
    min_residual_ratio: float = 0.05
    max_motion_blur: float = 0.72
    min_feature_count: float = 18.0
    min_flow_reliability: float = 0.25
    min_sharpness: float = 0.12
    min_edge_occupancy: float = 0.12
    min_corner_occupancy: float = 0.15
    uniform_motion_residual_cap: float = 0.04
    motion_window_version: str = MOTION_WINDOW_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MotionWindowParams:
        return cls(
            window_s=float(data.get("window_s", cls.window_s)),
            hop_s=float(data.get("hop_s", cls.hop_s)),
            min_windows=int(data.get("min_windows", cls.min_windows)),
            max_windows=int(data.get("max_windows", cls.max_windows)),
            min_flow_rms=float(data.get("min_flow_rms", cls.min_flow_rms)),
            min_affine_diversity=float(data.get("min_affine_diversity", cls.min_affine_diversity)),
            min_residual_ratio=float(data.get("min_residual_ratio", cls.min_residual_ratio)),
            max_motion_blur=float(data.get("max_motion_blur", cls.max_motion_blur)),
            min_feature_count=float(data.get("min_feature_count", cls.min_feature_count)),
            min_flow_reliability=float(data.get("min_flow_reliability", cls.min_flow_reliability)),
            min_sharpness=float(data.get("min_sharpness", cls.min_sharpness)),
            min_edge_occupancy=float(data.get("min_edge_occupancy", cls.min_edge_occupancy)),
            min_corner_occupancy=float(data.get("min_corner_occupancy", cls.min_corner_occupancy)),
            uniform_motion_residual_cap=float(
                data.get("uniform_motion_residual_cap", cls.uniform_motion_residual_cap)
            ),
            motion_window_version=str(data.get("motion_window_version", cls.motion_window_version)),
        )


@dataclass(frozen=True)
class MotionWindow:
    window_index: int
    start_time_s: float
    end_time_s: float
    start_frame: int
    end_frame: int
    score: float
    usable_motion: float
    affine_diversity: float
    residual_parallax_hint: float
    content_quality: float
    flow_reliability: float
    motion_signature: tuple[float, float, float, float]
    selected: bool
    reject_reason: str

    def to_row(self) -> dict[str, str | int | float]:
        sig = self.motion_signature
        return {
            "window_index": self.window_index,
            "start_time_s": f"{self.start_time_s:.6f}",
            "end_time_s": f"{self.end_time_s:.6f}",
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "score": f"{self.score:.6f}",
            "usable_motion": f"{self.usable_motion:.6f}",
            "affine_diversity": f"{self.affine_diversity:.6f}",
            "residual_parallax_hint": f"{self.residual_parallax_hint:.6f}",
            "content_quality": f"{self.content_quality:.6f}",
            "flow_reliability": f"{self.flow_reliability:.6f}",
            "motion_sig_tx": f"{sig[0]:.6f}",
            "motion_sig_ty": f"{sig[1]:.6f}",
            "motion_sig_rot": f"{sig[2]:.6f}",
            "motion_sig_div": f"{sig[3]:.6f}",
            "selected": "true" if self.selected else "false",
            "reject_reason": self.reject_reason,
        }


@dataclass(frozen=True)
class MotionWindowResult:
    windows: tuple[MotionWindow, ...]
    selected_windows: tuple[MotionWindow, ...]
    params: MotionWindowParams


def _intervals_in_window(
    intervals: tuple[MotionInterval, ...],
    start_time_s: float,
    end_time_s: float,
) -> list[MotionInterval]:
    return [
        interval
        for interval in intervals
        if interval.end_time_s > start_time_s and interval.start_time_s < end_time_s
    ]


def _scan_frames_in_window(
    scan_frames: tuple[FrameMetrics, ...],
    start_time_s: float,
    end_time_s: float,
) -> list[FrameMetrics]:
    return [
        frame
        for frame in scan_frames
        if frame.time_s >= start_time_s and frame.time_s <= end_time_s
    ]


AFFINE_DIVERSITY_SCALE_FLOOR = 0.05


def _robust_component_scale(values: np.ndarray, *, floor: float = AFFINE_DIVERSITY_SCALE_FLOOR) -> float:
    if values.size < 2:
        return max(floor, 1.0)
    mad = float(np.median(np.abs(values - np.median(values))))
    median_abs = float(np.median(np.abs(values)))
    scale_floor = max(floor, floor * max(median_abs, 1.0))
    return max(mad * 1.4826, scale_floor)


def _affine_diversity(intervals: list[MotionInterval]) -> float:
    if len(intervals) < 2:
        return 0.0
    tx = np.array([interval.affine_tx for interval in intervals], dtype=np.float64)
    ty = np.array([interval.affine_ty for interval in intervals], dtype=np.float64)
    rot = np.array([interval.rotation_deg for interval in intervals], dtype=np.float64)
    div = np.array([interval.divergence for interval in intervals], dtype=np.float64)
    scales = (
        _robust_component_scale(tx),
        _robust_component_scale(ty),
        _robust_component_scale(rot),
        _robust_component_scale(div),
    )
    normalized = (
        tx / scales[0],
        ty / scales[1],
        rot / scales[2],
        div / scales[3],
    )
    return float(np.mean([float(np.std(series)) for series in normalized]))


def _motion_signature(intervals: list[MotionInterval]) -> tuple[float, float, float, float]:
    if not intervals:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(np.median([interval.affine_tx for interval in intervals])),
        float(np.median([interval.affine_ty for interval in intervals])),
        float(np.median([interval.rotation_deg for interval in intervals])),
        float(np.median([interval.divergence for interval in intervals])),
    )


def _content_quality(frames: list[FrameMetrics]) -> float:
    if not frames:
        return 0.0
    sharpness = float(np.median([frame.sharpness for frame in frames]))
    features = float(np.median([frame.feature_count for frame in frames]))
    edge_occ = float(np.median([frame.occupancy.edge_occupancy_frac() for frame in frames]))
    corner_occ = float(np.median([frame.occupancy.corner_occupancy_frac() for frame in frames]))
    blur = float(np.median([frame.motion_blur for frame in frames]))
    return (
        0.3 * min(sharpness / 1.0, 1.0)
        + 0.25 * min(features / 80.0, 1.0)
        + 0.2 * edge_occ
        + 0.15 * corner_occ
        + 0.1 * (1.0 - min(blur, 1.0))
    )


def _reject_reason_for_window(
    *,
    usable_motion: float,
    affine_diversity: float,
    residual_parallax_hint: float,
    content_quality: float,
    flow_reliability: float,
    frames: list[FrameMetrics],
    params: MotionWindowParams,
) -> str:
    if usable_motion < params.min_flow_rms:
        return "static"
    if frames:
        if float(np.median([frame.motion_blur for frame in frames])) > params.max_motion_blur:
            return "blurred"
        if float(np.median([frame.feature_count for frame in frames])) < params.min_feature_count:
            return "untextured"
        if float(np.median([frame.sharpness for frame in frames])) < params.min_sharpness:
            return "blurred"
        if float(np.median([frame.occupancy.edge_occupancy_frac() for frame in frames])) < params.min_edge_occupancy:
            return "untextured"
        if (
            float(np.median([frame.occupancy.corner_occupancy_frac() for frame in frames]))
            < params.min_corner_occupancy
        ):
            return "untextured"
    if flow_reliability < params.min_flow_reliability:
        return "unreliable"
    if (
        affine_diversity < params.min_affine_diversity
        and residual_parallax_hint < params.uniform_motion_residual_cap
    ):
        return "uniform_motion"
    if residual_parallax_hint < params.min_residual_ratio and affine_diversity < params.min_affine_diversity:
        return "uniform_motion"
    return ""


def _window_score(
    usable_motion: float,
    affine_diversity: float,
    residual_parallax_hint: float,
    content_quality: float,
    flow_reliability: float,
) -> float:
    return (
        0.28 * min(usable_motion / 2.0, 1.0)
        + 0.22 * min(affine_diversity / 1.0, 1.0)
        + 0.2 * min(residual_parallax_hint / 0.5, 1.0)
        + 0.18 * content_quality
        + 0.12 * flow_reliability
    )


def _signature_distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return scaled_signature_distance(a, b)


def _window_temporal_score(
    selected: list[MotionWindow],
    candidate: MotionWindow,
    *,
    video_duration_s: float,
) -> float:
    midpoints = [0.5 * (window.start_time_s + window.end_time_s) for window in selected]
    midpoints.append(0.5 * (candidate.start_time_s + candidate.end_time_s))
    diagnostics = temporal_spread_diagnostics(midpoints, video_duration_s=video_duration_s)
    return diagnostics["temporal_span_frac"] - 0.1 * diagnostics["late_cluster_fraction"]


def enumerate_motion_windows(
    timeline: MotionTimelineResult,
    scan_frames: tuple[FrameMetrics, ...],
    *,
    params: MotionWindowParams | None = None,
) -> MotionWindowResult:
    params = params or MotionWindowParams()
    if not timeline.intervals:
        return MotionWindowResult(windows=tuple(), selected_windows=tuple(), params=params)

    duration_s = timeline.intervals[-1].end_time_s
    start = 0.0
    candidates: list[MotionWindow] = []
    window_index = 0
    while start + params.window_s <= duration_s + 1e-6:
        end = start + params.window_s
        window_intervals = _intervals_in_window(timeline.intervals, start, end)
        window_frames = _scan_frames_in_window(scan_frames, start, end)
        usable_motion = float(np.median([interval.flow_rms for interval in window_intervals])) if window_intervals else 0.0
        affine_diversity = _affine_diversity(window_intervals)
        if window_intervals:
            residual_parallax_hint = float(
                np.median(
                    [
                        interval.residual_flow_rms / max(interval.flow_rms, 1e-6)
                        for interval in window_intervals
                    ]
                )
            )
            flow_reliability = float(np.median([interval.flow_reliability for interval in window_intervals]))
        else:
            residual_parallax_hint = 0.0
            flow_reliability = 0.0
        content_quality = _content_quality(window_frames)
        signature = _motion_signature(window_intervals)
        reject_reason = _reject_reason_for_window(
            usable_motion=usable_motion,
            affine_diversity=affine_diversity,
            residual_parallax_hint=residual_parallax_hint,
            content_quality=content_quality,
            flow_reliability=flow_reliability,
            frames=window_frames,
            params=params,
        )
        score = _window_score(
            usable_motion,
            affine_diversity,
            residual_parallax_hint,
            content_quality,
            flow_reliability,
        )
        start_frame = window_frames[0].frame_number if window_frames else 0
        end_frame = window_frames[-1].frame_number if window_frames else 0
        candidates.append(
            MotionWindow(
                window_index=window_index,
                start_time_s=start,
                end_time_s=end,
                start_frame=start_frame,
                end_frame=end_frame,
                score=score,
                usable_motion=usable_motion,
                affine_diversity=affine_diversity,
                residual_parallax_hint=residual_parallax_hint,
                content_quality=content_quality,
                flow_reliability=flow_reliability,
                motion_signature=signature,
                selected=False,
                reject_reason=reject_reason,
            )
        )
        window_index += 1
        start += params.hop_s

    eligible = [window for window in candidates if not window.reject_reason]
    ranked = sorted(eligible, key=lambda window: (-window.score, window.window_index))
    selected: list[MotionWindow] = []
    for window in ranked:
        if len(selected) >= params.max_windows:
            break
        if selected:
            min_sep = min(abs(window.start_time_s - chosen.start_time_s) for chosen in selected)
            if min_sep < params.hop_s * 0.8:
                continue
            min_sig = min(_signature_distance(window.motion_signature, chosen.motion_signature) for chosen in selected)
            if min_sig < 0.15 and len(selected) >= params.min_windows:
                continue
        selected.append(
            MotionWindow(
                window_index=window.window_index,
                start_time_s=window.start_time_s,
                end_time_s=window.end_time_s,
                start_frame=window.start_frame,
                end_frame=window.end_frame,
                score=window.score,
                usable_motion=window.usable_motion,
                affine_diversity=window.affine_diversity,
                residual_parallax_hint=window.residual_parallax_hint,
                content_quality=window.content_quality,
                flow_reliability=window.flow_reliability,
                motion_signature=window.motion_signature,
                selected=True,
                reject_reason="",
            )
        )

    if len(selected) < params.min_windows:
        for window in ranked:
            if any(item.window_index == window.window_index for item in selected):
                continue
            selected.append(
                MotionWindow(
                    window_index=window.window_index,
                    start_time_s=window.start_time_s,
                    end_time_s=window.end_time_s,
                    start_frame=window.start_frame,
                    end_frame=window.end_frame,
                    score=window.score,
                    usable_motion=window.usable_motion,
                    affine_diversity=window.affine_diversity,
                    residual_parallax_hint=window.residual_parallax_hint,
                    content_quality=window.content_quality,
                    flow_reliability=window.flow_reliability,
                    motion_signature=window.motion_signature,
                    selected=True,
                    reject_reason="",
                )
            )
            if len(selected) >= params.min_windows:
                break

    selected_indices = {window.window_index for window in selected}
    final_windows = tuple(
        MotionWindow(
            window_index=window.window_index,
            start_time_s=window.start_time_s,
            end_time_s=window.end_time_s,
            start_frame=window.start_frame,
            end_frame=window.end_frame,
            score=window.score,
            usable_motion=window.usable_motion,
            affine_diversity=window.affine_diversity,
            residual_parallax_hint=window.residual_parallax_hint,
            content_quality=window.content_quality,
            flow_reliability=window.flow_reliability,
            motion_signature=window.motion_signature,
            selected=window.window_index in selected_indices,
            reject_reason=window.reject_reason,
        )
        for window in candidates
    )
    return MotionWindowResult(
        windows=final_windows,
        selected_windows=tuple(window for window in final_windows if window.selected),
        params=params,
    )


def write_motion_windows_csv(path: Path, windows: Iterable[MotionWindow]) -> None:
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
        writer = csv.DictWriter(handle, fieldnames=MOTION_WINDOW_COLUMNS)
        writer.writeheader()
        for window in windows:
            reason = window.reject_reason
            if reason and reason not in MOTION_WINDOW_REJECT_REASONS:
                raise ValueError(f"unknown motion window reject reason: {reason!r}")
            writer.writerow(window.to_row())
        temp_path = handle.name
    os.replace(temp_path, path)
