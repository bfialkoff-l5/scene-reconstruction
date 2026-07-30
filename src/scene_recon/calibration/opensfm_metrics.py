from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Phase4GateThresholds:
    min_reconstructed_fraction: float = 0.5
    min_registered_shots: int = 5
    min_points: int = 50
    min_mean_track_length: float = 3.0


@dataclass(frozen=True)
class BranchMetrics:
    bank_id: str
    branch: str
    tier: str
    selected_frame_count: int
    reconstructed_shot_count: int
    reconstructed_fraction: float
    component_count: int
    registered_shots: int
    point_count: int
    observation_count: int
    mean_track_length: float
    median_track_length: float
    reprojection_median_px: float | None
    reprojection_p95_px: float | None
    camera_model: str
    passed_local_gate: bool
    failure_reasons: tuple[str, ...]
    retries: tuple[dict[str, Any], ...] = ()


def parse_stats_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def metrics_from_project(
    *,
    project_dir: Path,
    bank_id: str,
    branch: str,
    tier: str,
    selected_frame_count: int,
    thresholds: Phase4GateThresholds | None = None,
    retries: tuple[dict[str, Any], ...] = (),
) -> BranchMetrics:
    thresholds = thresholds or Phase4GateThresholds()
    stats_path = project_dir / "stats" / "stats.json"
    stats = parse_stats_json(stats_path)
    recon_stats = stats.get("reconstruction_statistics", [{}])
    if isinstance(recon_stats, list) and recon_stats:
        recon = recon_stats[0]
    elif isinstance(recon_stats, dict):
        recon = recon_stats
    else:
        recon = {}

    reconstructed_shots = int(recon.get("reconstructed_shots_count", 0) or 0)
    component_count = int(recon.get("components", 0) or 0)
    point_count = int(recon.get("reconstructed_points_count", 0) or 0)
    observation_count = int(recon.get("observations_count", 0) or 0)
    mean_track_length = float(recon.get("average_track_length", -1.0) or -1.0)
    median_track_length = _median_track_length(recon.get("histogram_track_length", {}))
    reproj_median, reproj_p95 = _reprojection_stats(recon)

    camera_model = _camera_model_from_project(project_dir)
    reconstructed_fraction = (
        reconstructed_shots / selected_frame_count if selected_frame_count > 0 else 0.0
    )

    failure_reasons: list[str] = []
    if reconstructed_fraction < thresholds.min_reconstructed_fraction:
        failure_reasons.append("low_reconstructed_fraction")
    if reconstructed_shots < thresholds.min_registered_shots:
        failure_reasons.append("insufficient_registered_shots")
    if point_count < thresholds.min_points:
        failure_reasons.append("insufficient_points")
    if mean_track_length >= 0 and mean_track_length < thresholds.min_mean_track_length:
        failure_reasons.append("short_tracks")

    return BranchMetrics(
        bank_id=bank_id,
        branch=branch,
        tier=tier,
        selected_frame_count=selected_frame_count,
        reconstructed_shot_count=reconstructed_shots,
        reconstructed_fraction=reconstructed_fraction,
        component_count=component_count,
        registered_shots=reconstructed_shots,
        point_count=point_count,
        observation_count=observation_count,
        mean_track_length=mean_track_length,
        median_track_length=median_track_length,
        reprojection_median_px=reproj_median,
        reprojection_p95_px=reproj_p95,
        camera_model=camera_model,
        passed_local_gate=not failure_reasons,
        failure_reasons=tuple(failure_reasons),
        retries=retries,
    )


def _median_track_length(histogram: dict[str, int] | dict[int, int]) -> float:
    if not histogram:
        return -1.0
    lengths: list[int] = []
    for length, count in histogram.items():
        lengths.extend([int(length)] * int(count))
    if not lengths:
        return -1.0
    return float(np.median(np.array(lengths, dtype=float)))


def _reprojection_stats(recon: dict[str, Any]) -> tuple[float | None, float | None]:
    hist_payload = recon.get("reprojection_histogram_pixels")
    if not hist_payload or not isinstance(hist_payload, (list, tuple)) or len(hist_payload) != 2:
        avg = recon.get("reprojection_error_pixels")
        if avg is None or avg < 0:
            return None, None
        return float(avg), None
    counts, bins = hist_payload
    if not counts or not bins:
        avg = recon.get("reprojection_error_pixels")
        return (float(avg), None) if avg is not None and avg >= 0 else (None, None)
    total = float(sum(counts))
    if total <= 0:
        return None, None
    cumulative = 0.0
    median = None
    p95 = None
    for count, upper in zip(counts, bins[1:], strict=False):
        cumulative += float(count)
        fraction = cumulative / total
        if median is None and fraction >= 0.5:
            median = float(upper)
        if p95 is None and fraction >= 0.95:
            p95 = float(upper)
            break
    if median is None:
        median = float(recon.get("reprojection_error_pixels", 0.0))
    return median, p95


def _camera_model_from_project(project_dir: Path) -> str:
    camera_models_path = project_dir / "camera_models.json"
    if not camera_models_path.is_file():
        return "unknown"
    payload = json.loads(camera_models_path.read_text(encoding="utf-8"))
    if not payload:
        return "unknown"
    first = next(iter(payload.values()))
    projection = first.get("projection_type", "unknown")
    width = first.get("width", "?")
    height = first.get("height", "?")
    return f"{projection}:{width}x{height}"


def metrics_to_dict(metrics: BranchMetrics) -> dict[str, Any]:
    return {
        "bank_id": metrics.bank_id,
        "branch": metrics.branch,
        "tier": metrics.tier,
        "selected_frame_count": metrics.selected_frame_count,
        "reconstructed_shot_count": metrics.reconstructed_shot_count,
        "reconstructed_fraction": metrics.reconstructed_fraction,
        "component_count": metrics.component_count,
        "registered_shots": metrics.registered_shots,
        "point_count": metrics.point_count,
        "observation_count": metrics.observation_count,
        "mean_track_length": metrics.mean_track_length,
        "median_track_length": metrics.median_track_length,
        "reprojection_median_px": metrics.reprojection_median_px,
        "reprojection_p95_px": metrics.reprojection_p95_px,
        "camera_model": metrics.camera_model,
        "passed_local_gate": metrics.passed_local_gate,
        "failure_reasons": list(metrics.failure_reasons),
        "retries": list(metrics.retries),
    }


def comparison_row(
    *,
    bank_id: str,
    blind: BranchMetrics,
    lab: BranchMetrics,
) -> dict[str, Any]:
    return {
        "bank_id": bank_id,
        "tier": blind.tier,
        "blind_reconstructed_fraction": blind.reconstructed_fraction,
        "lab_reconstructed_fraction": lab.reconstructed_fraction,
        "delta_reconstructed_fraction": lab.reconstructed_fraction - blind.reconstructed_fraction,
        "blind_mean_track_length": blind.mean_track_length,
        "lab_mean_track_length": lab.mean_track_length,
        "delta_mean_track_length": lab.mean_track_length - blind.mean_track_length,
        "blind_reprojection_median_px": blind.reprojection_median_px,
        "lab_reprojection_median_px": lab.reprojection_median_px,
        "delta_reprojection_median_px": (
            None
            if blind.reprojection_median_px is None or lab.reprojection_median_px is None
            else lab.reprojection_median_px - blind.reprojection_median_px
        ),
        "blind_passed": blind.passed_local_gate,
        "lab_passed": lab.passed_local_gate,
        "blind_failure_reasons": ",".join(blind.failure_reasons),
        "lab_failure_reasons": ",".join(lab.failure_reasons),
    }
