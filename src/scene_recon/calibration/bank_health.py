from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from scene_recon.calibration.geometry_candidates import graph_largest_component_fraction
from scene_recon.calibration.motion_signature import mean_min_signature_separation
from scene_recon.calibration.motion_windows import MotionWindow
from scene_recon.calibration.pair_geometry import PairEdge, PairGeometryResult, selected_pair_motion_diversity
from scene_recon.calibration.scan import FrameMetrics
from scene_recon.calibration.schema import BANK_FAILURE_REASONS, PHASE3_FAILURE_REASONS


@dataclass(frozen=True)
class BankHealthThresholds:
    min_selected_frames: int = 20
    synthetic_min_selected_frames: int = 12
    min_dominant_component_fraction: float = 0.85
    min_median_parallax: float = 0.0025
    min_edge_occupancy_frac: float = 0.12
    min_corner_occupancy_frac: float = 0.15
    min_motion_diversity: float = 0.06
    min_accepted_edges: int = 8
    max_near_duplicate_fraction: float = 0.20
    min_boundary_coverage: float = 0.08
    min_rotation_axis_diversity_deg: float = 8.0
    min_translation_direction_diversity_deg: float = 8.0


@dataclass(frozen=True)
class Phase3HealthThresholds:
    min_viable_banks: int = 3
    target_viable_banks: int = 5
    min_signature_separation: float = 0.12


@dataclass(frozen=True)
class BankHealthReport:
    bank_id: str
    status: str
    passed: bool
    failure_reasons: tuple[str, ...]
    selected_count: int
    selected_variant: int
    selection_tier: str
    candidate_count: int
    accepted_edges: int
    graph_components: int
    dominant_component_fraction: float
    median_parallax: float
    median_rotation_deg: float
    edge_occupancy_frac: float
    corner_occupancy_frac: float
    motion_diversity: float
    near_duplicate_fraction: float
    boundary_coverage: float
    rotation_axis_diversity_deg: float
    translation_direction_diversity_deg: float
    motion_signature: tuple[float, float, float, float]
    window_start_time_s: float
    window_end_time_s: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failure_reasons"] = list(self.failure_reasons)
        payload["motion_signature"] = list(self.motion_signature)
        return payload


@dataclass(frozen=True)
class Phase3HealthReport:
    passed: bool
    failure_reasons: tuple[str, ...]
    built_bank_count: int
    viable_bank_count: int
    failed_bank_count: int
    built_unique_frame_count: int
    viable_unique_frame_count: int
    viable_bank_ids: tuple[str, ...]
    bank_reports: tuple[BankHealthReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "built_bank_count": self.built_bank_count,
            "viable_bank_count": self.viable_bank_count,
            "failed_bank_count": self.failed_bank_count,
            "built_unique_frame_count": self.built_unique_frame_count,
            "viable_unique_frame_count": self.viable_unique_frame_count,
            "viable_bank_ids": list(self.viable_bank_ids),
            "bank_reports": [report.to_dict() for report in self.bank_reports],
        }


def _connected_components(
    frame_numbers: set[int],
    edges: tuple[PairEdge, ...],
) -> list[set[int]]:
    adjacency: dict[int, set[int]] = {frame: set() for frame in frame_numbers}
    for edge in edges:
        if not edge.accepted:
            continue
        adjacency.setdefault(edge.frame_a, set()).add(edge.frame_b)
        adjacency.setdefault(edge.frame_b, set()).add(edge.frame_a)
    visited: set[int] = set()
    components: list[set[int]] = []
    for frame in sorted(adjacency):
        if frame in visited:
            continue
        stack = [frame]
        component: set[int] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.add(current)
            stack.extend(neighbor for neighbor in adjacency[current] if neighbor not in visited)
        components.append(component)
    return components


def assess_bank_health(
    *,
    bank_id: str,
    window: MotionWindow,
    scan_frames: tuple[FrameMetrics, ...],
    pair_result: PairGeometryResult,
    selected_frames: tuple[int, ...],
    selected_variant: int,
    selection_tier: str,
    thresholds: BankHealthThresholds | None = None,
    synthetic: bool = False,
) -> BankHealthReport:
    thresholds = thresholds or BankHealthThresholds()
    scan_by_number = {frame.frame_number: frame for frame in scan_frames}
    selected_set = set(selected_frames)
    accepted_edges = [edge for edge in pair_result.edges if edge.accepted]

    if selected_set:
        dominant_fraction = graph_largest_component_fraction(selected_set, tuple(accepted_edges))
        components = _connected_components(selected_set, tuple(accepted_edges))
    else:
        dominant_fraction = 0.0
        components = []

    parallax_values = [
        edge.parallax_proxy
        for edge in accepted_edges
        if edge.frame_a in selected_set and edge.frame_b in selected_set
    ]
    rotation_values = [
        edge.rotation_deg
        for edge in accepted_edges
        if edge.frame_a in selected_set and edge.frame_b in selected_set
    ]
    median_parallax = float(np.median(parallax_values)) if parallax_values else 0.0
    median_rotation = float(np.median(rotation_values)) if rotation_values else 0.0
    motion_metrics = selected_pair_motion_diversity(tuple(accepted_edges), selected_set)

    selected_scan = [scan_by_number[frame] for frame in selected_frames if frame in scan_by_number]
    edge_occ = (
        float(np.median([frame.occupancy.edge_occupancy_frac() for frame in selected_scan]))
        if selected_scan
        else 0.0
    )
    corner_occ = (
        float(np.median([frame.occupancy.corner_occupancy_frac() for frame in selected_scan]))
        if selected_scan
        else 0.0
    )
    motion_diversity = float(
        abs(window.motion_signature[2]) * 0.4
        + window.affine_diversity * 0.35
        + window.residual_parallax_hint * 0.25
    )

    min_selected = (
        thresholds.synthetic_min_selected_frames if synthetic else thresholds.min_selected_frames
    )
    failure_reasons: list[str] = []
    if len(selected_frames) < min_selected:
        failure_reasons.append("insufficient_selection")
    if dominant_fraction < thresholds.min_dominant_component_fraction:
        failure_reasons.append("disconnected_bank")
    if median_parallax < thresholds.min_median_parallax:
        failure_reasons.append("insufficient_parallax")
    if edge_occ < thresholds.min_edge_occupancy_frac or corner_occ < thresholds.min_corner_occupancy_frac:
        failure_reasons.append("poor_feature_coverage")
    if motion_diversity < thresholds.min_motion_diversity:
        failure_reasons.append("low_motion_diversity")
    if len(accepted_edges) < thresholds.min_accepted_edges and not synthetic:
        failure_reasons.append("weak_pair_geometry")
    if motion_metrics.near_duplicate_fraction > thresholds.max_near_duplicate_fraction:
        failure_reasons.append("near_duplicate_dominant")
    if motion_metrics.boundary_coverage < thresholds.min_boundary_coverage:
        failure_reasons.append("poor_boundary_coverage")
    if (
        motion_metrics.rotation_axis_diversity_deg < thresholds.min_rotation_axis_diversity_deg
        and motion_metrics.translation_direction_diversity_deg
        < thresholds.min_translation_direction_diversity_deg
    ):
        failure_reasons.append("low_motion_diversity")

    for reason in failure_reasons:
        if reason not in BANK_FAILURE_REASONS:
            raise ValueError(f"unknown bank failure reason: {reason}")

    passed = not failure_reasons
    status = "viable" if passed else "failed"
    return BankHealthReport(
        bank_id=bank_id,
        status=status,
        passed=passed,
        failure_reasons=tuple(failure_reasons),
        selected_count=len(selected_frames),
        selected_variant=selected_variant,
        selection_tier=selection_tier,
        candidate_count=len(pair_result.candidate_frame_numbers),
        accepted_edges=len(accepted_edges),
        graph_components=len(components),
        dominant_component_fraction=dominant_fraction,
        median_parallax=median_parallax,
        median_rotation_deg=median_rotation,
        edge_occupancy_frac=edge_occ,
        corner_occupancy_frac=corner_occ,
        motion_diversity=motion_diversity,
        near_duplicate_fraction=motion_metrics.near_duplicate_fraction,
        boundary_coverage=motion_metrics.boundary_coverage,
        rotation_axis_diversity_deg=motion_metrics.rotation_axis_diversity_deg,
        translation_direction_diversity_deg=motion_metrics.translation_direction_diversity_deg,
        motion_signature=window.motion_signature,
        window_start_time_s=window.start_time_s,
        window_end_time_s=window.end_time_s,
    )


def assess_phase3_health(
    bank_reports: tuple[BankHealthReport, ...],
    *,
    built_unique_frame_count: int,
    viable_unique_frame_count: int,
    thresholds: Phase3HealthThresholds | None = None,
) -> Phase3HealthReport:
    thresholds = thresholds or Phase3HealthThresholds()
    viable = [report for report in bank_reports if report.passed]
    failure_reasons: list[str] = []

    if len(viable) < thresholds.min_viable_banks:
        failure_reasons.append("insufficient_viable_banks")

    signatures = [report.motion_signature for report in viable]
    if len(signatures) >= 2:
        min_sep = mean_min_signature_separation(signatures)
        if min_sep < thresholds.min_signature_separation and len(viable) >= thresholds.min_viable_banks:
            failure_reasons.append("indistinct_motion_signatures")

    for reason in failure_reasons:
        if reason not in PHASE3_FAILURE_REASONS:
            raise ValueError(f"unknown phase3 failure reason: {reason}")

    return Phase3HealthReport(
        passed=not failure_reasons,
        failure_reasons=tuple(dict.fromkeys(failure_reasons)),
        built_bank_count=len(bank_reports),
        viable_bank_count=len(viable),
        failed_bank_count=len(bank_reports) - len(viable),
        built_unique_frame_count=built_unique_frame_count,
        viable_unique_frame_count=viable_unique_frame_count,
        viable_bank_ids=tuple(report.bank_id for report in viable),
        bank_reports=bank_reports,
    )


def assert_phase3_health(report: Phase3HealthReport) -> None:
    if report.passed:
        return
    reasons = ", ".join(report.failure_reasons)
    raise RuntimeError(f"phase 3 multi-bank calibration failed health checks: {reasons}")
