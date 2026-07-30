from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from scene_recon.calibration.pair_geometry import PairEdge, PairGeometryParams, PairGeometryResult
from scene_recon.calibration.scan import FrameMetrics
from scene_recon.calibration.schema import HEALTH_FAILURE_REASONS


@dataclass(frozen=True)
class HealthThresholds:
    min_accepted_scan_frames: int = 80
    min_accepted_edges: int = 40
    min_graph_component_fraction: float = 0.85
    min_median_parallax: float = 0.003
    max_pure_rotation_fraction: float = 0.75
    max_pure_translation_fraction: float = 0.75
    min_selected_frames: int = 50


@dataclass(frozen=True)
class HealthReport:
    passed: bool
    failure_reasons: tuple[str, ...]
    accepted_scan_frames: int
    accepted_edges: int
    graph_components: int
    largest_component_fraction: float
    median_parallax: float
    median_rotation_deg: float
    median_displacement: float
    pure_rotation_fraction: float
    pure_translation_fraction: float
    homography_dominant_fraction: float
    ambiguous_texture_fraction: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failure_reasons"] = list(self.failure_reasons)
        return payload


def _active_accepted_nodes(
    edges: tuple[PairEdge, ...],
) -> set[int]:
    return {
        frame
        for edge in edges
        if edge.accepted
        for frame in (edge.frame_a, edge.frame_b)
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


def assess_pair_geometry_health(
    scan_frames: tuple[FrameMetrics, ...],
    pair_result: PairGeometryResult,
    *,
    params: PairGeometryParams | None = None,
    thresholds: HealthThresholds | None = None,
) -> HealthReport:
    params = params or pair_result.params
    thresholds = thresholds or HealthThresholds()

    accepted_scan = [frame for frame in scan_frames if frame.accepted]
    accepted_edges = [edge for edge in pair_result.edges if edge.accepted]

    active_nodes = _active_accepted_nodes(tuple(accepted_edges))
    if pair_result.candidate_frame_numbers:
        candidate_pool_size = len(pair_result.candidate_frame_numbers)
    else:
        candidate_pool_size = len(accepted_scan)
    if active_nodes:
        components = _connected_components(active_nodes, tuple(accepted_edges))
        largest = max((len(component) for component in components), default=0)
        largest_fraction = largest / len(active_nodes)
        candidate_coverage_fraction = largest / max(candidate_pool_size, 1)
    else:
        components = []
        largest_fraction = 0.0
        candidate_coverage_fraction = 0.0

    parallax_values = [edge.parallax_proxy for edge in accepted_edges]
    rotation_values = [edge.rotation_deg for edge in accepted_edges]
    displacement_values = [edge.median_normalized_displacement for edge in accepted_edges]

    median_parallax = float(np.median(parallax_values)) if parallax_values else 0.0
    median_rotation = float(np.median(rotation_values)) if rotation_values else 0.0
    median_displacement = float(np.median(displacement_values)) if displacement_values else 0.0

    if accepted_edges:
        pure_rotation_fraction = float(
            np.mean(
                [
                    edge.rotation_deg >= params.pure_rotation_deg_threshold
                    and edge.parallax_proxy < params.pure_translation_displacement_threshold
                    for edge in accepted_edges
                ]
            )
        )
        pure_translation_fraction = float(
            np.mean(
                [
                    edge.parallax_proxy < params.pure_translation_displacement_threshold
                    and edge.rotation_deg < params.pure_rotation_deg_threshold
                    for edge in accepted_edges
                ]
            )
        )
        homography_fraction = float(np.mean([edge.homography_dominant for edge in accepted_edges]))
        ambiguous_fraction = float(np.mean([edge.ambiguous_texture for edge in accepted_edges]))
    else:
        pure_rotation_fraction = 1.0
        pure_translation_fraction = 1.0
        homography_fraction = 0.0
        ambiguous_fraction = 0.0

    failure_reasons: list[str] = []
    if len(accepted_scan) < thresholds.min_accepted_scan_frames:
        failure_reasons.append("weak_footage")
    if len(accepted_edges) < thresholds.min_accepted_edges:
        failure_reasons.append("disconnected_graph")
    elif (
        len(components) > 1
        or largest_fraction < thresholds.min_graph_component_fraction
        or candidate_coverage_fraction < thresholds.min_graph_component_fraction
    ):
        failure_reasons.append("disconnected_graph")
    if median_parallax < thresholds.min_median_parallax:
        failure_reasons.append("insufficient_parallax")
    if pure_rotation_fraction > thresholds.max_pure_rotation_fraction:
        failure_reasons.append("pure_rotation")
    if pure_translation_fraction > thresholds.max_pure_translation_fraction:
        failure_reasons.append("pure_translation")
    if ambiguous_fraction > 0.6 and len(accepted_edges) < thresholds.min_accepted_edges * 2:
        failure_reasons.append("ambiguous_texture_dominant")

    for reason in failure_reasons:
        if reason not in HEALTH_FAILURE_REASONS:
            raise ValueError(f"unknown health failure reason: {reason}")

    return HealthReport(
        passed=not failure_reasons,
        failure_reasons=tuple(failure_reasons),
        accepted_scan_frames=len(accepted_scan),
        accepted_edges=len(accepted_edges),
        graph_components=len(components),
        largest_component_fraction=largest_fraction,
        median_parallax=median_parallax,
        median_rotation_deg=median_rotation,
        median_displacement=median_displacement,
        pure_rotation_fraction=pure_rotation_fraction,
        pure_translation_fraction=pure_translation_fraction,
        homography_dominant_fraction=homography_fraction,
        ambiguous_texture_fraction=ambiguous_fraction,
    )


def assert_calibration_footage_health(report: HealthReport) -> None:
    if report.passed:
        return
    reasons = ", ".join(report.failure_reasons)
    raise RuntimeError(f"calibration footage failed health checks: {reasons}")
