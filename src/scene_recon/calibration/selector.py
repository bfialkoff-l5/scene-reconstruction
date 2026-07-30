from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import numpy as np

from scene_recon.calibration.health import HealthReport, HealthThresholds, assert_calibration_footage_health
from scene_recon.calibration.manifest import SelectionManifest
from scene_recon.calibration.pair_geometry import PairEdge, PairGeometryResult, selected_pair_motion_diversity
from scene_recon.calibration.scan import FrameMetrics
from scene_recon.calibration.schema import SELECTION_CSV_COLUMNS, SELECTION_REJECT_REASONS


FRAME_VARIANTS = (20, 30, 55)
VARIANT_TIER_LABELS = {20: "compact", 30: "medium", 55: "baseline"}


def _vec_norm3(x: float, y: float, z: float) -> float:
    return float((x * x + y * y + z * z) ** 0.5)


@dataclass(frozen=True)
class SelectionParams:
    frame_variants: tuple[int, ...] = FRAME_VARIANTS
    fallback_variant: int = 55
    temporal_bins: int = 12
    parallax_bins: int = 6
    rotvec_bins: int = 6
    transdir_bins: int = 6
    radial_bins: int = 4
    min_edge_occupancy_frac: float = 0.10
    min_corner_occupancy_frac: float = 0.12
    min_pair_degree: int = 1
    near_duplicate_parallax: float = 0.001
    min_seed_parallax: float = 0.0025
    min_seed_pair_weight: float = 0.35
    max_bridge_frames: int = 20
    selection_version: str = "3.0.0"

    @property
    def max_frames(self) -> int:
        return max(self.frame_variants) if self.frame_variants else self.fallback_variant

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["frame_variants"] = list(self.frame_variants)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionParams:
        variants = data.get("frame_variants", cls.frame_variants)
        return cls(
            frame_variants=tuple(int(item) for item in variants),
            fallback_variant=int(data.get("fallback_variant", cls.fallback_variant)),
            temporal_bins=int(data.get("temporal_bins", cls.temporal_bins)),
            parallax_bins=int(data.get("parallax_bins", cls.parallax_bins)),
            rotvec_bins=int(data.get("rotvec_bins", cls.rotvec_bins)),
            transdir_bins=int(data.get("transdir_bins", cls.transdir_bins)),
            radial_bins=int(data.get("radial_bins", cls.radial_bins)),
            min_edge_occupancy_frac=float(
                data.get("min_edge_occupancy_frac", cls.min_edge_occupancy_frac)
            ),
            min_corner_occupancy_frac=float(
                data.get("min_corner_occupancy_frac", cls.min_corner_occupancy_frac)
            ),
            min_pair_degree=int(data.get("min_pair_degree", cls.min_pair_degree)),
            near_duplicate_parallax=float(
                data.get("near_duplicate_parallax", cls.near_duplicate_parallax)
            ),
            min_seed_parallax=float(data.get("min_seed_parallax", cls.min_seed_parallax)),
            min_seed_pair_weight=float(
                data.get("min_seed_pair_weight", cls.min_seed_pair_weight)
            ),
            max_bridge_frames=int(data.get("max_bridge_frames", cls.max_bridge_frames)),
            selection_version=str(data.get("selection_version", cls.selection_version)),
        )


@dataclass(frozen=True)
class SelectionRow:
    frame_number: int
    time_s: float
    selected: bool
    bridge: bool
    selection_order: int
    reject_reason: str

    def to_row(self) -> dict[str, str | int]:
        return {
            "frame_number": int(self.frame_number),
            "time_s": f"{self.time_s:.6f}",
            "selected": "true" if self.selected else "false",
            "bridge": "true" if self.bridge else "false",
            "selection_order": int(self.selection_order) if self.selected else -1,
            "reject_reason": self.reject_reason,
        }


@dataclass(frozen=True)
class VariantCandidateHealth:
    variant: int
    tier: str
    passed: bool
    selected_count: int
    graph_connected: bool
    near_duplicate_fraction: float
    median_parallax: float
    rotation_axis_diversity_deg: float
    translation_direction_diversity_deg: float
    boundary_coverage: float
    median_temporal_gap_s: float
    fraction_temporal_gaps_under_0_2s: float


def _temporal_gap_metrics(
    ordered_subset: list[int],
    frame_times: dict[int, float],
) -> tuple[float, float]:
    if len(ordered_subset) < 2:
        return 0.0, 0.0
    times = sorted(
        frame_times[frame_number]
        for frame_number in ordered_subset
        if frame_number in frame_times
    )
    if len(times) < 2:
        return 0.0, 0.0
    gaps = [abs(times[index] - times[index - 1]) for index in range(1, len(times))]
    median_gap = float(np.median(gaps))
    fraction_under = float(sum(1 for gap in gaps if gap < 0.2) / len(gaps))
    return median_gap, fraction_under


@dataclass(frozen=True)
class SelectionResult:
    rows: tuple[SelectionRow, ...]
    selected_frames: tuple[int, ...]
    bridge_frames: tuple[int, ...]
    selection_order: tuple[int, ...]
    baseline_order: tuple[int, ...]
    selected_variant: int
    selection_tier: str
    variant_candidates: tuple[VariantCandidateHealth, ...]
    manifest: SelectionManifest
    health: HealthReport


def _accepted_adjacency(edges: tuple[PairEdge, ...]) -> dict[int, set[int]]:
    graph: dict[int, set[int]] = defaultdict(set)
    for edge in edges:
        if not edge.accepted:
            continue
        graph[edge.frame_a].add(edge.frame_b)
        graph[edge.frame_b].add(edge.frame_a)
    return graph


def _edge_lookup(edges: tuple[PairEdge, ...]) -> dict[tuple[int, int], PairEdge]:
    lookup: dict[tuple[int, int], PairEdge] = {}
    for edge in edges:
        key = (min(edge.frame_a, edge.frame_b), max(edge.frame_a, edge.frame_b))
        lookup[key] = edge
    return lookup


def _frame_edge_stats(
    edges: tuple[PairEdge, ...],
) -> dict[int, dict[str, float]]:
    stats: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {
            "rotation": [],
            "parallax": [],
            "rotvec_x": [],
            "rotvec_y": [],
            "rotvec_z": [],
            "trans_x": [],
            "trans_y": [],
            "trans_z": [],
            "edge_cov": [],
            "corner_cov": [],
            "radial_cov": [],
            "weight": [],
            "confidence": [],
        }
    )
    for edge in edges:
        if not edge.accepted:
            continue
        confidence = edge.approx_motion_confidence
        for frame in (edge.frame_a, edge.frame_b):
            stats[frame]["rotation"].append(edge.rotation_deg * confidence)
            stats[frame]["parallax"].append(edge.parallax_proxy)
            stats[frame]["rotvec_x"].append(edge.approx_rotvec_x * confidence)
            stats[frame]["rotvec_y"].append(edge.approx_rotvec_y * confidence)
            stats[frame]["rotvec_z"].append(edge.approx_rotvec_z * confidence)
            stats[frame]["trans_x"].append(edge.approx_trans_dir_x * confidence)
            stats[frame]["trans_y"].append(edge.approx_trans_dir_y * confidence)
            stats[frame]["trans_z"].append(edge.approx_trans_dir_z * confidence)
            stats[frame]["edge_cov"].append(edge.inlier_edge_coverage_frac)
            stats[frame]["corner_cov"].append(edge.inlier_corner_coverage_frac)
            stats[frame]["radial_cov"].append(edge.inlier_radial_coverage_frac)
            stats[frame]["weight"].append(edge.pair_weight)
            stats[frame]["confidence"].append(confidence)
    graph = _accepted_adjacency(edges)
    aggregated: dict[int, dict[str, float]] = {}
    for frame, values in stats.items():
        aggregated[frame] = {
            "rotation": float(np.median(values["rotation"])) if values["rotation"] else 0.0,
            "parallax": float(np.median(values["parallax"])) if values["parallax"] else 0.0,
            "rotvec_x": float(np.median(values["rotvec_x"])) if values["rotvec_x"] else 0.0,
            "rotvec_y": float(np.median(values["rotvec_y"])) if values["rotvec_y"] else 0.0,
            "rotvec_z": float(np.median(values["rotvec_z"])) if values["rotvec_z"] else 0.0,
            "trans_x": float(np.median(values["trans_x"])) if values["trans_x"] else 0.0,
            "trans_y": float(np.median(values["trans_y"])) if values["trans_y"] else 0.0,
            "trans_z": float(np.median(values["trans_z"])) if values["trans_z"] else 0.0,
            "edge_cov": float(np.median(values["edge_cov"])) if values["edge_cov"] else 0.0,
            "corner_cov": float(np.median(values["corner_cov"])) if values["corner_cov"] else 0.0,
            "radial_cov": float(np.median(values["radial_cov"])) if values["radial_cov"] else 0.0,
            "weight": float(np.mean(values["weight"])) if values["weight"] else 0.0,
            "confidence": float(np.mean(values["confidence"])) if values["confidence"] else 0.0,
            "degree": float(len(graph.get(frame, ()))),
        }
    return aggregated


def _bin_index(value: float, minimum: float, maximum: float, bins: int) -> int:
    if maximum <= minimum:
        return 0
    normalized = (value - minimum) / (maximum - minimum)
    return int(min(bins - 1, max(0, np.floor(normalized * bins))))


def _seed_edge(edges: tuple[PairEdge, ...], *, params: SelectionParams) -> PairEdge | None:
    candidates = [
        edge
        for edge in edges
        if edge.accepted
        and not edge.near_duplicate
        and not edge.motion_degenerate
        and edge.parallax_proxy >= params.min_seed_parallax
        and edge.pair_weight >= params.min_seed_pair_weight
    ]
    if not candidates:
        candidates = [edge for edge in edges if edge.accepted and not edge.near_duplicate]
    if not candidates:
        candidates = [edge for edge in edges if edge.accepted]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda edge: (
            edge.parallax_proxy * edge.approx_motion_confidence,
            edge.pair_weight,
            edge.symmetric_match_count,
            -edge.frame_a,
            -edge.frame_b,
        ),
    )


def _is_near_duplicate_to_set(
    frame: int,
    selected: set[int],
    edge_lookup: dict[tuple[int, int], PairEdge],
    *,
    params: SelectionParams,
) -> bool:
    for other in selected:
        key = (min(frame, other), max(frame, other))
        edge = edge_lookup.get(key)
        if edge is None:
            continue
        if edge.near_duplicate or edge.parallax_proxy < params.near_duplicate_parallax:
            return True
    return False


def _marginal_gain(
    frame: FrameMetrics,
    edge_stats: dict[str, float],
    *,
    params: SelectionParams,
    temporal_bins: set[int],
    parallax_bins: set[int],
    rotvec_bins: set[int],
    transdir_bins: set[int],
    radial_bins: set[int],
    time_min: float,
    time_max: float,
    parallax_min: float,
    parallax_max: float,
    rotvec_min: float,
    rotvec_max: float,
    trans_min: float,
    trans_max: float,
) -> float:
    temporal_bin = _bin_index(frame.time_s, time_min, time_max, params.temporal_bins)
    parallax_bin = _bin_index(
        edge_stats.get("parallax", 0.0),
        parallax_min,
        parallax_max,
        params.parallax_bins,
    )
    rotvec_mag = _vec_norm3(
        edge_stats.get("rotvec_x", 0.0),
        edge_stats.get("rotvec_y", 0.0),
        edge_stats.get("rotvec_z", 0.0),
    )
    trans_mag = _vec_norm3(
        edge_stats.get("trans_x", 0.0),
        edge_stats.get("trans_y", 0.0),
        edge_stats.get("trans_z", 0.0),
    )
    rotvec_bin = _bin_index(rotvec_mag, rotvec_min, rotvec_max, params.rotvec_bins)
    trans_bin = _bin_index(trans_mag, trans_min, trans_max, params.transdir_bins)
    radial_bin = _bin_index(
        edge_stats.get("radial_cov", 0.0),
        0.0,
        1.0,
        params.radial_bins,
    )

    gain = 0.0
    gain += 0.22 * int(temporal_bin not in temporal_bins)
    gain += 0.18 * int(parallax_bin not in parallax_bins)
    gain += 0.14 * int(rotvec_bin not in rotvec_bins)
    gain += 0.14 * int(trans_bin not in transdir_bins)
    gain += 0.10 * int(radial_bin not in radial_bins)
    gain += 0.10 * frame.quality_score
    gain += 0.06 * min(edge_stats.get("degree", 0.0), 6.0) / 6.0
    gain += 0.04 * min(edge_stats.get("parallax", 0.0) / 0.02, 1.0)
    gain += 0.02 * edge_stats.get("edge_cov", 0.0)
    gain += 0.02 * edge_stats.get("corner_cov", 0.0)
    gain += 0.02 * edge_stats.get("confidence", 0.0)
    return gain


def _greedy_connected_ranking(
    eligible: list[FrameMetrics],
    edges: tuple[PairEdge, ...],
    edge_stats: dict[int, dict[str, float]],
    graph: dict[int, set[int]],
    edge_lookup: dict[tuple[int, int], PairEdge],
    *,
    params: SelectionParams,
    max_frames: int,
) -> tuple[list[int], set[int]]:
    seed = _seed_edge(edges, params=params)
    if seed is None:
        ranked = sorted(
            eligible,
            key=lambda frame: (
                -frame.quality_score,
                frame.frame_number,
            ),
        )
        return [frame.frame_number for frame in ranked[:max_frames]], set()

    selected_order: list[int] = []
    selected: set[int] = set()
    bridge_frames: set[int] = set()

    for frame_number in (seed.frame_a, seed.frame_b):
        if frame_number not in selected:
            selected.add(frame_number)
            selected_order.append(frame_number)

    time_values = [frame.time_s for frame in eligible]
    parallax_values = [edge_stats.get(frame.frame_number, {}).get("parallax", 0.0) for frame in eligible]
    rotvec_values = [
        _vec_norm3(
            edge_stats.get(frame.frame_number, {}).get("rotvec_x", 0.0),
            edge_stats.get(frame.frame_number, {}).get("rotvec_y", 0.0),
            edge_stats.get(frame.frame_number, {}).get("rotvec_z", 0.0),
        )
        for frame in eligible
    ]
    trans_values = [
        _vec_norm3(
            edge_stats.get(frame.frame_number, {}).get("trans_x", 0.0),
            edge_stats.get(frame.frame_number, {}).get("trans_y", 0.0),
            edge_stats.get(frame.frame_number, {}).get("trans_z", 0.0),
        )
        for frame in eligible
    ]
    time_min, time_max = min(time_values), max(time_values)
    parallax_min, parallax_max = min(parallax_values), max(parallax_values)
    rotvec_min, rotvec_max = min(rotvec_values), max(rotvec_values)
    trans_min, trans_max = min(trans_values), max(trans_values)

    temporal_bins: set[int] = set()
    parallax_bins: set[int] = set()
    rotvec_bins: set[int] = set()
    transdir_bins: set[int] = set()
    radial_bins: set[int] = set()
    eligible_by_number = {frame.frame_number: frame for frame in eligible}

    def _register_bins(frame_number: int) -> None:
        frame = eligible_by_number[frame_number]
        stats = edge_stats.get(frame_number, {})
        temporal_bins.add(_bin_index(frame.time_s, time_min, time_max, params.temporal_bins))
        parallax_bins.add(
            _bin_index(stats.get("parallax", 0.0), parallax_min, parallax_max, params.parallax_bins)
        )
        rotvec_mag = _vec_norm3(
            stats.get("rotvec_x", 0.0),
            stats.get("rotvec_y", 0.0),
            stats.get("rotvec_z", 0.0),
        )
        trans_mag = _vec_norm3(
            stats.get("trans_x", 0.0),
            stats.get("trans_y", 0.0),
            stats.get("trans_z", 0.0),
        )
        rotvec_bins.add(_bin_index(rotvec_mag, rotvec_min, rotvec_max, params.rotvec_bins))
        transdir_bins.add(_bin_index(trans_mag, trans_min, trans_max, params.transdir_bins))
        radial_bins.add(_bin_index(stats.get("radial_cov", 0.0), 0.0, 1.0, params.radial_bins))

    for frame_number in selected_order:
        _register_bins(frame_number)

    while len(selected_order) < max_frames:
        frontier: set[int] = set()
        for frame_number in selected:
            frontier.update(neighbor for neighbor in graph.get(frame_number, ()) if neighbor not in selected)
        if not frontier:
            break

        best_frame: int | None = None
        best_gain = float("-inf")
        best_is_bridge = False
        for frame_number in sorted(frontier):
            frame = eligible_by_number.get(frame_number)
            if frame is None:
                continue
            near_dup = _is_near_duplicate_to_set(
                frame_number,
                selected,
                edge_lookup,
                params=params,
            )
            if near_dup:
                continue
            gain = _marginal_gain(
                frame,
                edge_stats.get(frame_number, {}),
                params=params,
                temporal_bins=temporal_bins,
                parallax_bins=parallax_bins,
                rotvec_bins=rotvec_bins,
                transdir_bins=transdir_bins,
                radial_bins=radial_bins,
                time_min=time_min,
                time_max=time_max,
                parallax_min=parallax_min,
                parallax_max=parallax_max,
                rotvec_min=rotvec_min,
                rotvec_max=rotvec_max,
                trans_min=trans_min,
                trans_max=trans_max,
            )
            if gain > best_gain or (gain == best_gain and (best_frame is None or frame_number < best_frame)):
                best_gain = gain
                best_frame = frame_number
                best_is_bridge = False

        if best_frame is None:
            for frame_number in sorted(frontier):
                frame = eligible_by_number.get(frame_number)
                if frame is None:
                    continue
                gain = _marginal_gain(
                    frame,
                    edge_stats.get(frame_number, {}),
                    params=params,
                    temporal_bins=temporal_bins,
                    parallax_bins=parallax_bins,
                    rotvec_bins=rotvec_bins,
                    transdir_bins=transdir_bins,
                    radial_bins=radial_bins,
                    time_min=time_min,
                    time_max=time_max,
                    parallax_min=parallax_min,
                    parallax_max=parallax_max,
                    rotvec_min=rotvec_min,
                    rotvec_max=rotvec_max,
                    trans_min=trans_min,
                    trans_max=trans_max,
                )
                if gain > best_gain or (gain == best_gain and (best_frame is None or frame_number < best_frame)):
                    best_gain = gain
                    best_frame = frame_number
                    best_is_bridge = True

        if best_frame is None:
            break

        selected.add(best_frame)
        selected_order.append(best_frame)
        if best_is_bridge:
            bridge_frames.add(best_frame)
        _register_bins(best_frame)

    return selected_order, bridge_frames


def _is_connected(selected: set[int], graph: dict[int, set[int]]) -> bool:
    if len(selected) <= 1:
        return bool(selected)
    start = min(selected)
    visited: set[int] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        for neighbor in graph.get(current, ()):
            if neighbor in selected and neighbor not in visited:
                stack.append(neighbor)
    return visited == selected


def _variant_health(
    ordered_frames: list[int],
    variant: int,
    edges: tuple[PairEdge, ...],
    edge_lookup: dict[tuple[int, int], PairEdge],
    graph: dict[int, set[int]],
    *,
    frame_times: dict[int, float],
    min_selected: int,
    min_median_parallax: float,
    min_boundary_coverage: float,
    max_near_duplicate_fraction: float,
) -> VariantCandidateHealth:
    tier = VARIANT_TIER_LABELS.get(variant, f"n{variant}")
    subset = ordered_frames[:variant]
    selected_set = set(subset)
    median_temporal_gap_s, fraction_temporal_gaps_under_0_2s = _temporal_gap_metrics(
        subset,
        frame_times,
    )
    if len(subset) < min(min_selected, variant):
        return VariantCandidateHealth(
            variant=variant,
            tier=tier,
            passed=False,
            selected_count=len(subset),
            graph_connected=False,
            near_duplicate_fraction=1.0,
            median_parallax=0.0,
            rotation_axis_diversity_deg=0.0,
            translation_direction_diversity_deg=0.0,
            boundary_coverage=0.0,
            median_temporal_gap_s=median_temporal_gap_s,
            fraction_temporal_gaps_under_0_2s=fraction_temporal_gaps_under_0_2s,
        )

    parallax_values = []
    boundary_values = []
    near_dup_pairs = 0
    pair_count = 0
    for index, frame_a in enumerate(subset):
        for frame_b in subset[index + 1 :]:
            key = (min(frame_a, frame_b), max(frame_a, frame_b))
            edge = edge_lookup.get(key)
            if edge is None or not edge.accepted:
                continue
            pair_count += 1
            parallax_values.append(edge.parallax_proxy)
            boundary_values.append(
                0.5 * edge.inlier_edge_coverage_frac + 0.5 * edge.inlier_radial_coverage_frac
            )
            if edge.near_duplicate:
                near_dup_pairs += 1

    median_parallax = float(np.median(parallax_values)) if parallax_values else 0.0
    motion_metrics = selected_pair_motion_diversity(edges, selected_set)
    boundary_coverage = float(np.median(boundary_values)) if boundary_values else 0.0
    near_duplicate_fraction = near_dup_pairs / max(pair_count, 1)
    connected = _is_connected(selected_set, graph)
    passed = (
        connected
        and len(subset) >= min_selected
        and median_parallax >= min_median_parallax
        and boundary_coverage >= min_boundary_coverage
        and near_duplicate_fraction <= max_near_duplicate_fraction
    )
    return VariantCandidateHealth(
        variant=variant,
        tier=tier,
        passed=passed,
        selected_count=len(subset),
        graph_connected=connected,
        near_duplicate_fraction=near_duplicate_fraction,
        median_parallax=median_parallax,
        rotation_axis_diversity_deg=motion_metrics.rotation_axis_diversity_deg,
        translation_direction_diversity_deg=motion_metrics.translation_direction_diversity_deg,
        boundary_coverage=boundary_coverage,
        median_temporal_gap_s=median_temporal_gap_s,
        fraction_temporal_gaps_under_0_2s=fraction_temporal_gaps_under_0_2s,
    )


def _pick_variant(
    ordered_frames: list[int],
    edges: tuple[PairEdge, ...],
    edge_lookup: dict[tuple[int, int], PairEdge],
    graph: dict[int, set[int]],
    *,
    params: SelectionParams,
    min_selected: int,
    min_median_parallax: float,
    frame_times: dict[int, float],
) -> tuple[int, str, tuple[VariantCandidateHealth, ...]]:
    candidates: list[VariantCandidateHealth] = []
    for variant in sorted(params.frame_variants):
        candidates.append(
            _variant_health(
                ordered_frames,
                variant,
                edges,
                edge_lookup,
                graph,
                frame_times=frame_times,
                min_selected=min(min_selected, variant),
                min_median_parallax=min_median_parallax,
                min_boundary_coverage=0.08,
                max_near_duplicate_fraction=0.20,
            )
        )

    passing = [candidate for candidate in candidates if candidate.passed]
    if passing:
        chosen = min(passing, key=lambda candidate: candidate.variant)
        return chosen.variant, chosen.tier, tuple(candidates)

    fallback = params.fallback_variant
    fallback_tier = VARIANT_TIER_LABELS.get(fallback, "fallback")
    if not any(candidate.variant == fallback for candidate in candidates):
        candidates.append(
            _variant_health(
                ordered_frames,
                fallback,
                edges,
                edge_lookup,
                graph,
                frame_times=frame_times,
                min_selected=min(min_selected, fallback),
                min_median_parallax=min_median_parallax,
                min_boundary_coverage=0.05,
                max_near_duplicate_fraction=0.35,
            )
        )
    return fallback, fallback_tier, tuple(candidates)


def select_keyframes(
    scan_frames: tuple[FrameMetrics, ...],
    pair_result: PairGeometryResult,
    *,
    params: SelectionParams | None = None,
    health_thresholds: HealthThresholds | None = None,
    selected_at: datetime | None = None,
    enforce_health: bool = True,
    variant_min_selected: int | None = None,
) -> SelectionResult:
    params = params or SelectionParams()
    health_thresholds = health_thresholds or HealthThresholds()
    from scene_recon.calibration.health import assess_pair_geometry_health

    health = assess_pair_geometry_health(
        scan_frames,
        pair_result,
        params=pair_result.params,
        thresholds=health_thresholds,
    )
    if enforce_health:
        assert_calibration_footage_health(health)

    accepted_frames = [frame for frame in scan_frames if frame.accepted]
    edge_stats = _frame_edge_stats(pair_result.edges)
    graph = _accepted_adjacency(pair_result.edges)
    edge_lookup = _edge_lookup(pair_result.edges)

    eligible = [
        frame
        for frame in accepted_frames
        if frame.occupancy.edge_occupancy_frac() >= params.min_edge_occupancy_frac
        and frame.occupancy.corner_occupancy_frac() >= params.min_corner_occupancy_frac
        and edge_stats.get(frame.frame_number, {}).get("degree", 0.0) >= params.min_pair_degree
    ]
    if not eligible:
        eligible = list(accepted_frames)
    if not eligible:
        raise RuntimeError("insufficient_selection: no accepted frames available")

    ordered_frames, bridge_frames = _greedy_connected_ranking(
        eligible,
        pair_result.edges,
        edge_stats,
        graph,
        edge_lookup,
        params=params,
        max_frames=params.max_frames,
    )
    min_selected = variant_min_selected or health_thresholds.min_selected_frames
    frame_times = {frame.frame_number: frame.time_s for frame in scan_frames}
    selected_variant, selection_tier, variant_candidates = _pick_variant(
        ordered_frames,
        pair_result.edges,
        edge_lookup,
        graph,
        params=params,
        min_selected=min_selected,
        min_median_parallax=health_thresholds.min_median_parallax,
        frame_times=frame_times,
    )
    baseline_order = tuple(ordered_frames)
    selected_set = set(ordered_frames[:selected_variant])
    bridge_frames = {frame for frame in bridge_frames if frame in selected_set}
    selection_order = tuple(ordered_frames[:selected_variant])

    rows: list[SelectionRow] = []
    order_lookup = {frame: index + 1 for index, frame in enumerate(selection_order)}
    for frame in scan_frames:
        if frame.frame_number in selected_set:
            rows.append(
                SelectionRow(
                    frame_number=frame.frame_number,
                    time_s=frame.time_s,
                    selected=True,
                    bridge=frame.frame_number in bridge_frames,
                    selection_order=order_lookup[frame.frame_number],
                    reject_reason="",
                )
            )
        else:
            reason = "not_selected"
            if not frame.accepted:
                reason = frame.reject_reason
            elif frame.occupancy.edge_occupancy_frac() < params.min_edge_occupancy_frac:
                reason = "poor_edge_coverage"
            elif frame.occupancy.corner_occupancy_frac() < params.min_corner_occupancy_frac:
                reason = "poor_corner_coverage"
            elif edge_stats.get(frame.frame_number, {}).get("degree", 0.0) < params.min_pair_degree:
                reason = "disconnected_candidate"
            elif frame.quality_score < 0.2:
                reason = "low_quality"
            rows.append(
                SelectionRow(
                    frame_number=frame.frame_number,
                    time_s=frame.time_s,
                    selected=False,
                    bridge=False,
                    selection_order=-1,
                    reject_reason=reason,
                )
            )

    if len(selected_set) < health_thresholds.min_selected_frames and len(eligible) >= health_thresholds.min_selected_frames:
        health = HealthReport(
            passed=False,
            failure_reasons=health.failure_reasons + ("insufficient_selection",),
            accepted_scan_frames=health.accepted_scan_frames,
            accepted_edges=health.accepted_edges,
            graph_components=health.graph_components,
            largest_component_fraction=health.largest_component_fraction,
            median_parallax=health.median_parallax,
            median_rotation_deg=health.median_rotation_deg,
            median_displacement=health.median_displacement,
            pure_rotation_fraction=health.pure_rotation_fraction,
            pure_translation_fraction=health.pure_translation_fraction,
            homography_dominant_fraction=health.homography_dominant_fraction,
            ambiguous_texture_fraction=health.ambiguous_texture_fraction,
        )
        if enforce_health:
            assert_calibration_footage_health(health)

    manifest = SelectionManifest(
        version=SelectionManifest.current_version(),
        selected_count=len(selected_set),
        candidate_count=len(accepted_frames),
        selected_at=selected_at or datetime.now(timezone.utc),
        parameters={
            **params.to_dict(),
            "selected_variant": selected_variant,
            "selection_tier": selection_tier,
            "variant_candidates": [asdict(candidate) for candidate in variant_candidates],
        },
    )
    return SelectionResult(
        rows=tuple(rows),
        selected_frames=selection_order,
        bridge_frames=tuple(sorted(bridge_frames)),
        selection_order=selection_order,
        baseline_order=baseline_order,
        selected_variant=selected_variant,
        selection_tier=selection_tier,
        variant_candidates=variant_candidates,
        manifest=manifest,
        health=health,
    )


def write_selection_csv(path: Path, rows: Iterable[SelectionRow]) -> None:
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
        writer = csv.DictWriter(handle, fieldnames=SELECTION_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_row())
        temp_path = handle.name
    os.replace(temp_path, path)


def read_selection_csv(path: Path) -> list[SelectionRow]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"selection.csv missing header: {path}")
        if tuple(reader.fieldnames) != SELECTION_CSV_COLUMNS:
            raise ValueError(
                f"selection.csv columns mismatch in {path}: "
                f"expected {SELECTION_CSV_COLUMNS}, got {tuple(reader.fieldnames)}"
            )
        rows: list[SelectionRow] = []
        for row in reader:
            reason = row["reject_reason"]
            if reason and reason not in SELECTION_REJECT_REASONS and reason not in {
                "low_sharpness",
                "high_motion_blur",
                "low_features",
                "poor_occupancy",
                "underexposed",
                "oversaturated",
                "decode_error",
                "truncated",
                "poor_edge_coverage",
                "poor_corner_coverage",
            }:
                raise ValueError(f"unknown selection reject reason: {reason!r}")
            rows.append(
                SelectionRow(
                    frame_number=int(row["frame_number"]),
                    time_s=float(row["time_s"]),
                    selected=row["selected"] == "true",
                    bridge=row["bridge"] == "true",
                    selection_order=int(row["selection_order"]),
                    reject_reason=reason,
                )
            )
        return rows
