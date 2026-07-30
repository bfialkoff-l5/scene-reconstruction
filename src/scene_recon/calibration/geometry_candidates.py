from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from scene_recon.calibration.pair_geometry import PairEdge
from scene_recon.calibration.scan import FrameMetrics

GEOMETRY_CANDIDATE_VERSION = "1.1.0"


@dataclass(frozen=True)
class GeometryCandidateParams:
    """Deterministic temporally stratified geometry candidate pool."""

    target_candidates: int = 500
    min_candidates: int = 400
    max_candidates: int = 600
    hard_cap_candidates: int = 800
    temporal_bins: int = 50
    min_graph_component_fraction: float = 0.85
    expansion_batch_size: int = 50
    bin_bridges_per_adjacent_bin: int = 2
    candidate_version: str = GEOMETRY_CANDIDATE_VERSION

    def effective_target(self, accepted_count: int) -> int:
        if accepted_count <= self.min_candidates:
            return accepted_count
        return int(
            min(
                self.max_candidates,
                max(self.min_candidates, min(self.target_candidates, accepted_count)),
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeometryCandidateParams:
        return cls(
            target_candidates=int(data.get("target_candidates", cls.target_candidates)),
            min_candidates=int(data.get("min_candidates", cls.min_candidates)),
            max_candidates=int(data.get("max_candidates", cls.max_candidates)),
            hard_cap_candidates=int(data.get("hard_cap_candidates", cls.hard_cap_candidates)),
            temporal_bins=int(data.get("temporal_bins", cls.temporal_bins)),
            min_graph_component_fraction=float(
                data.get("min_graph_component_fraction", cls.min_graph_component_fraction)
            ),
            expansion_batch_size=int(data.get("expansion_batch_size", cls.expansion_batch_size)),
            bin_bridges_per_adjacent_bin=int(
                data.get("bin_bridges_per_adjacent_bin", cls.bin_bridges_per_adjacent_bin)
            ),
            candidate_version=str(data.get("candidate_version", cls.candidate_version)),
        )


def candidate_rank_score(frame: FrameMetrics) -> float:
    return (
        frame.quality_score
        + 0.15 * frame.occupancy.edge_occupancy_frac()
        + 0.15 * frame.occupancy.corner_occupancy_frac()
    )


def _temporal_bin_index(
    time_s: float,
    time_min: float,
    time_max: float,
    bins: int,
) -> int:
    if time_max <= time_min:
        return 0
    normalized = (time_s - time_min) / (time_max - time_min)
    return int(min(bins - 1, max(0, int(normalized * bins))))


def select_initial_geometry_candidates(
    accepted_frames: Sequence[FrameMetrics],
    *,
    params: GeometryCandidateParams,
) -> tuple[int, ...]:
    """Pick a temporally stratified pool ranked by quality and occupancy within bins."""
    if not accepted_frames:
        return tuple()

    frames = sorted(accepted_frames, key=lambda frame: frame.time_s)
    target = params.effective_target(len(frames))
    if target >= len(frames):
        return tuple(frame.frame_number for frame in frames)

    time_min, time_max = frames[0].time_s, frames[-1].time_s
    bins: dict[int, list[FrameMetrics]] = defaultdict(list)
    for frame in frames:
        bin_idx = _temporal_bin_index(frame.time_s, time_min, time_max, params.temporal_bins)
        bins[bin_idx].append(frame)

    for bin_frames in bins.values():
        bin_frames.sort(key=lambda frame: (-candidate_rank_score(frame), frame.frame_number))

    selected: list[int] = []
    per_bin = max(1, target // params.temporal_bins)
    for bin_idx in sorted(bins):
        for frame in bins[bin_idx][:per_bin]:
            if frame.frame_number not in selected:
                selected.append(frame.frame_number)

    ranked = sorted(frames, key=lambda frame: (-candidate_rank_score(frame), frame.frame_number))
    for frame in ranked:
        if len(selected) >= target:
            break
        if frame.frame_number not in selected:
            selected.append(frame.frame_number)

    return tuple(sorted(selected))


def group_frames_by_temporal_bin(
    frames: Sequence[FrameMetrics],
    *,
    params: GeometryCandidateParams,
) -> dict[int, list[FrameMetrics]]:
    """Group frames into temporal bins, each sorted by candidate rank."""
    if not frames:
        return {}
    sorted_frames = sorted(frames, key=lambda frame: frame.time_s)
    time_min, time_max = sorted_frames[0].time_s, sorted_frames[-1].time_s
    bins: dict[int, list[FrameMetrics]] = defaultdict(list)
    for frame in sorted_frames:
        bin_idx = _temporal_bin_index(frame.time_s, time_min, time_max, params.temporal_bins)
        bins[bin_idx].append(frame)
    for bin_frames in bins.values():
        bin_frames.sort(key=lambda frame: (-candidate_rank_score(frame), frame.frame_number))
    return dict(bins)


def iter_bin_bridge_pair_candidates(
    frames: Sequence[FrameMetrics],
    *,
    params: GeometryCandidateParams,
) -> Iterator[tuple[int, int]]:
    """Yield cross-bin pairs between consecutive temporal bins for long-range connectivity."""
    bins = group_frames_by_temporal_bin(frames, params=params)
    sorted_bin_indices = sorted(bins)
    bridges = params.bin_bridges_per_adjacent_bin
    for left_idx, right_idx in zip(sorted_bin_indices, sorted_bin_indices[1:]):
        left_frames = bins[left_idx][:bridges]
        right_frames = bins[right_idx][:bridges]
        for left_frame in left_frames:
            for right_frame in right_frames:
                pair = (
                    min(left_frame.frame_number, right_frame.frame_number),
                    max(left_frame.frame_number, right_frame.frame_number),
                )
                yield pair


def graph_largest_component_fraction(
    frame_numbers: set[int],
    edges: Sequence[PairEdge],
) -> float:
    from scene_recon.calibration.health import _active_accepted_nodes, _connected_components

    active_nodes = _active_accepted_nodes(tuple(edges))
    if not active_nodes:
        return 0.0
    components = _connected_components(active_nodes, tuple(edges))
    largest = max((len(component) for component in components), default=0)
    return largest / len(active_nodes)


def _frames_by_number(accepted_frames: Sequence[FrameMetrics]) -> dict[int, FrameMetrics]:
    return {frame.frame_number: frame for frame in accepted_frames}


@dataclass(frozen=True)
class GapExpansionPlan:
    """Frames to add for a single expansion round plus the measured gap that triggered it."""

    frames: tuple[FrameMetrics, ...]
    reason: str
    gap_midpoints_s: tuple[float, ...]
    active_component_fraction_before: float
    active_component_count_before: int
    candidate_coverage_fraction_before: float
    candidate_pool_size: int


def identify_gap_expansion_plan(
    current: tuple[int, ...],
    accepted_frames: Sequence[FrameMetrics],
    edges: Sequence[PairEdge],
    *,
    params: GeometryCandidateParams,
) -> GapExpansionPlan | None:
    """Rank frames to add only around unresolved active accepted-edge component gaps."""
    current_set = set(current)
    if len(current_set) >= params.hard_cap_candidates:
        return None

    accepted_by_number = _frames_by_number(accepted_frames)
    from scene_recon.calibration.health import _active_accepted_nodes, _connected_components

    accepted_edges = tuple(edge for edge in edges if edge.accepted)
    active_nodes = _active_accepted_nodes(accepted_edges)
    if len(active_nodes) < 2:
        return None

    components = _connected_components(active_nodes, accepted_edges)
    largest = max((len(component) for component in components), default=0)
    active_component_fraction = largest / len(active_nodes)
    candidate_coverage_fraction = largest / max(len(current_set), 1)
    if len(components) <= 1:
        return None

    gap_midpoints: list[float] = []
    components = sorted(components, key=lambda component: min(component))
    for left_component, right_component in zip(components, components[1:]):
        left_frame = accepted_by_number[min(left_component)]
        right_frame = accepted_by_number[min(right_component)]
        gap_midpoints.append((left_frame.time_s + right_frame.time_s) / 2.0)

    remaining = [
        frame for frame in accepted_frames if frame.frame_number not in current_set
    ]
    if not remaining:
        return None

    def gap_distance(frame: FrameMetrics) -> float:
        return min(abs(frame.time_s - midpoint) for midpoint in gap_midpoints)

    remaining.sort(
        key=lambda frame: (
            gap_distance(frame),
            -candidate_rank_score(frame),
            frame.frame_number,
        )
    )
    return GapExpansionPlan(
        frames=tuple(remaining[:params.expansion_batch_size]),
        reason="graph_component_gap",
        gap_midpoints_s=tuple(gap_midpoints),
        active_component_fraction_before=active_component_fraction,
        active_component_count_before=len(components),
        candidate_coverage_fraction_before=candidate_coverage_fraction,
        candidate_pool_size=len(current_set),
    )


def identify_gap_expansion_frames(
    current: tuple[int, ...],
    accepted_frames: Sequence[FrameMetrics],
    edges: Sequence[PairEdge],
    *,
    params: GeometryCandidateParams,
) -> list[FrameMetrics]:
    """Rank frames to add only around unresolved accepted-edge graph component gaps."""
    plan = identify_gap_expansion_plan(
        current,
        accepted_frames,
        edges,
        params=params,
    )
    if plan is None:
        return []
    return list(plan.frames)


def expand_geometry_candidates(
    current: tuple[int, ...],
    accepted_frames: Sequence[FrameMetrics],
    *,
    params: GeometryCandidateParams,
    edges: Sequence[PairEdge] | None = None,
) -> tuple[int, ...]:
    """Add highest-ranked frames around unresolved accepted-edge graph component gaps."""
    current_set = set(current)
    if len(current_set) >= params.hard_cap_candidates:
        return current

    if edges is not None:
        plan = identify_gap_expansion_plan(
            current,
            accepted_frames,
            edges,
            params=params,
        )
        additions = list(plan.frames) if plan is not None else []
    else:
        remaining = [
            frame for frame in accepted_frames if frame.frame_number not in current_set
        ]
        remaining.sort(key=lambda frame: (-candidate_rank_score(frame), frame.frame_number))
        additions = remaining[:params.expansion_batch_size]

    if not additions:
        return current

    expanded = sorted(current_set | {frame.frame_number for frame in additions})
    return tuple(expanded)


def select_geometry_candidates_with_expansion(
    accepted_frames: Sequence[FrameMetrics],
    edges: Sequence[PairEdge],
    *,
    params: GeometryCandidateParams,
) -> tuple[int, ...]:
    """Return candidate pool, expanding only when pair-graph connectivity is weak."""
    pool = select_initial_geometry_candidates(accepted_frames, params=params)
    if len(pool) <= 1:
        return pool

    frame_set = set(pool)
    while len(pool) < params.hard_cap_candidates:
        fraction = graph_largest_component_fraction(frame_set, edges)
        if fraction >= params.min_graph_component_fraction:
            break
        expanded = expand_geometry_candidates(pool, accepted_frames, params=params, edges=edges)
        if expanded == pool:
            break
        pool = expanded
        frame_set = set(pool)

    return pool


def candidate_policy_fingerprint(params: GeometryCandidateParams) -> str:
    import hashlib
    import json

    canonical = json.dumps(params.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
