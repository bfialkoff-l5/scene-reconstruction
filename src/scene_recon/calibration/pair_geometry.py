from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np
import pandas as pd

from scene_recon.calibration.fov import FovAxis, seed_intrinsics
from scene_recon.calibration.intrinsics_io import BrownIntrinsics
from scene_recon.calibration.manifest import PairGeometryManifest
from scene_recon.calibration.matching import MATCHING_ALGORITHM_VERSION, mutual_symmetric_matches
from scene_recon.calibration.scan import FrameMetrics, ScanResult, resize_for_scan
from scene_recon.calibration.schema import PAIR_EDGE_COLUMNS

PAIR_GEOMETRY_VERSION = "3.0.1"
SPATIAL_BINS = 8


@dataclass
class PairBudgetAllocation:
    """Deterministic pair-slot counts by generation category."""

    sequential: int = 0
    bin_bridge: int = 0
    temporal_offset: int = 0
    appearance: int = 0

    @property
    def total(self) -> int:
        return self.sequential + self.bin_bridge + self.temporal_offset + self.appearance

    def to_dict(self) -> dict[str, int]:
        return {
            "sequential": self.sequential,
            "bin_bridge": self.bin_bridge,
            "temporal_offset": self.temporal_offset,
            "appearance": self.appearance,
            "total": self.total,
        }


@dataclass(frozen=True)
class PairGeometryParams:
    """Deterministic pair-geometry configuration serialized into cache keys."""

    temporal_offsets_s: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    offset_tolerance_s: float = 0.2
    max_pairs_per_frame: int = 8
    max_total_pairs: int = 1800
    scan_max_side: int = 960
    orb_n_features: int = 900
    orb_fast_threshold: int = 8
    ratio_threshold: float = 0.75
    use_flann_matcher: bool = True
    matching_algorithm_version: str = MATCHING_ALGORITHM_VERSION
    preemptive_min_forward_matches: int = 8
    pair_eval_workers: int = 4
    min_spatial_bins: int = 4
    ransac_reproj_threshold: float = 3.0
    ransac_confidence: float = 0.999
    min_symmetric_matches: int = 30
    min_f_inliers: int = 20
    min_normalized_displacement: float = 0.002
    homography_dominance_ratio: float = 2.5
    near_duplicate_displacement: float = 0.001
    ambiguous_texture_inlier_ratio: float = 0.15
    planar_downweight_factor: float = 0.35
    pure_rotation_deg_threshold: float = 2.0
    pure_translation_displacement_threshold: float = 0.0015
    sequential_neighbor_pairs: int = 2
    min_bin_bridge_pair_slots: int = 250
    min_temporal_offset_pair_slots: int = 250
    max_sequential_pair_slots: int = 900
    min_appearance_pair_slots: int = 400
    appearance_enabled: bool = True
    appearance_query_descriptors_per_frame: int = 32
    appearance_top_k_per_frame: int = 5
    appearance_min_temporal_delta_s: float = 10.0
    appearance_lsh_substring_bytes: int = 4
    appearance_lsh_stride_bytes: int = 8
    appearance_min_vote_score: int = 1
    appearance_retrieval_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["temporal_offsets_s"] = list(self.temporal_offsets_s)
        return payload

    def appearance_retrieval_params(self) -> Any:
        from scene_recon.calibration.appearance_retrieval import AppearanceRetrievalParams

        return AppearanceRetrievalParams(
            enabled=self.appearance_enabled,
            query_descriptors_per_frame=self.appearance_query_descriptors_per_frame,
            top_k_per_frame=self.appearance_top_k_per_frame,
            min_temporal_delta_s=self.appearance_min_temporal_delta_s,
            lsh_substring_bytes=self.appearance_lsh_substring_bytes,
            lsh_stride_bytes=self.appearance_lsh_stride_bytes,
            min_vote_score=self.appearance_min_vote_score,
            retrieval_version=self.appearance_retrieval_version,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PairGeometryParams:
        offsets = data.get("temporal_offsets_s", cls.temporal_offsets_s)
        return cls(
            temporal_offsets_s=tuple(float(item) for item in offsets),
            offset_tolerance_s=float(data.get("offset_tolerance_s", cls.offset_tolerance_s)),
            max_pairs_per_frame=int(data.get("max_pairs_per_frame", cls.max_pairs_per_frame)),
            max_total_pairs=int(data.get("max_total_pairs", cls.max_total_pairs)),
            scan_max_side=int(data.get("scan_max_side", cls.scan_max_side)),
            orb_n_features=int(data.get("orb_n_features", cls.orb_n_features)),
            orb_fast_threshold=int(
                data.get("orb_fast_threshold", cls.orb_fast_threshold)
            ),
            ratio_threshold=float(data.get("ratio_threshold", cls.ratio_threshold)),
            use_flann_matcher=bool(data.get("use_flann_matcher", cls.use_flann_matcher)),
            matching_algorithm_version=str(
                data.get("matching_algorithm_version", cls.matching_algorithm_version)
            ),
            preemptive_min_forward_matches=int(
                data.get("preemptive_min_forward_matches", cls.preemptive_min_forward_matches)
            ),
            pair_eval_workers=int(data.get("pair_eval_workers", cls.pair_eval_workers)),
            min_spatial_bins=int(data.get("min_spatial_bins", cls.min_spatial_bins)),
            ransac_reproj_threshold=float(
                data.get("ransac_reproj_threshold", cls.ransac_reproj_threshold)
            ),
            ransac_confidence=float(data.get("ransac_confidence", cls.ransac_confidence)),
            min_symmetric_matches=int(
                data.get("min_symmetric_matches", cls.min_symmetric_matches)
            ),
            min_f_inliers=int(data.get("min_f_inliers", cls.min_f_inliers)),
            min_normalized_displacement=float(
                data.get("min_normalized_displacement", cls.min_normalized_displacement)
            ),
            homography_dominance_ratio=float(
                data.get("homography_dominance_ratio", cls.homography_dominance_ratio)
            ),
            near_duplicate_displacement=float(
                data.get("near_duplicate_displacement", cls.near_duplicate_displacement)
            ),
            ambiguous_texture_inlier_ratio=float(
                data.get(
                    "ambiguous_texture_inlier_ratio",
                    cls.ambiguous_texture_inlier_ratio,
                )
            ),
            planar_downweight_factor=float(
                data.get("planar_downweight_factor", cls.planar_downweight_factor)
            ),
            pure_rotation_deg_threshold=float(
                data.get("pure_rotation_deg_threshold", cls.pure_rotation_deg_threshold)
            ),
            pure_translation_displacement_threshold=float(
                data.get(
                    "pure_translation_displacement_threshold",
                    cls.pure_translation_displacement_threshold,
                )
            ),
            sequential_neighbor_pairs=int(
                data.get("sequential_neighbor_pairs", cls.sequential_neighbor_pairs)
            ),
            min_bin_bridge_pair_slots=int(
                data.get("min_bin_bridge_pair_slots", cls.min_bin_bridge_pair_slots)
            ),
            min_temporal_offset_pair_slots=int(
                data.get("min_temporal_offset_pair_slots", cls.min_temporal_offset_pair_slots)
            ),
            max_sequential_pair_slots=int(
                data.get("max_sequential_pair_slots", cls.max_sequential_pair_slots)
            ),
            min_appearance_pair_slots=int(
                data.get("min_appearance_pair_slots", cls.min_appearance_pair_slots)
            ),
            appearance_enabled=bool(data.get("appearance_enabled", cls.appearance_enabled)),
            appearance_query_descriptors_per_frame=int(
                data.get(
                    "appearance_query_descriptors_per_frame",
                    cls.appearance_query_descriptors_per_frame,
                )
            ),
            appearance_top_k_per_frame=int(
                data.get("appearance_top_k_per_frame", cls.appearance_top_k_per_frame)
            ),
            appearance_min_temporal_delta_s=float(
                data.get("appearance_min_temporal_delta_s", cls.appearance_min_temporal_delta_s)
            ),
            appearance_lsh_substring_bytes=int(
                data.get("appearance_lsh_substring_bytes", cls.appearance_lsh_substring_bytes)
            ),
            appearance_lsh_stride_bytes=int(
                data.get("appearance_lsh_stride_bytes", cls.appearance_lsh_stride_bytes)
            ),
            appearance_min_vote_score=int(
                data.get("appearance_min_vote_score", cls.appearance_min_vote_score)
            ),
            appearance_retrieval_version=str(
                data.get("appearance_retrieval_version", cls.appearance_retrieval_version)
            ),
        )


@dataclass(frozen=True)
class FrameFeatures:
    frame_number: int
    time_s: float
    width: int
    height: int
    keypoints: tuple[tuple[float, float], ...]
    descriptors: np.ndarray

    def __post_init__(self) -> None:
        if self.descriptors.ndim != 2:
            raise ValueError("descriptors must be a 2-D array")


@dataclass
class PairGeometryTimings:
    """Stage timings and counters for pair-geometry profiling."""

    total_wall_s: float = 0.0
    candidate_selection_s: float = 0.0
    sequential_decode_s: float = 0.0
    descriptor_extraction_s: float = 0.0
    descriptor_cache_lookup_s: float = 0.0
    pair_candidate_generation_s: float = 0.0
    pair_evaluation_wall_s: float = 0.0
    matching_cumulative_worker_s: float = 0.0
    forward_knn_cumulative_worker_s: float = 0.0
    backward_knn_cumulative_worker_s: float = 0.0
    subsample_gate_cumulative_worker_s: float = 0.0
    fundamental_ransac_cumulative_worker_s: float = 0.0
    homography_ransac_cumulative_worker_s: float = 0.0
    essential_ransac_cumulative_worker_s: float = 0.0
    selection_s: float = 0.0
    pair_count: int = 0
    unique_pairs_evaluated: int = 0
    pair_allocation_sequential: int = 0
    pair_allocation_bin_bridge: int = 0
    pair_allocation_temporal_offset: int = 0
    pair_allocation_appearance: int = 0
    appearance_index_build_s: float = 0.0
    appearance_pair_proposal_s: float = 0.0
    appearance_pairs_proposed: int = 0
    appearance_pairs_accepted: int = 0
    subsample_skipped_pairs: int = 0
    f_short_circuit_pairs: int = 0
    h_skipped_pairs: int = 0
    e_skipped_pairs: int = 0
    forward_knn_calls: int = 0
    backward_knn_calls: int = 0
    candidate_expansion_rounds: int = 0
    expansion_frames_added: int = 0
    expansion_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["timing_labels"] = {
            "total_wall_s": "host wall clock for the full pair-geometry build",
            "matching_cumulative_worker_s": "sum of per-pair worker matching times",
            "forward_knn_cumulative_worker_s": "sum of per-pair forward KNN worker times",
            "backward_knn_cumulative_worker_s": "sum of per-pair backward KNN worker times",
            "pair_evaluation_wall_s": "host wall clock spent in pair evaluation stages",
        }
        return payload


@dataclass(frozen=True)
class PairEdge:
    frame_a: int
    frame_b: int
    time_delta_s: float
    raw_match_count: int
    symmetric_match_count: int
    spatial_bins_covered: int
    f_inliers: int
    f_median_error: float
    h_inliers: int
    h_median_error: float
    median_normalized_displacement: float
    parallax_proxy: float
    rotation_deg: float
    approx_rotvec_x: float
    approx_rotvec_y: float
    approx_rotvec_z: float
    approx_trans_dir_x: float
    approx_trans_dir_y: float
    approx_trans_dir_z: float
    approx_motion_confidence: float
    inlier_edge_coverage_frac: float
    inlier_corner_coverage_frac: float
    inlier_radial_coverage_frac: float
    motion_degenerate: bool
    homography_ratio: float
    pair_weight: float
    accepted: bool
    near_duplicate: bool
    homography_dominant: bool
    ambiguous_texture: bool

    def to_row(self) -> dict[str, Any]:
        return {
            "frame_a": int(self.frame_a),
            "frame_b": int(self.frame_b),
            "time_delta_s": float(self.time_delta_s),
            "raw_match_count": int(self.raw_match_count),
            "symmetric_match_count": int(self.symmetric_match_count),
            "spatial_bins_covered": int(self.spatial_bins_covered),
            "f_inliers": int(self.f_inliers),
            "f_median_error": float(self.f_median_error),
            "h_inliers": int(self.h_inliers),
            "h_median_error": float(self.h_median_error),
            "median_normalized_displacement": float(self.median_normalized_displacement),
            "parallax_proxy": float(self.parallax_proxy),
            "rotation_deg": float(self.rotation_deg),
            "approx_rotvec_x": float(self.approx_rotvec_x),
            "approx_rotvec_y": float(self.approx_rotvec_y),
            "approx_rotvec_z": float(self.approx_rotvec_z),
            "approx_trans_dir_x": float(self.approx_trans_dir_x),
            "approx_trans_dir_y": float(self.approx_trans_dir_y),
            "approx_trans_dir_z": float(self.approx_trans_dir_z),
            "approx_motion_confidence": float(self.approx_motion_confidence),
            "inlier_edge_coverage_frac": float(self.inlier_edge_coverage_frac),
            "inlier_corner_coverage_frac": float(self.inlier_corner_coverage_frac),
            "inlier_radial_coverage_frac": float(self.inlier_radial_coverage_frac),
            "motion_degenerate": bool(self.motion_degenerate),
            "homography_ratio": float(self.homography_ratio),
            "pair_weight": float(self.pair_weight),
            "accepted": bool(self.accepted),
            "near_duplicate": bool(self.near_duplicate),
            "homography_dominant": bool(self.homography_dominant),
            "ambiguous_texture": bool(self.ambiguous_texture),
        }


MOTION_PROXY_MIN_CONFIDENCE = 0.25


def _unit_vector3(x: float, y: float, z: float) -> np.ndarray | None:
    vector = np.array([x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return None
    return vector / norm


def antipodal_angular_separation_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Antipodal angular separation between unit directions, in degrees."""
    dot = float(np.clip(abs(float(np.dot(a, b))), 0.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    cutoff = 0.5 * float(cumulative[-1])
    index = int(np.searchsorted(cumulative, cutoff, side="left"))
    index = min(index, len(sorted_values) - 1)
    return float(sorted_values[index])


def direction_diversity_deg(samples: Sequence[tuple[np.ndarray, float]]) -> float:
    """Robust direction diversity via per-direction confidence-weighted medians.

    For each qualified direction, compute the confidence-weighted median
    antipodal angle to every other direction (pair weight min(conf_i, conf_j)).
    The bank/variant diversity score is the median of those per-direction
    values, weighted by each direction's own confidence. This stays low when
    most directions agree (even with a few orthogonal outliers) and rises
    when many directions genuinely disagree.
    """
    if len(samples) < 2:
        return 0.0
    per_direction_values: list[float] = []
    per_direction_weights: list[float] = []
    for index, (direction, confidence) in enumerate(samples):
        angles: list[float] = []
        weights: list[float] = []
        for other_index, (other, other_confidence) in enumerate(samples):
            if other_index == index:
                continue
            pair_weight = min(confidence, other_confidence)
            angles.append(antipodal_angular_separation_deg(direction, other))
            weights.append(pair_weight)
        if not angles:
            continue
        per_direction_values.append(
            _weighted_median(np.asarray(angles, dtype=np.float64), np.asarray(weights, dtype=np.float64))
        )
        per_direction_weights.append(confidence)
    if len(per_direction_values) < 2:
        return float(per_direction_values[0]) if per_direction_values else 0.0
    return _weighted_median(
        np.asarray(per_direction_values, dtype=np.float64),
        np.asarray(per_direction_weights, dtype=np.float64),
    )


def rotation_axis_from_rotvec(x: float, y: float, z: float) -> np.ndarray | None:
    """Unit rotation axis from a Rodrigues vector (axis * angle); axis is sign-ambiguous."""
    return _unit_vector3(x, y, z)


def qualified_rotation_axes_from_edges(
    edges: Iterable[PairEdge],
    selected_frames: set[int] | frozenset[int],
    *,
    min_confidence: float = MOTION_PROXY_MIN_CONFIDENCE,
) -> list[tuple[np.ndarray, float]]:
    axes: list[tuple[np.ndarray, float]] = []
    for edge in edges:
        if not edge.accepted:
            continue
        if edge.frame_a not in selected_frames or edge.frame_b not in selected_frames:
            continue
        if edge.approx_motion_confidence < min_confidence:
            continue
        axis = rotation_axis_from_rotvec(
            edge.approx_rotvec_x,
            edge.approx_rotvec_y,
            edge.approx_rotvec_z,
        )
        if axis is not None:
            axes.append((axis, float(edge.approx_motion_confidence)))
    return axes


def qualified_translation_directions_from_edges(
    edges: Iterable[PairEdge],
    selected_frames: set[int] | frozenset[int],
    *,
    min_confidence: float = MOTION_PROXY_MIN_CONFIDENCE,
) -> list[tuple[np.ndarray, float]]:
    directions: list[tuple[np.ndarray, float]] = []
    for edge in edges:
        if not edge.accepted:
            continue
        if edge.frame_a not in selected_frames or edge.frame_b not in selected_frames:
            continue
        if edge.approx_motion_confidence < min_confidence:
            continue
        direction = _unit_vector3(
            edge.approx_trans_dir_x,
            edge.approx_trans_dir_y,
            edge.approx_trans_dir_z,
        )
        if direction is not None:
            directions.append((direction, float(edge.approx_motion_confidence)))
    return directions


def rotation_axis_diversity_deg(
    edges: Iterable[PairEdge],
    selected_frames: set[int] | frozenset[int],
    *,
    min_confidence: float = MOTION_PROXY_MIN_CONFIDENCE,
) -> float:
    """Median per-axis confidence-weighted median pairwise antipodal angle (degrees)."""
    return direction_diversity_deg(
        qualified_rotation_axes_from_edges(
            edges,
            selected_frames,
            min_confidence=min_confidence,
        )
    )


def translation_direction_diversity_deg(
    edges: Iterable[PairEdge],
    selected_frames: set[int] | frozenset[int],
    *,
    min_confidence: float = MOTION_PROXY_MIN_CONFIDENCE,
) -> float:
    """Median per-direction confidence-weighted median pairwise antipodal angle (degrees)."""
    return direction_diversity_deg(
        qualified_translation_directions_from_edges(
            edges,
            selected_frames,
            min_confidence=min_confidence,
        )
    )


@dataclass(frozen=True)
class SelectedPairMotionDiversity:
    near_duplicate_fraction: float
    rotation_axis_diversity_deg: float
    translation_direction_diversity_deg: float
    boundary_coverage: float


def selected_pair_motion_diversity(
    edges: Iterable[PairEdge],
    selected_frames: set[int] | frozenset[int],
    *,
    min_confidence: float = MOTION_PROXY_MIN_CONFIDENCE,
) -> SelectedPairMotionDiversity:
    selected_set = set(selected_frames)
    boundary_values: list[float] = []
    near_dup_pairs = 0
    pair_count = 0
    for edge in edges:
        if not edge.accepted:
            continue
        if edge.frame_a not in selected_set or edge.frame_b not in selected_set:
            continue
        pair_count += 1
        boundary_values.append(
            0.5 * edge.inlier_edge_coverage_frac + 0.5 * edge.inlier_radial_coverage_frac
        )
        if edge.near_duplicate:
            near_dup_pairs += 1
    return SelectedPairMotionDiversity(
        near_duplicate_fraction=near_dup_pairs / max(pair_count, 1),
        rotation_axis_diversity_deg=rotation_axis_diversity_deg(
            edges,
            selected_set,
            min_confidence=min_confidence,
        ),
        translation_direction_diversity_deg=translation_direction_diversity_deg(
            edges,
            selected_set,
            min_confidence=min_confidence,
        ),
        boundary_coverage=float(np.median(boundary_values)) if boundary_values else 0.0,
    )


@dataclass(frozen=True)
class PairGeometryResult:
    video_path: Path
    video_sha256: str
    width: int
    height: int
    params: PairGeometryParams
    nominal_intrinsics: BrownIntrinsics
    scan_cache_fingerprint: str
    nominal_k_fingerprint: str
    candidate_frame_numbers: tuple[int, ...]
    edges: tuple[PairEdge, ...]
    frame_features: tuple[FrameFeatures, ...]
    manifest: PairGeometryManifest
    timings: PairGeometryTimings = field(default_factory=PairGeometryTimings)
    cache_hit: bool = False
    descriptor_cache_hit: bool = False
    random_seeks: int = 0


def nominal_k_fingerprint(intrinsics: BrownIntrinsics) -> str:
    payload = {
        "fx": round(intrinsics.fx, 6),
        "fy": round(intrinsics.fy, 6),
        "cx": round(intrinsics.cx, 6),
        "cy": round(intrinsics.cy, 6),
        "width": intrinsics.width,
        "height": intrinsics.height,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scan_cache_fingerprint(scan: ScanResult) -> str:
    payload = {
        "video_sha256": scan.video_sha256,
        "width": scan.width,
        "height": scan.height,
        "scanner_version": scan.manifest.scanner_version,
        "scanner_schema_version": scan.manifest.scanner_schema_version,
        "parameters": scan.params.to_dict(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_video_frame(video_path: Path, frame_number: int, *, width: int, height: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"cannot read frame {frame_number} from {video_path}")
        frame_height, frame_width = frame.shape[:2]
        if frame_width != width or frame_height != height:
            raise ValueError(
                f"decoded frame dimension mismatch: expected {width}x{height}, "
                f"got {frame_width}x{frame_height}"
            )
        return frame
    finally:
        capture.release()


def extract_frame_features(
    frame_bgr: np.ndarray,
    *,
    frame_number: int,
    time_s: float,
    params: PairGeometryParams,
) -> FrameFeatures:
    resized = resize_for_scan(frame_bgr, params.scan_max_side)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    detector = cv2.ORB_create(
        nfeatures=params.orb_n_features,
        fastThreshold=params.orb_fast_threshold,
    )
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)
        points: list[tuple[float, float]] = []
    else:
        points = [tuple(kp.pt) for kp in keypoints]
    return FrameFeatures(
        frame_number=frame_number,
        time_s=time_s,
        width=width,
        height=height,
        keypoints=tuple(points),
        descriptors=descriptors,
    )


def _ratio_matches(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    *,
    ratio_threshold: float,
    use_flann: bool = True,
) -> list[cv2.DMatch]:
    """Legacy BF/FLANN forward ratio matches (tests and equivalence checks)."""
    from scene_recon.calibration.matching import ratio_matches_forward

    matches, _ = ratio_matches_forward(
        descriptors_a,
        descriptors_b,
        ratio_threshold=ratio_threshold,
        use_flann=use_flann,
    )
    return matches


def symmetric_matches(
    features_a: FrameFeatures,
    features_b: FrameFeatures,
    *,
    ratio_threshold: float,
    use_flann: bool = True,
    preemptive_min_forward: int = 8,
) -> list[tuple[int, int]]:
    result = mutual_symmetric_matches(
        features_a.descriptors,
        features_b.descriptors,
        ratio_threshold=ratio_threshold,
        use_flann=use_flann,
        preemptive_min_forward=preemptive_min_forward,
        collect_timings=False,
    )
    return result.mutual


@dataclass
class _PairEvalCounters:
    matching_s: float = 0.0
    forward_knn_s: float = 0.0
    backward_knn_s: float = 0.0
    subsample_gate_s: float = 0.0
    fundamental_ransac_s: float = 0.0
    homography_ransac_s: float = 0.0
    essential_ransac_s: float = 0.0
    subsample_skipped_pairs: int = 0
    f_short_circuit_pairs: int = 0
    h_skipped_pairs: int = 0
    e_skipped_pairs: int = 0
    forward_knn_calls: int = 0
    backward_knn_calls: int = 0


def _spatial_bins_covered(
    points_a: np.ndarray,
    points_b: np.ndarray,
    *,
    width: int,
    height: int,
    bins: int = SPATIAL_BINS,
) -> int:
    if len(points_a) == 0:
        return 0
    occupied: set[tuple[int, int]] = set()
    cell_w = width / bins
    cell_h = height / bins
    for (x_a, y_a), (x_b, y_b) in zip(points_a, points_b):
        for x, y in ((x_a, y_a), (x_b, y_b)):
            col = min(bins - 1, max(0, int(x / cell_w)))
            row = min(bins - 1, max(0, int(y / cell_h)))
            occupied.add((row, col))
    return len(occupied)


def _normalized_displacements(
    points_a: np.ndarray,
    points_b: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    if len(points_a) == 0:
        return np.empty(0, dtype=np.float64)
    diagonal = float(np.hypot(width, height))
    deltas = points_b - points_a
    return np.linalg.norm(deltas, axis=1) / diagonal


def _fundamental_sampson_errors(
    points_a: np.ndarray,
    points_b: np.ndarray,
    fundamental: np.ndarray,
) -> np.ndarray:
    ones = np.ones((len(points_a), 1), dtype=np.float64)
    pts_a_h = np.hstack([points_a.astype(np.float64), ones])
    pts_b_h = np.hstack([points_b.astype(np.float64), ones])
    fundamental64 = fundamental.astype(np.float64)
    f_pts_a = (fundamental64 @ pts_a_h.T).T
    f_pts_b = (fundamental64.T @ pts_b_h.T).T
    numerator = np.sum(pts_b_h * f_pts_a, axis=1) ** 2
    denominator = f_pts_a[:, 0] ** 2 + f_pts_a[:, 1] ** 2 + f_pts_b[:, 0] ** 2 + f_pts_b[:, 1] ** 2
    return numerator / np.maximum(denominator, 1e-12)


def _median_error(mask: np.ndarray | None, errors: np.ndarray) -> float:
    if mask is None or errors.size == 0:
        return float("inf")
    inlier_errors = errors[mask.ravel() > 0]
    if inlier_errors.size == 0:
        return float("inf")
    return float(np.median(inlier_errors))


def _inlier_boundary_coverage(
    points_a: np.ndarray,
    points_b: np.ndarray,
    inlier_mask: np.ndarray | None,
    *,
    width: int,
    height: int,
    bins: int = SPATIAL_BINS,
    radial_bins: int = 4,
) -> tuple[float, float, float]:
    if inlier_mask is None or len(points_a) == 0:
        return 0.0, 0.0, 0.0
    keep = inlier_mask.ravel() > 0
    if not np.any(keep):
        return 0.0, 0.0, 0.0
    midpoints = 0.5 * (points_a[keep].astype(np.float64) + points_b[keep].astype(np.float64))
    if midpoints.size == 0:
        return 0.0, 0.0, 0.0

    cell_w = width / bins
    cell_h = height / bins
    edge_count = 0
    corner_count = 0
    radial_occupied: set[int] = set()
    center_x = width * 0.5
    center_y = height * 0.5
    max_radius = float(np.hypot(center_x, center_y))
    for x, y in midpoints:
        col = min(bins - 1, max(0, int(x / cell_w)))
        row = min(bins - 1, max(0, int(y / cell_h)))
        on_edge = row == 0 or row == bins - 1 or col == 0 or col == bins - 1
        in_corner = (row in (0, bins - 1)) and (col in (0, bins - 1))
        if on_edge:
            edge_count += 1
        if in_corner:
            corner_count += 1
        radius = float(np.hypot(x - center_x, y - center_y))
        radial_bin = min(radial_bins - 1, max(0, int((radius / max_radius) * radial_bins)))
        radial_occupied.add(radial_bin)

    total = float(len(midpoints))
    edge_frac = edge_count / total
    corner_frac = corner_count / total
    radial_frac = len(radial_occupied) / float(radial_bins)
    return edge_frac, corner_frac, radial_frac


def _approximate_pose_from_essential(
    points_a: np.ndarray,
    points_b: np.ndarray,
    intrinsics: BrownIntrinsics,
    *,
    ransac_threshold: float,
    confidence: float,
) -> tuple[float, float, float, float, float, float, float, float, bool]:
    """Approximate relative pose proxies from recoverPose (pre-SfM, confidence-weighted)."""
    zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if len(points_a) < 8:
        return (*zeros, True)
    camera_matrix = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    essential, mask = cv2.findEssentialMat(
        points_a,
        points_b,
        camera_matrix,
        method=cv2.RANSAC,
        prob=confidence,
        threshold=ransac_threshold,
    )
    if essential is None or mask is None:
        return (*zeros, True)
    inliers = int(mask.sum())
    if inliers < 5:
        return (*zeros, True)
    _, rotation, translation, _ = cv2.recoverPose(
        essential,
        points_a,
        points_b,
        camera_matrix,
        mask=mask,
    )
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    rotation_deg = float(np.degrees(np.arccos(cosine)))
    rotvec, _ = cv2.Rodrigues(rotation)
    rotvec = rotvec.ravel()
    trans = translation.ravel().astype(np.float64)
    trans_norm = float(np.linalg.norm(trans))
    degenerate = trans_norm < 1e-6 or rotation_deg < 0.05
    if trans_norm > 1e-9:
        trans_dir = trans / trans_norm
    else:
        trans_dir = np.zeros(3, dtype=np.float64)
    inlier_frac = inliers / max(len(points_a), 1)
    confidence_weight = float(min(1.0, inlier_frac) * (0.25 if degenerate else 1.0))
    return (
        rotation_deg,
        float(rotvec[0]),
        float(rotvec[1]),
        float(rotvec[2]),
        float(trans_dir[0]),
        float(trans_dir[1]),
        float(trans_dir[2]),
        confidence_weight,
        degenerate,
    )


def _rotation_deg_from_essential(
    points_a: np.ndarray,
    points_b: np.ndarray,
    intrinsics: BrownIntrinsics,
    *,
    ransac_threshold: float,
    confidence: float,
) -> float:
    rotation_deg, *_ = _approximate_pose_from_essential(
        points_a,
        points_b,
        intrinsics,
        ransac_threshold=ransac_threshold,
        confidence=confidence,
    )
    return rotation_deg


def _empty_motion_proxies() -> tuple[float, float, float, float, float, float, float, float, bool]:
    return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True


def _make_pair_edge(
    *,
    features_a: FrameFeatures,
    features_b: FrameFeatures,
    raw_match_count: int,
    symmetric_match_count: int,
    spatial_bins: int,
    f_inliers: int,
    f_median_error: float,
    h_inliers: int,
    h_median_error: float,
    median_displacement: float,
    parallax_proxy: float,
    rotation_deg: float,
    motion_proxies: tuple[float, float, float, float, float, float, float, float, bool],
    boundary_coverage: tuple[float, float, float],
    homography_ratio: float,
    pair_weight: float,
    accepted: bool,
    near_duplicate: bool,
    homography_dominant: bool,
    ambiguous_texture: bool,
) -> PairEdge:
    (
        _rotation_deg,
        rot_x,
        rot_y,
        rot_z,
        trans_x,
        trans_y,
        trans_z,
        motion_confidence,
        motion_degenerate,
    ) = motion_proxies
    edge_frac, corner_frac, radial_frac = boundary_coverage
    return PairEdge(
        frame_a=features_a.frame_number,
        frame_b=features_b.frame_number,
        time_delta_s=abs(features_b.time_s - features_a.time_s),
        raw_match_count=raw_match_count,
        symmetric_match_count=symmetric_match_count,
        spatial_bins_covered=spatial_bins,
        f_inliers=f_inliers,
        f_median_error=f_median_error,
        h_inliers=h_inliers,
        h_median_error=h_median_error,
        median_normalized_displacement=median_displacement,
        parallax_proxy=parallax_proxy,
        rotation_deg=rotation_deg if rotation_deg > 0 else _rotation_deg,
        approx_rotvec_x=rot_x,
        approx_rotvec_y=rot_y,
        approx_rotvec_z=rot_z,
        approx_trans_dir_x=trans_x,
        approx_trans_dir_y=trans_y,
        approx_trans_dir_z=trans_z,
        approx_motion_confidence=motion_confidence,
        inlier_edge_coverage_frac=edge_frac,
        inlier_corner_coverage_frac=corner_frac,
        inlier_radial_coverage_frac=radial_frac,
        motion_degenerate=motion_degenerate,
        homography_ratio=homography_ratio,
        pair_weight=pair_weight,
        accepted=accepted,
        near_duplicate=near_duplicate,
        homography_dominant=homography_dominant,
        ambiguous_texture=ambiguous_texture,
    )


def evaluate_pair_geometry(
    features_a: FrameFeatures,
    features_b: FrameFeatures,
    *,
    params: PairGeometryParams,
    nominal_intrinsics: BrownIntrinsics,
    counters: _PairEvalCounters | None = None,
) -> PairEdge:
    match_start = time.perf_counter()
    match_result = mutual_symmetric_matches(
        features_a.descriptors,
        features_b.descriptors,
        ratio_threshold=params.ratio_threshold,
        use_flann=params.use_flann_matcher,
        preemptive_min_forward=params.preemptive_min_forward_matches,
    )
    match_elapsed = time.perf_counter() - match_start

    if counters is not None:
        counters.matching_s += match_elapsed
        counters.forward_knn_s += match_result.timings.forward_knn_s
        counters.backward_knn_s += match_result.timings.backward_knn_s
        counters.subsample_gate_s += match_result.timings.subsample_gate_s
        counters.forward_knn_calls += match_result.timings.forward_knn_calls
        counters.backward_knn_calls += match_result.timings.backward_knn_calls
        if match_result.timings.subsample_skipped:
            counters.subsample_skipped_pairs += 1

    mutual = match_result.mutual
    raw_match_count = match_result.raw_forward_count

    if not mutual:
        return _empty_pair_edge(features_a, features_b, raw_match_count=raw_match_count)

    if len(mutual) < 8:
        points_a = np.array([features_a.keypoints[i] for i, _ in mutual], dtype=np.float32)
        points_b = np.array([features_b.keypoints[j] for _, j in mutual], dtype=np.float32)
        displacements = _normalized_displacements(
            points_a,
            points_b,
            width=features_a.width,
            height=features_a.height,
        )
        median_displacement = float(np.median(displacements)) if displacements.size else 0.0
        near_duplicate = median_displacement < params.near_duplicate_displacement
        ambiguous_texture = (
            len(mutual) >= params.min_symmetric_matches
            and len(mutual) < params.min_symmetric_matches * 2
        )
        if counters is not None:
            counters.f_short_circuit_pairs += 1
            counters.h_skipped_pairs += 1
            counters.e_skipped_pairs += 1
        return _make_pair_edge(
            features_a=features_a,
            features_b=features_b,
            raw_match_count=raw_match_count,
            symmetric_match_count=len(mutual),
            spatial_bins=_spatial_bins_covered(
                points_a,
                points_b,
                width=features_a.width,
                height=features_a.height,
            ),
            f_inliers=0,
            f_median_error=float("inf"),
            h_inliers=0,
            h_median_error=float("inf"),
            median_displacement=median_displacement,
            parallax_proxy=float(np.percentile(displacements, 75)) if displacements.size else 0.0,
            rotation_deg=0.0,
            motion_proxies=_empty_motion_proxies(),
            boundary_coverage=(0.0, 0.0, 0.0),
            homography_ratio=0.0,
            pair_weight=0.0,
            accepted=False,
            near_duplicate=near_duplicate,
            homography_dominant=False,
            ambiguous_texture=ambiguous_texture,
        )

    points_a = np.array([features_a.keypoints[i] for i, _ in mutual], dtype=np.float32)
    points_b = np.array([features_b.keypoints[j] for _, j in mutual], dtype=np.float32)
    spatial_bins = _spatial_bins_covered(
        points_a,
        points_b,
        width=features_a.width,
        height=features_a.height,
    )
    displacements = _normalized_displacements(
        points_a,
        points_b,
        width=features_a.width,
        height=features_a.height,
    )
    median_displacement = float(np.median(displacements)) if displacements.size else 0.0
    parallax_proxy = float(np.percentile(displacements, 75)) if displacements.size else 0.0

    fundamental = None
    f_mask = None
    f_start = time.perf_counter()
    try:
        fundamental, f_mask = cv2.findFundamentalMat(
            points_a,
            points_b,
            method=cv2.FM_RANSAC,
            ransacReprojThreshold=params.ransac_reproj_threshold,
            confidence=params.ransac_confidence,
        )
    except cv2.error:
        fundamental = None
        f_mask = None
    f_elapsed = time.perf_counter() - f_start
    if counters is not None:
        counters.fundamental_ransac_s += f_elapsed

    f_inliers = int(f_mask.sum()) if f_mask is not None else 0
    f_errors = (
        _fundamental_sampson_errors(points_a, points_b, fundamental)
        if fundamental is not None
        else np.empty(0)
    )
    f_median_error = _median_error(f_mask, f_errors)
    f_ok = f_inliers >= params.min_f_inliers

    homography = None
    h_mask = None
    h_inliers = 0
    h_median_error = float("inf")

    if not f_ok:
        if counters is not None:
            counters.f_short_circuit_pairs += 1
            counters.h_skipped_pairs += 1
            counters.e_skipped_pairs += 1
        homography_ratio = 0.0
        rotation_deg = 0.0
        near_duplicate = median_displacement < params.near_duplicate_displacement
        homography_dominant = False
        ambiguous_texture = (
            len(mutual) >= params.min_symmetric_matches
            and f_inliers < len(mutual) * params.ambiguous_texture_inlier_ratio
        )
        accepted = False
        pair_weight = 0.0
    else:
        h_start = time.perf_counter()
        try:
            homography, h_mask = cv2.findHomography(
                points_a,
                points_b,
                method=cv2.RANSAC,
                ransacReprojThreshold=params.ransac_reproj_threshold,
                confidence=params.ransac_confidence,
            )
        except cv2.error:
            homography = None
            h_mask = None
        h_elapsed = time.perf_counter() - h_start
        if counters is not None:
            counters.homography_ransac_s += h_elapsed

        h_inliers = int(h_mask.sum()) if h_mask is not None else 0
        h_errors = (
            _homography_transfer_errors(points_a, points_b, homography)
            if homography is not None
            else np.empty(0)
        )
        h_median_error = _median_error(h_mask, h_errors)
        homography_ratio = float(h_inliers) / float(max(f_inliers, 1))

        near_duplicate = (
            median_displacement < params.near_duplicate_displacement
            and h_inliers >= max(f_inliers, 1)
        )
        homography_dominant = (
            homography_ratio >= params.homography_dominance_ratio
            or (
                h_inliers > f_inliers
                and h_median_error < f_median_error
                and homography_ratio >= 1.0
                and median_displacement < params.min_normalized_displacement * 3.0
            )
            or (
                0.9 <= homography_ratio <= 1.1
                and min(f_inliers, h_inliers) >= params.min_f_inliers
                and median_displacement < 0.025
            )
        )
        best_inliers = max(f_inliers, h_inliers)
        ambiguous_texture = (
            len(mutual) >= params.min_symmetric_matches
            and best_inliers < len(mutual) * params.ambiguous_texture_inlier_ratio
        ) or (
            raw_match_count >= params.min_symmetric_matches * 2
            and best_inliers < raw_match_count * params.ambiguous_texture_inlier_ratio
            and len(mutual) >= params.min_symmetric_matches
        )

        spatial_ok = spatial_bins >= params.min_spatial_bins
        matches_ok = len(mutual) >= params.min_symmetric_matches
        parallax_ok = median_displacement >= params.min_normalized_displacement

        if near_duplicate:
            accepted = False
        elif ambiguous_texture and not f_ok:
            accepted = False
        elif homography_dominant and not parallax_ok:
            accepted = False
        else:
            accepted = matches_ok and spatial_ok and f_ok and parallax_ok

        pair_weight = 1.0
        if homography_dominant and accepted:
            pair_weight *= params.planar_downweight_factor

        rotation_deg = 0.0
        motion_proxies = _empty_motion_proxies()
        if f_ok:
            e_start = time.perf_counter()
            motion_proxies = _approximate_pose_from_essential(
                points_a,
                points_b,
                nominal_intrinsics,
                ransac_threshold=params.ransac_reproj_threshold,
                confidence=params.ransac_confidence,
            )
            rotation_deg = motion_proxies[0]
            if counters is not None:
                counters.essential_ransac_s += time.perf_counter() - e_start
        else:
            if counters is not None:
                counters.e_skipped_pairs += 1

    boundary_coverage = _inlier_boundary_coverage(
        points_a,
        points_b,
        f_mask,
        width=features_a.width,
        height=features_a.height,
    )
    if not f_ok:
        motion_proxies = _empty_motion_proxies()

    return _make_pair_edge(
        features_a=features_a,
        features_b=features_b,
        raw_match_count=raw_match_count,
        symmetric_match_count=len(mutual),
        spatial_bins=spatial_bins,
        f_inliers=f_inliers,
        f_median_error=f_median_error,
        h_inliers=h_inliers,
        h_median_error=h_median_error,
        median_displacement=median_displacement,
        parallax_proxy=parallax_proxy,
        rotation_deg=rotation_deg,
        motion_proxies=motion_proxies,
        boundary_coverage=boundary_coverage,
        homography_ratio=homography_ratio if f_ok else 0.0,
        pair_weight=pair_weight,
        accepted=accepted,
        near_duplicate=near_duplicate,
        homography_dominant=homography_dominant if f_ok else False,
        ambiguous_texture=ambiguous_texture,
    )


def _homography_transfer_errors(
    points_a: np.ndarray,
    points_b: np.ndarray,
    homography: np.ndarray,
) -> np.ndarray:
    ones = np.ones((len(points_a), 1), dtype=np.float64)
    projected = (homography @ np.hstack([points_a.astype(np.float64), ones]).T).T
    projected = projected[:, :2] / projected[:, 2:3]
    return np.linalg.norm(projected - points_b.astype(np.float64), axis=1)


def _empty_pair_edge(
    features_a: FrameFeatures,
    features_b: FrameFeatures,
    *,
    raw_match_count: int,
) -> PairEdge:
    return _make_pair_edge(
        features_a=features_a,
        features_b=features_b,
        raw_match_count=raw_match_count,
        symmetric_match_count=0,
        spatial_bins=0,
        f_inliers=0,
        f_median_error=float("inf"),
        h_inliers=0,
        h_median_error=float("inf"),
        median_displacement=0.0,
        parallax_proxy=0.0,
        rotation_deg=0.0,
        motion_proxies=_empty_motion_proxies(),
        boundary_coverage=(0.0, 0.0, 0.0),
        homography_ratio=0.0,
        pair_weight=0.0,
        accepted=False,
        near_duplicate=False,
        homography_dominant=False,
        ambiguous_texture=raw_match_count >= 30,
    )


def _collect_sequential_pair_candidates(
    frames: Sequence[FrameMetrics],
    *,
    params: PairGeometryParams,
) -> list[tuple[int, int]]:
    frame_numbers = [frame.frame_number for frame in frames]
    pairs: list[tuple[int, int]] = []
    for index, frame in enumerate(frames):
        for neighbor_offset in range(1, params.sequential_neighbor_pairs + 1):
            if index + neighbor_offset >= len(frames):
                break
            partner = frame_numbers[index + neighbor_offset]
            pair = (min(frame.frame_number, partner), max(frame.frame_number, partner))
            pairs.append(pair)
    return pairs


def _collect_temporal_offset_pair_candidates(
    frames: Sequence[FrameMetrics],
    *,
    params: PairGeometryParams,
) -> list[tuple[int, int]]:
    times = [frame.time_s for frame in frames]
    frame_numbers = [frame.frame_number for frame in frames]
    pairs: list[tuple[int, int]] = []
    for index, frame in enumerate(frames):
        per_frame = 0
        for offset in params.temporal_offsets_s:
            for direction in (1.0, -1.0):
                if per_frame >= params.max_pairs_per_frame:
                    break
                target_time = frame.time_s + direction * offset
                partner_index = _nearest_time_index(times, target_time)
                if partner_index is None:
                    continue
                if abs(times[partner_index] - target_time) > params.offset_tolerance_s:
                    continue
                partner = frame_numbers[partner_index]
                if partner == frame.frame_number:
                    continue
                pair = (min(frame.frame_number, partner), max(frame.frame_number, partner))
                pairs.append(pair)
                per_frame += 1
    return pairs


def plan_temporal_pair_candidates(
    accepted_frames: Sequence[FrameMetrics],
    *,
    params: PairGeometryParams,
    candidate_params: Any | None = None,
) -> tuple[list[tuple[int, int]], PairBudgetAllocation]:
    """Allocate pair budget with reserved bridge/offset quotas and a sequential cap."""
    from scene_recon.calibration.geometry_candidates import (
        GeometryCandidateParams,
        iter_bin_bridge_pair_candidates,
    )

    frames = sorted(accepted_frames, key=lambda frame: frame.time_s)
    if len(frames) < 2:
        return [], PairBudgetAllocation()

    bridge_source = (
        list(iter_bin_bridge_pair_candidates(frames, params=candidate_params))
        if candidate_params is not None
        else []
    )
    offset_source = _collect_temporal_offset_pair_candidates(frames, params=params)
    sequential_source = _collect_sequential_pair_candidates(frames, params=params)

    emitted: set[tuple[int, int]] = set()
    result: list[tuple[int, int]] = []
    allocation = PairBudgetAllocation()

    def _take(
        source: list[tuple[int, int]],
        *,
        category: str,
        max_slots: int,
    ) -> None:
        taken = 0
        for pair in source:
            if len(result) >= params.max_total_pairs:
                return
            if taken >= max_slots:
                break
            if pair in emitted:
                continue
            emitted.add(pair)
            result.append(pair)
            if category == "sequential":
                allocation.sequential += 1
            elif category == "bin_bridge":
                allocation.bin_bridge += 1
            else:
                allocation.temporal_offset += 1
            taken += 1

    _take(bridge_source, category="bin_bridge", max_slots=params.min_bin_bridge_pair_slots)
    _take(offset_source, category="temporal_offset", max_slots=params.min_temporal_offset_pair_slots)
    _take(sequential_source, category="sequential", max_slots=params.max_sequential_pair_slots)

    # Fill remaining budget: bridges, offsets, then sequential.
    while len(result) < params.max_total_pairs:
        progressed = False
        for pair in bridge_source:
            if len(result) >= params.max_total_pairs:
                break
            if pair in emitted:
                continue
            emitted.add(pair)
            result.append(pair)
            allocation.bin_bridge += 1
            progressed = True
        for pair in offset_source:
            if len(result) >= params.max_total_pairs:
                break
            if pair in emitted:
                continue
            emitted.add(pair)
            result.append(pair)
            allocation.temporal_offset += 1
            progressed = True
        for pair in sequential_source:
            if len(result) >= params.max_total_pairs:
                break
            if pair in emitted:
                continue
            emitted.add(pair)
            result.append(pair)
            allocation.sequential += 1
            progressed = True
        if not progressed:
            break

    return result, allocation


def plan_pair_candidates(
    accepted_frames: Sequence[FrameMetrics],
    feature_cache: dict[int, FrameFeatures],
    *,
    params: PairGeometryParams,
    candidate_params: Any | None = None,
    evaluated_pairs: set[tuple[int, int]] | None = None,
    appearance_index: Any | None = None,
) -> tuple[list[tuple[int, int]], PairBudgetAllocation, Any | None, dict[str, Any]]:
    """Plan temporal plus appearance pair candidates within the global pair budget."""
    from dataclasses import replace

    from scene_recon.calibration.appearance_retrieval import (
        AppearanceRetrievalIndex,
        propose_appearance_pairs,
    )

    appearance_reserve = 0
    if params.appearance_enabled:
        appearance_cap = min(
            params.min_appearance_pair_slots,
            max(1, params.max_total_pairs // 4),
        )
        appearance_reserve = min(
            appearance_cap,
            max(0, params.max_total_pairs - 20),
        )

    temporal_params = (
        replace(params, max_total_pairs=params.max_total_pairs - appearance_reserve)
        if appearance_reserve > 0
        else params
    )
    temporal_pairs, allocation = plan_temporal_pair_candidates(
        accepted_frames,
        params=temporal_params,
        candidate_params=candidate_params,
    )
    emitted = set(temporal_pairs)
    result = list(temporal_pairs)
    stage_timings: dict[str, Any] = {
        "appearance_index_build_s": 0.0,
        "appearance_pair_proposal_s": 0.0,
        "appearance_pairs": tuple(),
    }
    built_index = appearance_index

    if appearance_reserve <= 0:
        return result, allocation, built_index, stage_timings

    excluded = set(evaluated_pairs or ())
    excluded |= emitted
    appearance_pairs, built_index, proposal_s = propose_appearance_pairs(
        feature_cache,
        accepted_frames,
        params=params.appearance_retrieval_params(),
        max_pairs=appearance_reserve,
        excluded_pairs=excluded,
        index=built_index,
    )
    stage_timings["appearance_pair_proposal_s"] = proposal_s
    stage_timings["appearance_pairs"] = tuple(appearance_pairs)
    if built_index is not None and isinstance(built_index, AppearanceRetrievalIndex):
        stage_timings["appearance_index_build_s"] = built_index.build_s

    for pair in appearance_pairs:
        if pair in emitted:
            continue
        if len(result) >= params.max_total_pairs:
            break
        emitted.add(pair)
        result.append(pair)
        allocation.appearance += 1

    return result, allocation, built_index, stage_timings


def iter_temporal_pair_candidates(
    accepted_frames: Sequence[FrameMetrics],
    *,
    params: PairGeometryParams,
    candidate_params: Any | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield bounded temporal frame pairs with explicit per-category budget quotas."""
    pairs, _ = plan_temporal_pair_candidates(
        accepted_frames,
        params=params,
        candidate_params=candidate_params,
    )
    yield from pairs


def _nearest_time_index(times: list[float], target: float) -> int | None:
    if not times:
        return None
    best_index = min(range(len(times)), key=lambda index: abs(times[index] - target))
    return best_index


def _evaluate_pair_list(
    pair_list: list[tuple[int, int]],
    feature_cache: dict[int, FrameFeatures],
    *,
    params: PairGeometryParams,
    nominal: BrownIntrinsics,
    counters: _PairEvalCounters,
) -> list[PairEdge]:
    if not pair_list:
        return []

    workers = max(1, params.pair_eval_workers)
    if workers == 1:
        return [
            evaluate_pair_geometry(
                feature_cache[frame_a],
                feature_cache[frame_b],
                params=params,
                nominal_intrinsics=nominal,
                counters=counters,
            )
            for frame_a, frame_b in pair_list
        ]

    indexed_pairs = list(enumerate(pair_list))

    def _eval_indexed(
        item: tuple[int, tuple[int, int]],
    ) -> tuple[int, PairEdge, _PairEvalCounters]:
        index, (frame_a, frame_b) = item
        local_counters = _PairEvalCounters()
        edge = evaluate_pair_geometry(
            feature_cache[frame_a],
            feature_cache[frame_b],
            params=params,
            nominal_intrinsics=nominal,
            counters=local_counters,
        )
        return index, edge, local_counters

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_eval_indexed, indexed_pairs))
    results.sort(key=lambda item: item[0])
    edges: list[PairEdge] = []
    for _, edge, local_counters in results:
        edges.append(edge)
        counters.matching_s += local_counters.matching_s
        counters.forward_knn_s += local_counters.forward_knn_s
        counters.backward_knn_s += local_counters.backward_knn_s
        counters.subsample_gate_s += local_counters.subsample_gate_s
        counters.fundamental_ransac_s += local_counters.fundamental_ransac_s
        counters.homography_ransac_s += local_counters.homography_ransac_s
        counters.essential_ransac_s += local_counters.essential_ransac_s
        counters.subsample_skipped_pairs += local_counters.subsample_skipped_pairs
        counters.f_short_circuit_pairs += local_counters.f_short_circuit_pairs
        counters.h_skipped_pairs += local_counters.h_skipped_pairs
        counters.e_skipped_pairs += local_counters.e_skipped_pairs
        counters.forward_knn_calls += local_counters.forward_knn_calls
        counters.backward_knn_calls += local_counters.backward_knn_calls
    return edges


def build_pair_geometry(
    scan: ScanResult,
    *,
    video_path: Path | None = None,
    params: PairGeometryParams | None = None,
    candidate_params: Any | None = None,
    fov_deg: float = 73.7,
    fov_axis: FovAxis = FovAxis.HORIZONTAL,
    descriptors_cache_root: Path | None = None,
    frame_reader: Any | None = None,
    capture_factory: Any | None = None,
    computed_at: datetime | None = None,
    accepted_frame_numbers: frozenset[int] | None = None,
    initial_pool: tuple[int, ...] | None = None,
) -> PairGeometryResult:
    from scene_recon.calibration.descriptor_cache import (
        descriptor_cache_key,
        extract_features_sequential,
        run_cached_frame_features,
    )
    from scene_recon.calibration.geometry_candidates import (
        GeometryCandidateParams,
        candidate_policy_fingerprint,
        expand_geometry_candidates,
        graph_largest_component_fraction,
        identify_gap_expansion_plan,
        select_initial_geometry_candidates,
    )

    params = params or PairGeometryParams()
    candidate_params = candidate_params or GeometryCandidateParams()
    resolved_video = Path(video_path or scan.video_path).resolve()
    nominal = seed_intrinsics(
        width=scan.width,
        height=scan.height,
        fov_deg=fov_deg,
        axis=fov_axis,
    )

    total_start = time.perf_counter()
    timings = PairGeometryTimings()
    eval_counters = _PairEvalCounters()

    accepted = [frame for frame in scan.frames if frame.accepted]
    if accepted_frame_numbers is not None:
        accepted = [frame for frame in accepted if frame.frame_number in accepted_frame_numbers]
    accepted_by_number = {frame.frame_number: frame for frame in accepted}

    candidate_start = time.perf_counter()
    if initial_pool is not None:
        pool = tuple(
            frame_number
            for frame_number in initial_pool
            if frame_number in accepted_by_number
        )
    else:
        pool = select_initial_geometry_candidates(accepted, params=candidate_params)
    timings.candidate_selection_s = time.perf_counter() - candidate_start

    edges: list[PairEdge] = []
    edge_by_pair: dict[tuple[int, int], PairEdge] = {}
    evaluated_pairs: set[tuple[int, int]] = set()
    feature_cache: dict[int, FrameFeatures] = {}
    descriptor_cache_hit = False
    random_seeks = 0
    scan_fp = scan_cache_fingerprint(scan)
    candidate_fp = candidate_policy_fingerprint(candidate_params)
    expansion_rounds = 0
    expansion_frames_added = 0
    expansion_log: list[dict[str, Any]] = []
    pair_list: list[tuple[int, int]] = []
    appearance_index: Any | None = None
    appearance_pairs_proposed = 0
    appearance_pairs_accepted = 0

    while True:
        pool_set = set(pool)
        missing_frames = pool_set - set(feature_cache.keys())

        if frame_reader is not None:
            extract_start = time.perf_counter()
            for frame_number in sorted(missing_frames):
                image = frame_reader(frame_number)
                frame = accepted_by_number[frame_number]
                feature_cache[frame_number] = extract_frame_features(
                    image,
                    frame_number=frame.frame_number,
                    time_s=frame.time_s,
                    params=params,
                )
            timings.descriptor_extraction_s += time.perf_counter() - extract_start
        elif descriptors_cache_root is not None:
            cache_lookup_start = time.perf_counter()
            if missing_frames:
                loaded, desc_hit, seeks, stage_timings = run_cached_frame_features(
                    scan,
                    pool,
                    cache_root=descriptors_cache_root,
                    candidate_params=candidate_params,
                    params=params,
                    video_path=resolved_video,
                    capture_factory=capture_factory,
                    computed_at=computed_at,
                )
                feature_cache.update(loaded)
                lookup_elapsed = time.perf_counter() - cache_lookup_start
                if desc_hit:
                    timings.descriptor_cache_lookup_s += lookup_elapsed
                else:
                    timings.sequential_decode_s += stage_timings.get("decode_s", lookup_elapsed)
                    timings.descriptor_extraction_s += stage_timings.get("extract_s", 0.0)
                descriptor_cache_hit = descriptor_cache_hit or desc_hit
                random_seeks = max(random_seeks, seeks)
            else:
                timings.descriptor_cache_lookup_s += time.perf_counter() - cache_lookup_start
                descriptor_cache_hit = True
        else:
            if missing_frames:
                frame_times = {
                    frame.frame_number: frame.time_s
                    for frame in accepted
                    if frame.frame_number in missing_frames
                }
                new_features, random_seeks, stage_timings = extract_features_sequential(
                    resolved_video,
                    width=scan.width,
                    height=scan.height,
                    frame_numbers=missing_frames,
                    frame_times=frame_times,
                    params=params,
                    capture_factory=capture_factory,
                )
                feature_cache.update(new_features)
                timings.sequential_decode_s += stage_timings.get("decode_s", 0.0)
                timings.descriptor_extraction_s += stage_timings.get("extract_s", 0.0)

        candidate_frames = [
            accepted_by_number[frame_number]
            for frame_number in pool
            if frame_number in accepted_by_number
        ]
        pair_gen_start = time.perf_counter()
        pair_list, pair_allocation, appearance_index, appearance_stage = plan_pair_candidates(
            candidate_frames,
            feature_cache,
            params=params,
            candidate_params=candidate_params,
            evaluated_pairs=evaluated_pairs,
            appearance_index=appearance_index,
        )
        timings.pair_candidate_generation_s += time.perf_counter() - pair_gen_start
        timings.pair_allocation_sequential = pair_allocation.sequential
        timings.pair_allocation_bin_bridge = pair_allocation.bin_bridge
        timings.pair_allocation_temporal_offset = pair_allocation.temporal_offset
        timings.pair_allocation_appearance = pair_allocation.appearance
        timings.appearance_index_build_s += appearance_stage.get("appearance_index_build_s", 0.0)
        timings.appearance_pair_proposal_s += appearance_stage.get("appearance_pair_proposal_s", 0.0)
        appearance_pairs_proposed += len(appearance_stage.get("appearance_pairs", ()))
        round_appearance_pairs = set(appearance_stage.get("appearance_pairs", ()))

        # The budget spans all expansion rounds, not each candidate pool.
        remaining_pairs = max(0, params.max_total_pairs - len(evaluated_pairs))
        new_pairs = [pair for pair in pair_list if pair not in evaluated_pairs][:remaining_pairs]
        eval_start = time.perf_counter()
        new_edges = _evaluate_pair_list(
            new_pairs,
            feature_cache,
            params=params,
            nominal=nominal,
            counters=eval_counters,
        )
        timings.pair_evaluation_wall_s += time.perf_counter() - eval_start
        for pair, edge in zip(new_pairs, new_edges):
            evaluated_pairs.add(pair)
            edge_by_pair[pair] = edge
            if pair in round_appearance_pairs and edge.accepted:
                appearance_pairs_accepted += 1

        timings.pair_count = len(pair_list)
        timings.unique_pairs_evaluated = len(evaluated_pairs)

        if len(evaluated_pairs) >= params.max_total_pairs or len(pool) >= candidate_params.hard_cap_candidates:
            break
        active_fraction = graph_largest_component_fraction(pool_set, tuple(edge_by_pair.values()))
        if active_fraction >= candidate_params.min_graph_component_fraction:
            break

        plan = identify_gap_expansion_plan(
            pool,
            accepted,
            tuple(edge_by_pair.values()),
            params=candidate_params,
        )
        if plan is None:
            break

        prev_len = len(pool)
        expanded = expand_geometry_candidates(
            pool,
            accepted,
            params=candidate_params,
            edges=tuple(edge_by_pair.values()),
        )
        if expanded == pool:
            break

        expansion_rounds += 1
        frames_added = len(expanded) - prev_len
        expansion_frames_added += frames_added
        expansion_log.append(
            {
                "round": expansion_rounds,
                "frames_added": [
                    frame.frame_number
                    for frame in plan.frames[:frames_added]
                ],
                "reason": plan.reason,
                "gap_midpoints_s": list(plan.gap_midpoints_s),
                "active_component_fraction_before": plan.active_component_fraction_before,
                "active_component_count_before": plan.active_component_count_before,
                "candidate_coverage_fraction_before": plan.candidate_coverage_fraction_before,
                "candidate_pool_size": plan.candidate_pool_size,
            }
        )
        pool = expanded

    edges = [edge_by_pair[pair] for pair in sorted(edge_by_pair.keys())]
    timings.pair_count = len(edges)

    descriptor_fp = ""
    if descriptors_cache_root is not None:
        from scene_recon.calibration.descriptor_cache import _feature_params_dict

        descriptor_fp = descriptor_cache_key(
            video_sha256=scan.video_sha256,
            width=scan.width,
            height=scan.height,
            scan_cache_fingerprint=scan_fp,
            candidate_policy_fingerprint=candidate_fp,
            feature_schema_version="1.1.0",
            parameters=_feature_params_dict(params),
        )

    computed_at = computed_at or datetime.now(timezone.utc)
    timings.matching_cumulative_worker_s = eval_counters.matching_s
    timings.forward_knn_cumulative_worker_s = eval_counters.forward_knn_s
    timings.backward_knn_cumulative_worker_s = eval_counters.backward_knn_s
    timings.subsample_gate_cumulative_worker_s = eval_counters.subsample_gate_s
    timings.fundamental_ransac_cumulative_worker_s = eval_counters.fundamental_ransac_s
    timings.homography_ransac_cumulative_worker_s = eval_counters.homography_ransac_s
    timings.essential_ransac_cumulative_worker_s = eval_counters.essential_ransac_s
    timings.subsample_skipped_pairs = eval_counters.subsample_skipped_pairs
    timings.f_short_circuit_pairs = eval_counters.f_short_circuit_pairs
    timings.h_skipped_pairs = eval_counters.h_skipped_pairs
    timings.e_skipped_pairs = eval_counters.e_skipped_pairs
    timings.forward_knn_calls = eval_counters.forward_knn_calls
    timings.backward_knn_calls = eval_counters.backward_knn_calls
    timings.candidate_expansion_rounds = expansion_rounds
    timings.expansion_frames_added = expansion_frames_added
    timings.expansion_log = expansion_log
    timings.appearance_pairs_proposed = appearance_pairs_proposed
    timings.appearance_pairs_accepted = appearance_pairs_accepted
    timings.total_wall_s = time.perf_counter() - total_start

    manifest = PairGeometryManifest(
        version=PairGeometryManifest.current_version(),
        pair_geometry_version=PAIR_GEOMETRY_VERSION,
        video_sha256=scan.video_sha256,
        width=scan.width,
        height=scan.height,
        scan_cache_fingerprint=scan_fp,
        nominal_k_fingerprint=nominal_k_fingerprint(nominal),
        candidate_policy_fingerprint=candidate_fp,
        candidate_count=len(pool),
        candidate_frame_numbers=list(pool),
        descriptor_cache_fingerprint=descriptor_fp,
        edge_count=len(edges),
        accepted_edge_count=sum(int(edge.accepted) for edge in edges),
        computed_at=computed_at,
        parameters=params.to_dict(),
        timings=timings.to_dict(),
    )
    return PairGeometryResult(
        video_path=resolved_video,
        video_sha256=scan.video_sha256,
        width=scan.width,
        height=scan.height,
        params=params,
        nominal_intrinsics=nominal,
        scan_cache_fingerprint=manifest.scan_cache_fingerprint,
        nominal_k_fingerprint=manifest.nominal_k_fingerprint,
        candidate_frame_numbers=pool,
        edges=tuple(edges),
        frame_features=tuple(feature_cache[frame_number] for frame_number in pool),
        manifest=manifest,
        timings=timings,
        cache_hit=False,
        descriptor_cache_hit=descriptor_cache_hit,
        random_seeks=random_seeks,
    )


def edges_to_dataframe(edges: Iterable[PairEdge]) -> pd.DataFrame:
    rows = [edge.to_row() for edge in edges]
    if not rows:
        return pd.DataFrame(columns=list(PAIR_EDGE_COLUMNS))
    frame = pd.DataFrame(rows)
    return frame[list(PAIR_EDGE_COLUMNS)]


def edges_from_dataframe(frame: pd.DataFrame) -> tuple[PairEdge, ...]:
    if frame.empty:
        return tuple()
    missing = [column for column in PAIR_EDGE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"pair edges missing columns: {missing}")
    edges: list[PairEdge] = []
    for row in frame.to_dict(orient="records"):
        edges.append(
            PairEdge(
                frame_a=int(row["frame_a"]),
                frame_b=int(row["frame_b"]),
                time_delta_s=float(row["time_delta_s"]),
                raw_match_count=int(row["raw_match_count"]),
                symmetric_match_count=int(row["symmetric_match_count"]),
                spatial_bins_covered=int(row["spatial_bins_covered"]),
                f_inliers=int(row["f_inliers"]),
                f_median_error=float(row["f_median_error"]),
                h_inliers=int(row["h_inliers"]),
                h_median_error=float(row["h_median_error"]),
                median_normalized_displacement=float(row["median_normalized_displacement"]),
                parallax_proxy=float(row["parallax_proxy"]),
                rotation_deg=float(row["rotation_deg"]),
                approx_rotvec_x=float(row["approx_rotvec_x"]),
                approx_rotvec_y=float(row["approx_rotvec_y"]),
                approx_rotvec_z=float(row["approx_rotvec_z"]),
                approx_trans_dir_x=float(row["approx_trans_dir_x"]),
                approx_trans_dir_y=float(row["approx_trans_dir_y"]),
                approx_trans_dir_z=float(row["approx_trans_dir_z"]),
                approx_motion_confidence=float(row["approx_motion_confidence"]),
                inlier_edge_coverage_frac=float(row["inlier_edge_coverage_frac"]),
                inlier_corner_coverage_frac=float(row["inlier_corner_coverage_frac"]),
                inlier_radial_coverage_frac=float(row["inlier_radial_coverage_frac"]),
                motion_degenerate=bool(row["motion_degenerate"]),
                homography_ratio=float(row["homography_ratio"]),
                pair_weight=float(row["pair_weight"]),
                accepted=bool(row["accepted"]),
                near_duplicate=bool(row["near_duplicate"]),
                homography_dominant=bool(row["homography_dominant"]),
                ambiguous_texture=bool(row["ambiguous_texture"]),
            )
        )
    return tuple(edges)


def write_pair_edges_parquet(path: Path, edges: Iterable[PairEdge]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    edges_to_dataframe(edges).to_parquet(path, index=False)


def read_pair_edges_parquet(path: Path) -> tuple[PairEdge, ...]:
    return edges_from_dataframe(pd.read_parquet(path))
