"""ORB descriptor matching with FLANN-LSH, ratio test, and mutual-consistency filtering."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

MATCHING_ALGORITHM_VERSION = "1.2.0"
SUBSAMPLE_GATE_SIZE = 16
SUBSAMPLE_HAMMING_MAX = 48


def _descriptor_count_gate(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    *,
    min_forward_matches: int,
) -> bool:
    """Cheap gate: both sides must have enough descriptors to plausibly match."""
    if len(descriptors_a) == 0 or len(descriptors_b) == 0:
        return False
    return min(len(descriptors_a), len(descriptors_b)) >= min_forward_matches


@dataclass
class MatcherTimings:
    """Per-pair matcher stage timings (seconds)."""

    subsample_gate_s: float = 0.0
    forward_knn_s: float = 0.0
    backward_knn_s: float = 0.0
    forward_knn_calls: int = 0
    backward_knn_calls: int = 0
    subsample_skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsample_gate_s": self.subsample_gate_s,
            "forward_knn_s": self.forward_knn_s,
            "backward_knn_s": self.backward_knn_s,
            "forward_knn_calls": self.forward_knn_calls,
            "backward_knn_calls": self.backward_knn_calls,
            "subsample_skipped": self.subsample_skipped,
        }


@dataclass
class MutualMatchResult:
    mutual: list[tuple[int, int]]
    raw_forward_count: int
    timings: MatcherTimings = field(default_factory=MatcherTimings)


def _flann_matcher() -> cv2.FlannBasedMatcher:
    index_params = {
        "algorithm": 6,  # FLANN_INDEX_LSH
        "table_number": 12,
        "key_size": 20,
        "multi_probe_level": 2,
    }
    search_params = {"checks": 50}
    return cv2.FlannBasedMatcher(index_params, search_params)


def _bf_matcher() -> cv2.BFMatcher:
    return cv2.BFMatcher(cv2.NORM_HAMMING)


def _ratio_filter_knn(
    knn: list[list[cv2.DMatch]],
    *,
    ratio_threshold: float,
) -> list[cv2.DMatch]:
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < ratio_threshold * second.distance:
            good.append(first)
    return good


def ratio_matches_forward(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    *,
    ratio_threshold: float,
    use_flann: bool = True,
) -> tuple[list[cv2.DMatch], float]:
    """Single forward KNN + ratio test. Returns matches and elapsed seconds."""
    if len(descriptors_a) == 0 or len(descriptors_b) == 0:
        return [], 0.0

    start = time.perf_counter()
    matcher = _flann_matcher() if use_flann else _bf_matcher()
    knn = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    good = _ratio_filter_knn(knn, ratio_threshold=ratio_threshold)
    return good, time.perf_counter() - start


def _subsample_indices(count: int, sample_size: int) -> np.ndarray:
    if count <= sample_size:
        return np.arange(count, dtype=np.int32)
    return np.linspace(0, count - 1, sample_size, dtype=np.int32)


def cheap_subsample_match_gate(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    *,
    min_forward_matches: int,
) -> bool:
    """Backward-compatible alias for the descriptor-count gate."""
    return _descriptor_count_gate(
        descriptors_a,
        descriptors_b,
        min_forward_matches=min_forward_matches,
    )


def preemptive_match_gate(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    *,
    min_forward_matches: int,
    use_flann: bool = True,
) -> bool:
    """Backward-compatible alias for the cheap subsample gate."""
    del use_flann
    return cheap_subsample_match_gate(
        descriptors_a,
        descriptors_b,
        min_forward_matches=min_forward_matches,
    )


def mutual_symmetric_matches(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    *,
    ratio_threshold: float,
    use_flann: bool = True,
    preemptive_min_forward: int = 8,
    collect_timings: bool = True,
) -> MutualMatchResult:
    """One forward KNN; backward only when enough descriptors exist on both sides."""
    timings = MatcherTimings()

    if len(descriptors_a) == 0 or len(descriptors_b) == 0:
        return MutualMatchResult(mutual=[], raw_forward_count=0, timings=timings)

    gate_start = time.perf_counter()
    gate_passed = _descriptor_count_gate(
        descriptors_a,
        descriptors_b,
        min_forward_matches=preemptive_min_forward,
    )
    timings.subsample_gate_s = time.perf_counter() - gate_start

    if not gate_passed:
        timings.subsample_skipped = True
        return MutualMatchResult(mutual=[], raw_forward_count=0, timings=timings)

    forward, forward_s = ratio_matches_forward(
        descriptors_a,
        descriptors_b,
        ratio_threshold=ratio_threshold,
        use_flann=use_flann,
    )
    timings.forward_knn_s = forward_s
    timings.forward_knn_calls = 1

    if not forward:
        return MutualMatchResult(mutual=[], raw_forward_count=0, timings=timings)

    backward_start = time.perf_counter()
    backward, _ = ratio_matches_forward(
        descriptors_b,
        descriptors_a,
        ratio_threshold=ratio_threshold,
        use_flann=use_flann,
    )
    timings.backward_knn_s = time.perf_counter() - backward_start
    timings.backward_knn_calls = 1

    backward_map = {match.queryIdx: match.trainIdx for match in backward}
    mutual: list[tuple[int, int]] = []
    for match in forward:
        reverse = backward_map.get(match.trainIdx)
        if reverse == match.queryIdx:
            mutual.append((match.queryIdx, match.trainIdx))

    if not collect_timings:
        timings = MatcherTimings()

    return MutualMatchResult(
        mutual=mutual,
        raw_forward_count=len(forward),
        timings=timings,
    )


def matching_params_dict(
    *,
    ratio_threshold: float,
    use_flann: bool,
    preemptive_min_forward: int,
) -> dict[str, Any]:
    return {
        "matching_algorithm_version": MATCHING_ALGORITHM_VERSION,
        "ratio_threshold": ratio_threshold,
        "use_flann": use_flann,
        "preemptive_min_forward": preemptive_min_forward,
    }
