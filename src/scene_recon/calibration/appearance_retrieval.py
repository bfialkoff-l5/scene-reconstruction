"""Appearance-based non-temporal loop-closure pair proposals from cached ORB descriptors."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from scene_recon.calibration.pair_geometry import FrameFeatures
from scene_recon.calibration.scan import FrameMetrics

APPEARANCE_RETRIEVAL_VERSION = "1.0.0"


@dataclass(frozen=True)
class AppearanceRetrievalParams:
    """Deterministic appearance-retrieval policy for cross-temporal pair proposals."""

    enabled: bool = True
    query_descriptors_per_frame: int = 32
    top_k_per_frame: int = 5
    min_temporal_delta_s: float = 10.0
    lsh_substring_bytes: int = 4
    lsh_stride_bytes: int = 8
    min_vote_score: int = 1
    retrieval_version: str = APPEARANCE_RETRIEVAL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppearanceRetrievalParams:
        return cls(
            enabled=bool(data.get("enabled", cls.enabled)),
            query_descriptors_per_frame=int(
                data.get("query_descriptors_per_frame", cls.query_descriptors_per_frame)
            ),
            top_k_per_frame=int(data.get("top_k_per_frame", cls.top_k_per_frame)),
            min_temporal_delta_s=float(
                data.get("min_temporal_delta_s", cls.min_temporal_delta_s)
            ),
            lsh_substring_bytes=int(
                data.get("lsh_substring_bytes", cls.lsh_substring_bytes)
            ),
            lsh_stride_bytes=int(data.get("lsh_stride_bytes", cls.lsh_stride_bytes)),
            min_vote_score=int(data.get("min_vote_score", cls.min_vote_score)),
            retrieval_version=str(data.get("retrieval_version", cls.retrieval_version)),
        )


@dataclass(frozen=True)
class AppearanceRetrievalIndex:
    """Inverted LSH index over a bounded ORB descriptor sample per frame."""

    frame_numbers: tuple[int, ...]
    inverted: dict[bytes, tuple[tuple[int, int], ...]]
    build_s: float


@dataclass(frozen=True)
class AppearancePairProposal:
    frame_a: int
    frame_b: int
    vote_score: int


def retrieval_policy_fingerprint(params: AppearanceRetrievalParams) -> str:
    canonical = json.dumps(params.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _descriptor_lsh_keys(
    descriptor: np.ndarray,
    *,
    substring_bytes: int,
    stride_bytes: int,
) -> tuple[bytes, ...]:
    end = 32 - substring_bytes + 1
    return tuple(
        bytes(descriptor[offset : offset + substring_bytes])
        for offset in range(0, end, stride_bytes)
    )


def _even_sample_indices(count: int, max_samples: int) -> tuple[int, ...]:
    if count <= 0:
        return tuple()
    if count <= max_samples:
        return tuple(range(count))
    step = count / max_samples
    return tuple(int(index * step) for index in range(max_samples))


def _query_descriptor_indices(
    feature: FrameFeatures,
    *,
    max_samples: int,
) -> tuple[int, ...]:
    count = len(feature.descriptors)
    if count == 0:
        return tuple()
    indices = list(_even_sample_indices(count, max_samples))
    indices.sort(key=lambda index: (feature.keypoints[index][0], feature.keypoints[index][1], index))
    return tuple(indices[:max_samples])


def build_appearance_retrieval_index(
    feature_cache: Mapping[int, FrameFeatures],
    *,
    params: AppearanceRetrievalParams,
) -> AppearanceRetrievalIndex:
    """Build a deterministic inverted index over bounded ORB descriptor samples."""
    start = time.perf_counter()
    postings: dict[bytes, list[tuple[int, int]]] = defaultdict(list)
    frame_numbers = tuple(sorted(feature_cache))

    for frame_number in frame_numbers:
        feature = feature_cache[frame_number]
        for descriptor_index in _even_sample_indices(
            len(feature.descriptors),
            params.query_descriptors_per_frame,
        ):
            descriptor = feature.descriptors[descriptor_index]
            for key in _descriptor_lsh_keys(
                descriptor,
                substring_bytes=params.lsh_substring_bytes,
                stride_bytes=params.lsh_stride_bytes,
            ):
                postings[key].append((frame_number, descriptor_index))

    inverted = {
        key: tuple(sorted(values))
        for key, values in sorted(postings.items())
    }
    return AppearanceRetrievalIndex(
        frame_numbers=frame_numbers,
        inverted=inverted,
        build_s=time.perf_counter() - start,
    )


def propose_appearance_pairs(
    feature_cache: Mapping[int, FrameFeatures],
    frames: Sequence[FrameMetrics],
    *,
    params: AppearanceRetrievalParams,
    max_pairs: int,
    excluded_pairs: set[tuple[int, int]] | None = None,
    index: AppearanceRetrievalIndex | None = None,
) -> tuple[list[tuple[int, int]], AppearanceRetrievalIndex, float]:
    """Vote cross-temporal neighbors and return bounded appearance pair proposals."""
    if not params.enabled or max_pairs <= 0 or len(frames) < 2:
        empty_index = index or AppearanceRetrievalIndex(tuple(), {}, 0.0)
        return [], empty_index, 0.0

    start = time.perf_counter()
    excluded = excluded_pairs or set()
    frame_time = {frame.frame_number: frame.time_s for frame in frames}
    query_frames = sorted(frame.frame_number for frame in frames if frame.frame_number in feature_cache)

    built_index = index or build_appearance_retrieval_index(feature_cache, params=params)
    pair_votes: Counter[tuple[int, int]] = Counter()

    for query_frame in query_frames:
        feature = feature_cache[query_frame]
        query_time = frame_time[query_frame]
        local_votes: Counter[int] = Counter()

        for descriptor_index in _query_descriptor_indices(
            feature,
            max_samples=params.query_descriptors_per_frame,
        ):
            descriptor = feature.descriptors[descriptor_index]
            for key in _descriptor_lsh_keys(
                descriptor,
                substring_bytes=params.lsh_substring_bytes,
                stride_bytes=params.lsh_stride_bytes,
            ):
                for partner_frame, _ in built_index.inverted.get(key, ()):
                    if partner_frame == query_frame:
                        continue
                    if abs(frame_time[partner_frame] - query_time) < params.min_temporal_delta_s:
                        continue
                    local_votes[partner_frame] += 1

        ranked_partners = sorted(
            (
                (partner, votes)
                for partner, votes in local_votes.items()
                if votes >= params.min_vote_score
            ),
            key=lambda item: (-item[1], item[0]),
        )
        for partner, _ in ranked_partners[: params.top_k_per_frame]:
            pair = (min(query_frame, partner), max(query_frame, partner))
            if pair in excluded:
                continue
            pair_votes[pair] += local_votes[partner]

    proposals = [
        AppearancePairProposal(frame_a=pair[0], frame_b=pair[1], vote_score=score)
        for pair, score in pair_votes.items()
    ]
    proposals.sort(key=lambda item: (-item.vote_score, item.frame_a, item.frame_b))
    selected = [
        (proposal.frame_a, proposal.frame_b)
        for proposal in proposals[:max_pairs]
    ]
    return selected, built_index, time.perf_counter() - start
