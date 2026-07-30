from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scene_recon.calibration.bank_health import (
    BankHealthReport,
    BankHealthThresholds,
    Phase3HealthReport,
    Phase3HealthThresholds,
    assess_bank_health,
    assess_phase3_health,
)
from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.geometry_candidates import candidate_rank_score
from scene_recon.calibration.health import HealthThresholds
from scene_recon.calibration.motion_windows import MotionWindow, MotionWindowResult
from scene_recon.calibration.pair_geometry import (
    PairGeometryParams,
    PairGeometryResult,
    build_pair_geometry,
    write_pair_edges_parquet,
)
from scene_recon.calibration.scan import FrameMetrics, ScanResult
from scene_recon.calibration.selector import FRAME_VARIANTS, SelectionParams, SelectionResult, select_keyframes
from scene_recon.calibration.selector import write_selection_csv


BANK_CANDIDATE_VERSION = "2.0.0"


@dataclass(frozen=True)
class BankCandidateParams:
    min_candidates: int = 40
    max_candidates: int = 80
    target_candidates: int = 60
    temporal_bins: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BankCandidateParams:
        return cls(
            min_candidates=int(data.get("min_candidates", cls.min_candidates)),
            max_candidates=int(data.get("max_candidates", cls.max_candidates)),
            target_candidates=int(data.get("target_candidates", cls.target_candidates)),
            temporal_bins=int(data.get("temporal_bins", cls.temporal_bins)),
        )


@dataclass(frozen=True)
class BankSelectionParams:
    frame_variants: tuple[int, ...] = FRAME_VARIANTS
    fallback_variant: int = 55
    temporal_bins: int = 8
    parallax_bins: int = 5
    rotvec_bins: int = 5
    transdir_bins: int = 5

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["frame_variants"] = list(self.frame_variants)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BankSelectionParams:
        variants = data.get("frame_variants", cls.frame_variants)
        return cls(
            frame_variants=tuple(int(item) for item in variants),
            fallback_variant=int(data.get("fallback_variant", cls.fallback_variant)),
            temporal_bins=int(data.get("temporal_bins", cls.temporal_bins)),
            parallax_bins=int(data.get("parallax_bins", cls.parallax_bins)),
            rotvec_bins=int(data.get("rotvec_bins", cls.rotvec_bins)),
            transdir_bins=int(data.get("transdir_bins", cls.transdir_bins)),
        )


@dataclass(frozen=True)
class CalibrationBank:
    bank_id: str
    window: MotionWindow
    pair_result: PairGeometryResult
    selection: SelectionResult
    health: BankHealthReport
    bank_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "status": self.health.status,
            "window": {
                "start_time_s": self.window.start_time_s,
                "end_time_s": self.window.end_time_s,
                "start_frame": self.window.start_frame,
                "end_frame": self.window.end_frame,
                "motion_signature": list(self.window.motion_signature),
                "score": self.window.score,
            },
            "selected_count": len(self.selection.selected_frames),
            "selected_variant": self.selection.selected_variant,
            "selection_tier": self.selection.selection_tier,
            "baseline_order": list(self.selection.baseline_order),
            "baseline_order_count": len(self.selection.baseline_order),
            "variant_candidates": [asdict(candidate) for candidate in self.selection.variant_candidates],
            "candidate_count": len(self.pair_result.candidate_frame_numbers),
            "accepted_edge_count": sum(int(edge.accepted) for edge in self.pair_result.edges),
            "health_passed": self.health.passed,
            "health": self.health.to_dict(),
            "bank_dir": str(self.bank_dir) if self.bank_dir is not None else None,
        }


@dataclass(frozen=True)
class CalibrationBanksResult:
    banks: tuple[CalibrationBank, ...]
    phase_health: Phase3HealthReport
    built_unique_selected_frames: tuple[int, ...]
    viable_unique_selected_frames: tuple[int, ...]
    elapsed_s: float
    bank_candidate_params: BankCandidateParams
    bank_selection_params: BankSelectionParams


def _frames_in_window(
    scan_frames: tuple[FrameMetrics, ...],
    window: MotionWindow,
) -> list[FrameMetrics]:
    return [
        frame
        for frame in scan_frames
        if frame.accepted
        and frame.time_s >= window.start_time_s
        and frame.time_s <= window.end_time_s
    ]


def select_bank_candidate_pool(
    window_frames: list[FrameMetrics],
    *,
    params: BankCandidateParams,
) -> tuple[int, ...]:
    if not window_frames:
        return tuple()
    target = min(params.max_candidates, max(params.min_candidates, params.target_candidates))
    if len(window_frames) <= target:
        return tuple(sorted(frame.frame_number for frame in window_frames))

    time_min = window_frames[0].time_s
    time_max = window_frames[-1].time_s
    bins: dict[int, list[FrameMetrics]] = {}
    for frame in window_frames:
        if time_max <= time_min:
            bin_idx = 0
        else:
            normalized = (frame.time_s - time_min) / (time_max - time_min)
            bin_idx = int(min(params.temporal_bins - 1, max(0, int(normalized * params.temporal_bins))))
        bins.setdefault(bin_idx, []).append(frame)

    for bin_frames in bins.values():
        bin_frames.sort(key=lambda frame: (-candidate_rank_score(frame), frame.frame_number))

    selected: list[int] = []
    per_bin = max(1, target // params.temporal_bins)
    for bin_idx in sorted(bins):
        for frame in bins[bin_idx][:per_bin]:
            if frame.frame_number not in selected:
                selected.append(frame.frame_number)

    ranked = sorted(window_frames, key=lambda frame: (-candidate_rank_score(frame), frame.frame_number))
    for frame in ranked:
        if len(selected) >= target:
            break
        if frame.frame_number not in selected:
            selected.append(frame.frame_number)

    return tuple(sorted(selected[: params.max_candidates]))


def selection_params_from_bank(params: BankSelectionParams) -> SelectionParams:
    return SelectionParams(
        frame_variants=params.frame_variants,
        fallback_variant=params.fallback_variant,
        temporal_bins=params.temporal_bins,
        parallax_bins=params.parallax_bins,
        rotvec_bins=params.rotvec_bins,
        transdir_bins=params.transdir_bins,
        min_edge_occupancy_frac=0.10,
        min_corner_occupancy_frac=0.12,
        min_pair_degree=1,
        max_bridge_frames=20,
        selection_version="3.0.0-bank",
    )


def _bank_pair_params(base: PairGeometryParams | None) -> PairGeometryParams:
    base = base or PairGeometryParams()
    return PairGeometryParams(
        temporal_offsets_s=base.temporal_offsets_s,
        offset_tolerance_s=base.offset_tolerance_s,
        max_pairs_per_frame=min(base.max_pairs_per_frame, 6),
        max_total_pairs=min(base.max_total_pairs, 600),
        scan_max_side=base.scan_max_side,
        orb_n_features=base.orb_n_features,
        orb_fast_threshold=base.orb_fast_threshold,
        ratio_threshold=base.ratio_threshold,
        use_flann_matcher=base.use_flann_matcher,
        matching_algorithm_version=base.matching_algorithm_version,
        preemptive_min_forward_matches=base.preemptive_min_forward_matches,
        pair_eval_workers=base.pair_eval_workers,
        min_spatial_bins=base.min_spatial_bins,
        ransac_reproj_threshold=base.ransac_reproj_threshold,
        ransac_confidence=base.ransac_confidence,
        min_symmetric_matches=base.min_symmetric_matches,
        min_f_inliers=base.min_f_inliers,
        min_normalized_displacement=base.min_normalized_displacement,
        homography_dominance_ratio=base.homography_dominance_ratio,
        near_duplicate_displacement=base.near_duplicate_displacement,
        ambiguous_texture_inlier_ratio=base.ambiguous_texture_inlier_ratio,
        planar_downweight_factor=base.planar_downweight_factor,
        pure_rotation_deg_threshold=base.pure_rotation_deg_threshold,
        pure_translation_displacement_threshold=base.pure_translation_displacement_threshold,
        sequential_neighbor_pairs=base.sequential_neighbor_pairs,
        appearance_enabled=False,
    )


def build_calibration_bank(
    *,
    bank_id: str,
    window: MotionWindow,
    scan: ScanResult,
    video_path: Path,
    fov_deg: float,
    fov_axis: FovAxis,
    descriptors_cache_root: Path | None = None,
    pair_params: PairGeometryParams | None = None,
    bank_candidate_params: BankCandidateParams | None = None,
    bank_selection_params: BankSelectionParams | None = None,
    bank_health_thresholds: BankHealthThresholds | None = None,
    synthetic: bool = False,
    bank_dir: Path | None = None,
) -> CalibrationBank:
    bank_candidate_params = bank_candidate_params or BankCandidateParams()
    bank_selection_params = bank_selection_params or BankSelectionParams()
    bank_health_thresholds = bank_health_thresholds or BankHealthThresholds()
    if synthetic:
        bank_health_thresholds = BankHealthThresholds(
            min_selected_frames=12,
            synthetic_min_selected_frames=8,
            min_dominant_component_fraction=0.55,
            min_median_parallax=0.001,
            min_motion_diversity=0.03,
            min_accepted_edges=4,
            max_near_duplicate_fraction=0.35,
            min_boundary_coverage=0.05,
            min_rotation_axis_diversity_deg=5.0,
            min_translation_direction_diversity_deg=5.0,
        )
    pair_params = _bank_pair_params(pair_params)
    from scene_recon.calibration.geometry_candidates import GeometryCandidateParams

    bank_geometry_params = GeometryCandidateParams(
        target_candidates=bank_candidate_params.target_candidates,
        min_candidates=bank_candidate_params.min_candidates,
        max_candidates=bank_candidate_params.max_candidates,
        hard_cap_candidates=bank_candidate_params.max_candidates,
        temporal_bins=bank_candidate_params.temporal_bins,
        min_graph_component_fraction=0.80 if not synthetic else 0.55,
        expansion_batch_size=20,
    )

    window_frames = _frames_in_window(scan.frames, window)
    candidate_pool = select_bank_candidate_pool(window_frames, params=bank_candidate_params)
    window_frame_numbers = frozenset(frame.frame_number for frame in window_frames)

    pair_result = build_pair_geometry(
        scan,
        video_path=video_path,
        params=pair_params,
        candidate_params=bank_geometry_params,
        fov_deg=fov_deg,
        fov_axis=fov_axis,
        descriptors_cache_root=descriptors_cache_root,
        accepted_frame_numbers=window_frame_numbers,
        initial_pool=candidate_pool,
    )

    selection_health = HealthThresholds(
        min_accepted_scan_frames=8 if synthetic else 20,
        min_accepted_edges=4 if synthetic else 8,
        min_graph_component_fraction=0.75 if synthetic else 0.85,
        min_median_parallax=0.001 if synthetic else 0.002,
        min_selected_frames=bank_health_thresholds.synthetic_min_selected_frames
        if synthetic
        else bank_health_thresholds.min_selected_frames,
        max_pure_rotation_fraction=0.9,
        max_pure_translation_fraction=0.9,
    )
    selection = select_keyframes(
        scan.frames,
        pair_result,
        params=selection_params_from_bank(bank_selection_params),
        health_thresholds=selection_health,
        enforce_health=False,
        variant_min_selected=bank_health_thresholds.synthetic_min_selected_frames
        if synthetic
        else bank_health_thresholds.min_selected_frames,
    )

    health = assess_bank_health(
        bank_id=bank_id,
        window=window,
        scan_frames=scan.frames,
        pair_result=pair_result,
        selected_frames=selection.selected_frames,
        selected_variant=selection.selected_variant,
        selection_tier=selection.selection_tier,
        thresholds=bank_health_thresholds,
        synthetic=synthetic,
    )

    if bank_dir is not None:
        bank_dir.mkdir(parents=True, exist_ok=True)
        write_pair_edges_parquet(bank_dir / "pair_edges.parquet", pair_result.edges)
        write_selection_csv(bank_dir / "selection.csv", selection.rows)
        from scene_recon.calibration.paths import write_json_atomic

        write_json_atomic(bank_dir / "health.json", health.to_dict())

    return CalibrationBank(
        bank_id=bank_id,
        window=window,
        pair_result=pair_result,
        selection=selection,
        health=health,
        bank_dir=bank_dir,
    )


def build_calibration_banks(
    scan: ScanResult,
    window_result: MotionWindowResult,
    *,
    video_path: Path,
    fov_deg: float,
    fov_axis: FovAxis = FovAxis.HORIZONTAL,
    descriptors_cache_root: Path | None = None,
    banks_root: Path | None = None,
    pair_params: PairGeometryParams | None = None,
    bank_candidate_params: BankCandidateParams | None = None,
    bank_selection_params: BankSelectionParams | None = None,
    bank_health_thresholds: BankHealthThresholds | None = None,
    phase_health_thresholds: Phase3HealthThresholds | None = None,
    synthetic: bool = False,
) -> CalibrationBanksResult:
    start = time.perf_counter()
    bank_candidate_params = bank_candidate_params or BankCandidateParams()
    bank_selection_params = bank_selection_params or BankSelectionParams()
    banks: list[CalibrationBank] = []

    for index, window in enumerate(window_result.selected_windows):
        bank_id = f"bank_{index + 1:02d}"
        bank_dir = banks_root / bank_id if banks_root is not None else None
        banks.append(
            build_calibration_bank(
                bank_id=bank_id,
                window=window,
                scan=scan,
                video_path=video_path,
                fov_deg=fov_deg,
                fov_axis=fov_axis,
                descriptors_cache_root=descriptors_cache_root,
                pair_params=pair_params,
                bank_candidate_params=bank_candidate_params,
                bank_selection_params=bank_selection_params,
                bank_health_thresholds=bank_health_thresholds,
                synthetic=synthetic,
                bank_dir=bank_dir,
            )
        )

    built_unique_selected = sorted(
        {
            frame
            for bank in banks
            for frame in bank.selection.selected_frames
        }
    )
    viable_unique_selected = sorted(
        {
            frame
            for bank in banks
            if bank.health.passed
            for frame in bank.selection.selected_frames
        }
    )

    phase_health = assess_phase3_health(
        tuple(bank.health for bank in banks),
        built_unique_frame_count=len(built_unique_selected),
        viable_unique_frame_count=len(viable_unique_selected),
        thresholds=phase_health_thresholds,
    )

    return CalibrationBanksResult(
        banks=tuple(banks),
        phase_health=phase_health,
        built_unique_selected_frames=tuple(built_unique_selected),
        viable_unique_selected_frames=tuple(viable_unique_selected),
        elapsed_s=time.perf_counter() - start,
        bank_candidate_params=bank_candidate_params,
        bank_selection_params=bank_selection_params,
    )


def write_calibration_banks_json(path: Path, result: CalibrationBanksResult) -> None:
    from scene_recon.calibration.paths import write_json_atomic

    built_ids = [bank.bank_id for bank in result.banks]
    viable_ids = [bank.bank_id for bank in result.banks if bank.health.passed]
    payload = {
        "schema": "calibration_banks",
        "version": "3",
        "built_bank_count": len(result.banks),
        "viable_bank_count": len(viable_ids),
        "failed_bank_count": len(result.banks) - len(viable_ids),
        "built_bank_ids": built_ids,
        "viable_bank_ids": viable_ids,
        "phase_health_passed": result.phase_health.passed,
        "phase_health": result.phase_health.to_dict(),
        "built_unique_frame_count": len(result.built_unique_selected_frames),
        "viable_unique_frame_count": len(result.viable_unique_selected_frames),
        "built_unique_selected_frames": list(result.built_unique_selected_frames),
        "viable_unique_selected_frames": list(result.viable_unique_selected_frames),
        "bank_candidate_params": result.bank_candidate_params.to_dict(),
        "bank_selection_params": result.bank_selection_params.to_dict(),
        "banks": [bank.to_dict() for bank in result.banks],
        "elapsed_s": result.elapsed_s,
    }
    write_json_atomic(path, payload)
