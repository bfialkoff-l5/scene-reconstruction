from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.health import HealthReport
from scene_recon.calibration.pair_geometry import PairEdge, PairGeometryParams, PairGeometryResult
from scene_recon.calibration.pair_geometry_cache import run_cached_pair_geometry
from scene_recon.calibration.pair_synthetic import write_phase3_evidence_video
from scene_recon.calibration.paths import (
    calibration_report_dir,
    descriptors_cache_dir,
    diversity_coverage_png,
    geometry_distributions_png,
    pair_edges_parquet,
    pair_geometry_cache_dir,
    pair_graph_png,
    pair_health_json,
    phase3_evidence_run_dir,
    scan_cache_dir,
    scan_csv,
    selected_feature_heatmap_png,
    selected_timeline_png,
    selection_csv,
    write_json_atomic,
)
from scene_recon.calibration.scan import SCANNER_SCHEMA_VERSION, SCANNER_VERSION, ScanParams
from scene_recon.calibration.scan_cache import run_cached_scan
from scene_recon.calibration.scan import scan_rows_to_csv, write_csv_atomic
from scene_recon.calibration.schema import SCAN_CSV_COLUMNS
from scene_recon.calibration.selector import SelectionParams, SelectionResult, select_keyframes, write_selection_csv


def write_pair_graph_png(
    path: Path,
    scan_frames: tuple[Any, ...],
    edges: tuple[PairEdge, ...],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    times = {frame.frame_number: frame.time_s for frame in scan_frames}
    figure, axis = plt.subplots(figsize=(12, 4))
    for edge in edges:
        if edge.frame_a not in times or edge.frame_b not in times:
            continue
        color = "#2ca02c" if edge.accepted else "#d62728"
        axis.plot(
            [times[edge.frame_a], times[edge.frame_b]],
            [edge.frame_a, edge.frame_b],
            color=color,
            alpha=0.25 if edge.accepted else 0.12,
            linewidth=0.8,
        )
    frame_numbers = [frame.frame_number for frame in scan_frames if frame.accepted]
    frame_times = [frame.time_s for frame in scan_frames if frame.accepted]
    axis.scatter(frame_times, frame_numbers, s=8, color="#1f77b4", alpha=0.5)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Frame number")
    axis.set_title("Temporal pair graph")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_geometry_distributions_png(path: Path, edges: tuple[PairEdge, ...]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    accepted = [edge for edge in edges if edge.accepted]
    rejected = [edge for edge in edges if not edge.accepted]
    figure, axes = plt.subplots(2, 2, figsize=(10, 8))

    def _hist(axis: Any, values_a: list[float], values_b: list[float], title: str) -> None:
        if values_a:
            axis.hist(values_a, bins=20, alpha=0.7, color="#2ca02c", label="accepted")
        if values_b:
            axis.hist(values_b, bins=20, alpha=0.5, color="#d62728", label="rejected")
        axis.set_title(title)
        axis.legend(fontsize=8)

    _hist(
        axes[0, 0],
        [float(edge.f_inliers) for edge in accepted],
        [float(edge.f_inliers) for edge in rejected],
        "Fundamental inliers",
    )
    _hist(
        axes[0, 1],
        [edge.rotation_deg for edge in accepted],
        [edge.rotation_deg for edge in rejected],
        "Rotation proxy (deg)",
    )
    _hist(
        axes[1, 0],
        [edge.median_normalized_displacement for edge in accepted],
        [edge.median_normalized_displacement for edge in rejected],
        "Normalized displacement",
    )
    _hist(
        axes[1, 1],
        [edge.homography_ratio for edge in accepted],
        [edge.homography_ratio for edge in rejected],
        "Homography dominance",
    )
    figure.suptitle("Pair geometry distributions")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_selected_timeline_png(
    path: Path,
    scan_frames: tuple[Any, ...],
    selection: SelectionResult,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = {row.frame_number for row in selection.rows if row.selected}
    times = [frame.time_s for frame in scan_frames]
    accepted = [1.0 if frame.accepted else 0.0 for frame in scan_frames]
    selected_mask = [1.0 if frame.frame_number in selected else 0.0 for frame in scan_frames]

    figure, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].fill_between(times, accepted, step="mid", color="#c7c7c7", alpha=0.5)
    axes[0].set_ylabel("Scan pass")
    axes[0].set_ylim(-0.05, 1.15)
    axes[1].fill_between(times, selected_mask, step="mid", color="#2ca02c", alpha=0.45)
    axes[1].set_ylabel("Selected")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylim(-0.05, 1.15)
    figure.suptitle("Selected frames over video timeline")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_selected_feature_heatmap_png(
    path: Path,
    pair_result: PairGeometryResult,
    selection: SelectionResult,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = set(selection.selected_frames)
    bins = 32
    heatmap = np.zeros((bins, bins), dtype=np.float64)
    for features in pair_result.frame_features:
        if features.frame_number not in selected:
            continue
        cell_w = features.width / bins
        cell_h = features.height / bins
        for x, y in features.keypoints:
            row = min(bins - 1, max(0, int(y / cell_h)))
            col = min(bins - 1, max(0, int(x / cell_w)))
            heatmap[row, col] += 1.0

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(heatmap, cmap="magma", origin="upper")
    axis.set_title("Selected feature density")
    axis.set_xlabel("Image x bins")
    axis.set_ylabel("Image y bins")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_diversity_coverage_png(
    path: Path,
    scan_frames: tuple[Any, ...],
    pair_result: PairGeometryResult,
    selection: SelectionResult,
    *,
    selection_params: SelectionParams,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    from scene_recon.calibration.selector import _frame_edge_stats, _bin_index

    selected = set(selection.selected_frames)
    edge_stats = _frame_edge_stats(pair_result.edges)
    accepted = [frame for frame in scan_frames if frame.frame_number in selected]
    rotation_values = [edge_stats.get(frame.frame_number, {}).get("rotation", 0.0) for frame in accepted]
    parallax_values = [edge_stats.get(frame.frame_number, {}).get("parallax", 0.0) for frame in accepted]
    rotation_min, rotation_max = min(rotation_values), max(rotation_values)
    parallax_min, parallax_max = min(parallax_values), max(parallax_values)

    rotation_hist = defaultdict(int)
    parallax_hist = defaultdict(int)
    for frame in accepted:
        rotation_bin = _bin_index(
            edge_stats.get(frame.frame_number, {}).get("rotation", 0.0),
            rotation_min,
            rotation_max,
            selection_params.rotvec_bins,
        )
        parallax_bin = _bin_index(
            edge_stats.get(frame.frame_number, {}).get("parallax", 0.0),
            parallax_min,
            parallax_max,
            selection_params.parallax_bins,
        )
        rotation_hist[rotation_bin] += 1
        parallax_hist[parallax_bin] += 1

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(list(sorted(rotation_hist)), [rotation_hist[key] for key in sorted(rotation_hist)])
    axes[0].set_title("Rotation bins")
    axes[0].set_xlabel("Bin")
    axes[0].set_ylabel("Selected frames")
    axes[1].bar(list(sorted(parallax_hist)), [parallax_hist[key] for key in sorted(parallax_hist)])
    axes[1].set_title("Parallax bins")
    axes[1].set_xlabel("Bin")
    figure.suptitle("Selected diversity coverage")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_pair_report_artifacts(
    report_dir: Path,
    *,
    scan_frames: tuple[Any, ...],
    pair_result: PairGeometryResult,
    selection: SelectionResult,
    health: HealthReport,
    selection_params: SelectionParams,
) -> dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "pair_graph_png": write_pair_graph_png(pair_graph_png(report_dir), scan_frames, pair_result.edges),
        "geometry_distributions_png": write_geometry_distributions_png(
            geometry_distributions_png(report_dir),
            pair_result.edges,
        ),
        "selected_timeline_png": write_selected_timeline_png(
            selected_timeline_png(report_dir),
            scan_frames,
            selection,
        ),
        "selected_feature_heatmap_png": write_selected_feature_heatmap_png(
            selected_feature_heatmap_png(report_dir),
            pair_result,
            selection,
        ),
        "diversity_coverage_png": write_diversity_coverage_png(
            diversity_coverage_png(report_dir),
            scan_frames,
            pair_result,
            selection,
            selection_params=selection_params,
        ),
    }
    health_path = pair_health_json(report_dir)
    write_json_atomic(health_path, health.to_dict())
    artifacts["pair_health_json"] = health_path
    return artifacts


def generate_phase3_motion_banks_evidence(
    report_dir: Path | None = None,
    *,
    data_root: Path | None = None,
    run_ts: str | None = None,
    video_path: Path | None = None,
    width: int = 640,
    height: int = 480,
    scan_params: ScanParams | None = None,
    fov_deg: float = 73.7,
    fov_axis: FovAxis = FovAxis.HORIZONTAL,
    synthetic: bool = False,
) -> dict[str, Path]:
    from scene_recon.calibration.bank_evidence import run_phase3_motion_banks
    from scene_recon.calibration.bank_health import Phase3HealthThresholds
    from scene_recon.calibration.banks import BankCandidateParams, BankSelectionParams
    from scene_recon.calibration.motion_timeline import MotionTimelineParams
    from scene_recon.calibration.motion_windows import MotionWindowParams
    from scene_recon.calibration.pair_geometry import PairGeometryParams
    from scene_recon.calibration.pair_synthetic import write_phase3_evidence_video

    scan_params = scan_params or ScanParams(
        min_sharpness=0.05,
        min_features=15,
        min_occupancy_frac=0.15,
        min_edge_occupancy_frac=0.10,
        min_corner_occupancy_frac=0.15,
    )
    motion_params = MotionTimelineParams(sample_hz=10.0, max_side=320 if synthetic else 384)
    window_params = MotionWindowParams(
        window_s=3.0 if synthetic else 6.0,
        hop_s=1.5 if synthetic else 3.0,
        min_windows=2 if synthetic else 8,
        max_windows=4 if synthetic else 12,
    )
    pair_params = PairGeometryParams(
        temporal_offsets_s=(0.5, 1.0),
        min_symmetric_matches=15 if synthetic else 20,
        min_f_inliers=8 if synthetic else 12,
        min_normalized_displacement=0.001,
    )
    bank_candidate_params = BankCandidateParams(
        min_candidates=15 if synthetic else 40,
        max_candidates=30 if synthetic else 80,
        target_candidates=20 if synthetic else 60,
    )
    bank_selection_params = BankSelectionParams(
        frame_variants=(10, 15, 20) if synthetic else (20, 30, 55),
        fallback_variant=20 if synthetic else 55,
    )
    phase_health_thresholds = Phase3HealthThresholds(
        min_viable_banks=1 if synthetic else 3,
        target_viable_banks=2 if synthetic else 5,
        min_signature_separation=0.05 if synthetic else 0.12,
    )

    if report_dir is None:
        if data_root is None:
            raise ValueError("report_dir or data_root is required")
        run_dir = phase3_evidence_run_dir(data_root, run_ts)
        report_dir = calibration_report_dir(run_dir)
        slug_dir_path = run_dir.parent.parent
    else:
        run_dir = report_dir.parent
        slug_dir_path = run_dir

    if video_path is None:
        from scene_recon.calibration.paths import internal_dir

        video_path = internal_dir(run_dir) / "phase3_evidence.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        if synthetic:
            from scene_recon.calibration.motion_synthetic import write_mixed_motion_video

            write_mixed_motion_video(video_path, width=width, height=height, fps=30.0)
        else:
            from scene_recon.calibration.pair_synthetic import write_phase3_evidence_video

            write_phase3_evidence_video(video_path, width=width, height=height)

    result = run_phase3_motion_banks(
        video_path=video_path,
        width=width,
        height=height,
        run_dir=run_dir,
        fov_deg=fov_deg,
        fov_axis=fov_axis,
        scan_params=scan_params,
        motion_params=motion_params,
        window_params=window_params,
        pair_params=pair_params,
        bank_candidate_params=bank_candidate_params,
        bank_selection_params=bank_selection_params,
        phase_health_thresholds=phase_health_thresholds,
        slug_cache_dir=slug_dir_path,
        synthetic=synthetic,
    )
    return result["artifacts"]


PHASE3_0088_SLUG = "0088_20260122_eitan_1"
PHASE3_0088_FOV_DEG = 73.7


def generate_phase3_0088_blind_evidence(
    data_root: Path | None = None,
    *,
    evidence_root: Path | None = None,
    run_ts: str | None = None,
    fov_deg: float = PHASE3_0088_FOV_DEG,
    fov_axis: FovAxis = FovAxis.HORIZONTAL,
) -> dict[str, Path]:
    """Pose-blind Phase 3 evidence for the 0088 flight using video + nominal FOV only."""
    from scene_recon.calibration.bank_evidence import run_phase3_motion_banks
    from scene_recon.calibration.datum import CalibrationDataset
    from scene_recon.calibration.paths import run_dir, slug_dir, stamp_run_ts

    configured_root = data_root or Path(os.environ.get("DATA_ROOT", "/data"))
    resolved_root = Path(configured_root).resolve()
    dataset = CalibrationDataset.from_slug(resolved_root, PHASE3_0088_SLUG)
    width, height = dataset.frame_size()
    writable_root = Path(evidence_root).resolve() if evidence_root is not None else resolved_root
    slug_path = slug_dir(writable_root, PHASE3_0088_SLUG)
    run_dir_path = run_dir(slug_path, run_ts or stamp_run_ts())

    result = run_phase3_motion_banks(
        video_path=dataset.video,
        width=width,
        height=height,
        run_dir=run_dir_path,
        fov_deg=fov_deg,
        fov_axis=fov_axis,
        slug_cache_dir=slug_path,
        synthetic=False,
    )
    artifacts = result["artifacts"]
    from scene_recon.calibration.paths import summary_json

    manifest_path = summary_json(run_dir_path)
    manifest = dict(result["manifest"])
    manifest.update(
        {
            "slug": PHASE3_0088_SLUG,
            "pose_blind": True,
            "intrinsic_k_used": False,
        }
    )
    write_json_atomic(manifest_path, manifest)
    artifacts["summary_json"] = manifest_path
    artifacts["phase3_0088_blind_manifest_json"] = manifest_path
    artifacts["run_dir"] = run_dir_path
    return artifacts
