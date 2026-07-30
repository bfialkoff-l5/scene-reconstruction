from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from scene_recon.calibration.banks import (
    BankCandidateParams,
    BankSelectionParams,
    CalibrationBanksResult,
    build_calibration_banks,
    write_calibration_banks_json,
)
from scene_recon.calibration.bank_health import Phase3HealthThresholds
from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.motion_cache import run_cached_motion_timeline
from scene_recon.calibration.motion_timeline import MotionTimelineParams, MotionTimelineResult
from scene_recon.calibration.motion_windows import MotionWindowParams, MotionWindowResult
from scene_recon.calibration.motion_windows import enumerate_motion_windows
from scene_recon.calibration.pair_geometry import PairGeometryParams
from scene_recon.calibration.paths import (
    affine_residual_motion_map_png,
    bank_feature_heatmaps_png,
    bank_match_graphs_png,
    bank_motion_diversity_png,
    banks_dir,
    calibration_banks_json,
    calibration_report_dir,
    descriptors_cache_dir,
    frames_csv,
    flow_motion_timeline_png,
    internal_dir,
    motion_timeline_cache_dir,
    previews_dir,
    scan_cache_dir,
    selected_motion_windows_png,
    summary_json,
    write_json_atomic,
)
from scene_recon.calibration.previews import write_viable_bank_previews, write_viable_frames_csv
from scene_recon.calibration.scan import SCANNER_SCHEMA_VERSION, SCANNER_VERSION, ScanParams, ScanResult
from scene_recon.calibration.scan_cache import run_cached_scan


def write_flow_motion_timeline_png(
    path: Path,
    timeline: MotionTimelineResult,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not timeline.intervals:
        figure, axis = plt.subplots(figsize=(12, 4))
        axis.set_title("Optical-flow motion timeline (empty)")
        figure.savefig(path, dpi=150)
        plt.close(figure)
        return path

    times = [0.5 * (interval.start_time_s + interval.end_time_s) for interval in timeline.intervals]
    flow_rms = [interval.flow_rms for interval in timeline.intervals]
    residual = [interval.residual_flow_rms for interval in timeline.intervals]
    rotation = [interval.rotation_deg for interval in timeline.intervals]

    figure, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(times, flow_rms, color="#1f77b4", linewidth=1.2)
    axes[0].set_ylabel("Flow RMS")
    axes[0].set_title("Video-only Farneback motion timeline")

    axes[1].plot(times, residual, color="#ff7f0e", linewidth=1.2)
    axes[1].set_ylabel("Residual RMS")

    axes[2].plot(times, rotation, color="#2ca02c", linewidth=1.2)
    axes[2].set_ylabel("Rotation (deg)")
    axes[2].set_xlabel("Time (s)")

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_selected_motion_windows_png(
    path: Path,
    timeline: MotionTimelineResult,
    window_result: MotionWindowResult,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 4))
    if timeline.intervals:
        times = [0.5 * (interval.start_time_s + interval.end_time_s) for interval in timeline.intervals]
        scores = [interval.flow_rms for interval in timeline.intervals]
        axis.plot(times, scores, color="#cccccc", linewidth=1.0, label="flow RMS")

    for window in window_result.windows:
        color = "#2ca02c" if window.selected else "#d62728"
        alpha = 0.35 if window.selected else 0.15
        axis.axvspan(window.start_time_s, window.end_time_s, color=color, alpha=alpha)

    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Motion proxy")
    axis.set_title("Selected motion windows (green) vs rejected (red)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_affine_residual_motion_map_png(
    path: Path,
    timeline: MotionTimelineResult,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not timeline.intervals:
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.set_title("Affine residual motion map (empty)")
        figure.savefig(path, dpi=150)
        plt.close(figure)
        return path

    tx = np.array([interval.affine_tx for interval in timeline.intervals], dtype=np.float64)
    ty = np.array([interval.affine_ty for interval in timeline.intervals], dtype=np.float64)
    residual = np.array([interval.residual_flow_rms for interval in timeline.intervals], dtype=np.float64)
    times = np.array(
        [0.5 * (interval.start_time_s + interval.end_time_s) for interval in timeline.intervals],
        dtype=np.float64,
    )

    figure, axis = plt.subplots(figsize=(8, 6))
    scatter = axis.scatter(tx, ty, c=residual, cmap="viridis", s=30 + 80 * (residual / max(residual.max(), 1e-6)))
    axis.set_xlabel("Affine translation X (px)")
    axis.set_ylabel("Affine translation Y (px)")
    axis.set_title("Affine translation map colored by residual flow RMS")
    figure.colorbar(scatter, ax=axis, label="Residual RMS")
    axis.annotate(
        f"t=[{times[0]:.1f}, {times[-1]:.1f}]s",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        va="top",
        fontsize=8,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_bank_match_graphs_png(path: Path, banks_result: CalibrationBanksResult) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bank_count = len(banks_result.banks)
    if bank_count == 0:
        figure, axis = plt.subplots(figsize=(8, 3))
        axis.set_title("Bank match graphs (none)")
        figure.savefig(path, dpi=150)
        plt.close(figure)
        return path

    cols = min(3, bank_count)
    rows = int(np.ceil(bank_count / cols))
    figure, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
    axes_array = np.atleast_1d(axes).ravel()

    for index, bank in enumerate(banks_result.banks):
        axis = axes_array[index]
        selected = set(bank.selection.selected_frames)
        for edge in bank.pair_result.edges:
            if edge.frame_a not in selected or edge.frame_b not in selected:
                continue
            color = "#2ca02c" if edge.accepted else "#d62728"
            axis.plot(
                [edge.frame_a, edge.frame_b],
                [edge.frame_a, edge.frame_b],
                color=color,
                alpha=0.3,
                linewidth=0.6,
            )
        axis.scatter(sorted(selected), sorted(selected), s=6, color="#1f77b4", alpha=0.5)
        health_label = "healthy" if bank.health.passed else "unhealthy"
        axis.set_title(f"{bank.bank_id} ({health_label}, n={len(selected)})")
        axis.set_xlabel("Frame A")
        axis.set_ylabel("Frame B")

    for axis in axes_array[bank_count:]:
        axis.axis("off")

    figure.suptitle("Per-bank local match graphs")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_bank_feature_heatmaps_png(
    path: Path,
    banks_result: CalibrationBanksResult,
    scan_frames: tuple[Any, ...],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    scan_by_number = {frame.frame_number: frame for frame in scan_frames}
    bank_count = len(banks_result.banks)
    cols = min(3, max(bank_count, 1))
    rows = int(np.ceil(max(bank_count, 1) / cols))
    figure, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes_array = np.atleast_1d(axes).ravel()

    for index, bank in enumerate(banks_result.banks):
        axis = axes_array[index]
        heatmap = np.zeros((8, 8), dtype=np.float64)
        for frame_number in bank.selection.selected_frames:
            frame = scan_by_number.get(frame_number)
            if frame is None:
                continue
            occupied = frame.occupancy.occupied
            for row_idx, row in enumerate(occupied):
                for col_idx, cell in enumerate(row):
                    if cell:
                        heatmap[row_idx, col_idx] += 1.0
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        axis.imshow(heatmap, origin="upper", cmap="hot", vmin=0, vmax=1)
        axis.set_title(bank.bank_id)
        axis.set_xticks([])
        axis.set_yticks([])

    for axis in axes_array[bank_count:]:
        axis.axis("off")

    figure.suptitle("Selected feature occupancy heatmaps per bank")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_bank_motion_diversity_png(path: Path, banks_result: CalibrationBanksResult) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    if not banks_result.banks:
        axis.set_title("Bank motion diversity (none)")
        figure.savefig(path, dpi=150)
        plt.close(figure)
        return path

    labels = []
    diversity = []
    colors = []
    for bank in banks_result.banks:
        labels.append(bank.bank_id)
        diversity.append(bank.health.motion_diversity)
        if bank.health.passed:
            colors.append("#2ca02c")
        else:
            colors.append("#d62728")

    x = np.arange(len(labels))
    axis.bar(x, diversity, color=colors, alpha=0.85)
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=30, ha="right")
    axis.set_ylabel("Motion diversity score")
    axis.set_title("Bank motion diversity and health")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def run_phase3_motion_banks(
    *,
    video_path: Path,
    width: int,
    height: int,
    run_dir: Path,
    fov_deg: float = 73.7,
    fov_axis: FovAxis = FovAxis.HORIZONTAL,
    scan_params: ScanParams | None = None,
    motion_params: MotionTimelineParams | None = None,
    window_params: MotionWindowParams | None = None,
    pair_params: PairGeometryParams | None = None,
    bank_candidate_params: BankCandidateParams | None = None,
    bank_selection_params: BankSelectionParams | None = None,
    phase_health_thresholds: Phase3HealthThresholds | None = None,
    slug_cache_dir: Path | None = None,
    synthetic: bool = False,
) -> dict[str, Any]:
    scan_params = scan_params or ScanParams()
    motion_params = motion_params or MotionTimelineParams()
    window_params = window_params or MotionWindowParams()
    internal_root = internal_dir(run_dir)
    report_dir = calibration_report_dir(internal_root)
    cache_root = slug_cache_dir or run_dir.parent.parent

    pipeline_start = time.perf_counter()
    stage_timings: dict[str, float] = {}

    scan_start = time.perf_counter()
    scan_result = run_cached_scan(
        video_path,
        width=width,
        height=height,
        cache_root=scan_cache_dir(cache_root),
        params=scan_params,
    )
    stage_timings["scan_s"] = time.perf_counter() - scan_start

    timeline_start = time.perf_counter()
    timeline = run_cached_motion_timeline(
        video_path,
        width=width,
        height=height,
        cache_root=motion_timeline_cache_dir(cache_root),
        params=motion_params,
    )
    stage_timings["motion_timeline_s"] = time.perf_counter() - timeline_start

    window_start = time.perf_counter()
    window_result = enumerate_motion_windows(timeline, scan_result.frames, params=window_params)
    stage_timings["motion_windows_s"] = time.perf_counter() - window_start

    banks_start = time.perf_counter()
    banks_result = build_calibration_banks(
        scan_result,
        window_result,
        video_path=video_path,
        fov_deg=fov_deg,
        fov_axis=fov_axis,
        descriptors_cache_root=descriptors_cache_dir(cache_root),
        banks_root=banks_dir(internal_root),
        pair_params=pair_params,
        bank_candidate_params=bank_candidate_params,
        bank_selection_params=bank_selection_params,
        phase_health_thresholds=phase_health_thresholds,
        synthetic=synthetic,
    )
    stage_timings["banks_s"] = time.perf_counter() - banks_start
    write_calibration_banks_json(calibration_banks_json(internal_root), banks_result)

    preview_start = time.perf_counter()
    viable_frames_path = write_viable_frames_csv(frames_csv(run_dir), scan_result, banks_result)
    preview_artifacts = write_viable_bank_previews(
        previews_dir(run_dir),
        video_path=video_path,
        scan_result=scan_result,
        banks_result=banks_result,
    )
    stage_timings["previews_s"] = time.perf_counter() - preview_start

    diagnostic_artifacts = {
        "flow_motion_timeline_png": write_flow_motion_timeline_png(
            flow_motion_timeline_png(report_dir),
            timeline,
        ),
        "selected_motion_windows_png": write_selected_motion_windows_png(
            selected_motion_windows_png(report_dir),
            timeline,
            window_result,
        ),
        "affine_residual_motion_map_png": write_affine_residual_motion_map_png(
            affine_residual_motion_map_png(report_dir),
            timeline,
        ),
        "bank_match_graphs_png": write_bank_match_graphs_png(
            bank_match_graphs_png(report_dir),
            banks_result,
        ),
        "bank_feature_heatmaps_png": write_bank_feature_heatmaps_png(
            bank_feature_heatmaps_png(report_dir),
            banks_result,
            scan_result.frames,
        ),
        "bank_motion_diversity_png": write_bank_motion_diversity_png(
            bank_motion_diversity_png(report_dir),
            banks_result,
        ),
    }

    bank_summaries = []
    for bank in banks_result.banks:
        bank_summary = bank.to_dict()
        bank_summary.pop("bank_dir", None)
        bank_summaries.append(bank_summary)

    manifest = {
        "schema": "calibration_phase3_summary",
        "scanner_version": SCANNER_VERSION,
        "scanner_schema_version": SCANNER_SCHEMA_VERSION,
        "video_path": str(video_path),
        "video_sha256": scan_result.video_sha256,
        "width": width,
        "height": height,
        "fov_deg": fov_deg,
        "fov_axis": fov_axis.value,
        "scan_params": scan_params.to_dict(),
        "motion_params": motion_params.to_dict(),
        "window_params": window_params.to_dict(),
        "motion_timeline_cache_hit": timeline.cache_hit,
        "motion_interval_count": len(timeline.intervals),
        "motion_window_count": len(window_result.windows),
        "selected_window_count": len(window_result.selected_windows),
        "bank_count": len(banks_result.banks),
        "viable_bank_count": banks_result.phase_health.viable_bank_count,
        "failed_bank_count": banks_result.phase_health.failed_bank_count,
        "phase_health_passed": banks_result.phase_health.passed,
        "phase_health": banks_result.phase_health.to_dict(),
        "built_unique_selected_frames": len(banks_result.built_unique_selected_frames),
        "viable_unique_selected_frames": len(banks_result.viable_unique_selected_frames),
        "stage_timings": stage_timings,
        "banks_elapsed_s": banks_result.elapsed_s,
        "pipeline_elapsed_s": time.perf_counter() - pipeline_start,
        "banks": bank_summaries,
        "outputs": {
            "frames_csv": viable_frames_path.relative_to(run_dir).as_posix(),
            "selected_frames_video": (
                preview_artifacts["selected_frames_video"].relative_to(run_dir).as_posix()
                if "selected_frames_video" in preview_artifacts
                else None
            ),
            "contact_sheets": [
                path.relative_to(run_dir).as_posix()
                for key, path in sorted(preview_artifacts.items())
                if key.endswith("_contact_sheet")
            ],
        },
    }
    manifest_path = summary_json(run_dir)
    write_json_atomic(manifest_path, manifest)
    artifacts = {
        **diagnostic_artifacts,
        **preview_artifacts,
        "summary_json": manifest_path,
        "phase3_motion_banks_manifest_json": manifest_path,
        "frames_csv": viable_frames_path,
        "calibration_banks_json": calibration_banks_json(internal_root),
    }
    artifacts["run_dir"] = run_dir
    return {
        "artifacts": artifacts,
        "scan_result": scan_result,
        "timeline": timeline,
        "window_result": window_result,
        "banks_result": banks_result,
        "manifest": manifest,
    }
