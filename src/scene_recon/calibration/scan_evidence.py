from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from scene_recon.calibration.paths import (
    calibration_report_dir,
    feature_occupancy_examples_png,
    phase2_evidence_run_dir,
    scan_csv,
    scan_reject_reasons_png,
    scan_cache_dir,
    video_scan_timeline_png,
    write_json_atomic,
)
from scene_recon.calibration.scan import (
    SCANNER_SCHEMA_VERSION,
    SCANNER_VERSION,
    FrameMetrics,
    OccupancyGrid,
    ScanParams,
    ScanResult,
    analyze_frame,
    scan_rows_to_csv,
    write_csv_atomic,
)
from scene_recon.calibration.scan_cache import run_cached_scan
from scene_recon.calibration.scan_synthetic import write_phase2_evidence_video
from scene_recon.calibration.schema import SCAN_CSV_COLUMNS


def _read_frame(video_path: Path, frame_number: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"cannot read frame {frame_number} from {video_path}")
        return frame
    finally:
        capture.release()


def _occupancy_image(grid: OccupancyGrid) -> np.ndarray:
    return np.array([[int(cell) for cell in row] for row in grid.occupied], dtype=float)


def write_video_scan_timeline_png(path: Path, frames: list[FrameMetrics] | tuple[FrameMetrics, ...]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_numbers = [frame.frame_number for frame in frames]
    sharpness = [frame.sharpness for frame in frames]
    motion_blur = [frame.motion_blur for frame in frames]
    occupancy = [frame.occupancy.occupancy_frac() for frame in frames]
    brightness = [frame.brightness for frame in frames]
    underexposure = [frame.underexposure for frame in frames]
    saturation = [frame.saturation for frame in frames]
    accepted = [1.0 if frame.accepted else 0.0 for frame in frames]

    figure, axes = plt.subplots(6, 1, figsize=(12, 11), sharex=True)

    axes[0].plot(frame_numbers, sharpness, color="#1f77b4", linewidth=1.2)
    axes[0].set_ylabel("Sharpness")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].plot(frame_numbers, motion_blur, color="#d62728", linewidth=1.2)
    axes[1].set_ylabel("Crete blur")
    axes[1].set_ylim(0.0, 1.05)

    axes[2].plot(frame_numbers, occupancy, color="#2ca02c", linewidth=1.2)
    axes[2].set_ylabel("Coverage")
    axes[2].set_ylim(0.0, 1.05)

    axes[3].plot(frame_numbers, brightness, color="#ff7f0e", linewidth=1.2, label="brightness")
    axes[3].plot(frame_numbers, underexposure, color="#8c564b", linewidth=1.0, label="underexposure")
    axes[3].set_ylabel("Exposure")
    axes[3].set_ylim(0.0, 1.05)
    axes[3].legend(loc="upper right", fontsize=8)

    axes[4].plot(frame_numbers, saturation, color="#9467bd", linewidth=1.2)
    axes[4].set_ylabel("Saturation")
    axes[4].set_ylim(0.0, 1.05)

    axes[5].fill_between(frame_numbers, accepted, step="mid", color="#17becf", alpha=0.35)
    axes[5].plot(frame_numbers, accepted, color="#17becf", linewidth=1.0)
    axes[5].set_ylabel("Pass")
    axes[5].set_xlabel("Frame number")
    axes[5].set_ylim(-0.05, 1.15)
    axes[5].set_yticks([0.0, 1.0])

    for frame_number, frame in zip(frame_numbers, frames):
        if not frame.accepted:
            axes[5].annotate(
                frame.reject_reason,
                (frame_number, 0.05),
                rotation=65,
                fontsize=6,
                ha="left",
                va="bottom",
                color="#d62728",
            )

    figure.suptitle("Video scan timeline")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_scan_reject_reasons_png(path: Path, frames: list[FrameMetrics] | tuple[FrameMetrics, ...]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(frame.reject_reason or "accepted" for frame in frames)
    labels = sorted(counts)
    values = [counts[label] for label in labels]

    figure, axis = plt.subplots(figsize=(10, 5))
    colors = ["#2ca02c" if label == "accepted" else "#d62728" for label in labels]
    axis.bar(labels, values, color=colors)
    axis.set_ylabel("Frame count")
    axis.set_title("Scan reject reasons")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _pick_example_frames(frames: tuple[FrameMetrics, ...]) -> tuple[FrameMetrics, FrameMetrics]:
    accepted = [frame for frame in frames if frame.accepted]
    rejected = [frame for frame in frames if not frame.accepted]
    if not accepted or not rejected:
        raise ValueError("need at least one accepted and one rejected frame for occupancy examples")
    accepted_pick = max(accepted, key=lambda frame: frame.quality_score)
    rejected_pick = max(rejected, key=lambda frame: frame.feature_count)
    return accepted_pick, rejected_pick


def write_feature_occupancy_examples_png(
    path: Path,
    *,
    video_path: Path,
    frames: tuple[FrameMetrics, ...],
    params: ScanParams,
    width: int,
    height: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    accepted_frame, rejected_frame = _pick_example_frames(frames)

    figure, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, (label, frame) in enumerate(
        (
            ("Accepted", accepted_frame),
            ("Rejected", rejected_frame),
        )
    ):
        image = _read_frame(video_path, frame.frame_number)
        metrics = analyze_frame(
            image,
            frame_number=frame.frame_number,
            time_s=frame.time_s,
            params=params,
            expected_width=width,
            expected_height=height,
        )
        axes[row, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{label} frame {frame.frame_number}")
        axes[row, 0].axis("off")

        occupancy = axes[row, 1].imshow(
            _occupancy_image(metrics.occupancy),
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axes[row, 1].set_title(
            f"8x8 occupancy ({metrics.occupancy.occupancy_frac():.2f})"
        )
        axes[row, 1].set_xticks(range(metrics.occupancy.bins))
        axes[row, 1].set_yticks(range(metrics.occupancy.bins))
        figure.colorbar(occupancy, ax=axes[row, 1], fraction=0.046, pad=0.04)

    figure.suptitle("Feature occupancy examples")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_scan_report_artifacts(
    report_dir: Path,
    result: ScanResult,
) -> dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    timeline = write_video_scan_timeline_png(video_scan_timeline_png(report_dir), result.frames)
    rejections = write_scan_reject_reasons_png(scan_reject_reasons_png(report_dir), result.frames)
    occupancy = write_feature_occupancy_examples_png(
        feature_occupancy_examples_png(report_dir),
        video_path=result.video_path,
        frames=result.frames,
        params=result.params,
        width=result.width,
        height=result.height,
    )
    return {
        "video_scan_timeline_png": timeline,
        "scan_reject_reasons_png": rejections,
        "feature_occupancy_examples_png": occupancy,
    }


def generate_phase2_scan_evidence(
    report_dir: Path | None = None,
    *,
    data_root: Path | None = None,
    run_ts: str | None = None,
    video_path: Path | None = None,
    width: int = 640,
    height: int = 480,
    params: ScanParams | None = None,
) -> dict[str, Path]:
    """Run a synthetic multi-quality video scan and emit Phase 2 confidence artifacts."""
    params = params or ScanParams()
    if report_dir is None:
        if data_root is None:
            raise ValueError("report_dir or data_root is required")
        run_dir = phase2_evidence_run_dir(data_root, run_ts)
        report_dir = calibration_report_dir(run_dir)
    else:
        run_dir = report_dir.parent

    if video_path is None:
        video_path = run_dir / "phase2_evidence.mp4"
        write_phase2_evidence_video(video_path, width=width, height=height)

    slug_dir_path = run_dir.parent.parent
    result = run_cached_scan(
        video_path,
        width=width,
        height=height,
        cache_root=scan_cache_dir(slug_dir_path),
        params=params,
    )
    write_csv_atomic(scan_csv(run_dir), scan_rows_to_csv(result.frames), SCAN_CSV_COLUMNS)
    artifacts = write_scan_report_artifacts(report_dir, result)

    manifest_path = report_dir / "phase2_evidence_manifest.json"
    manifest = {
        "schema": "phase2_scan_evidence",
        "scanner_version": SCANNER_VERSION,
        "scanner_schema_version": SCANNER_SCHEMA_VERSION,
        "scan_params": params.to_dict(),
        "video_path": str(video_path),
        "video_sha256": result.video_sha256,
        "width": width,
        "height": height,
        "frame_count": len(result.frames),
        "accepted_count": sum(int(frame.accepted) for frame in result.frames),
        "cache_hit": result.cache_hit,
        "artifacts": {key: str(path) for key, path in artifacts.items()},
    }
    write_json_atomic(manifest_path, manifest)

    artifacts["phase2_evidence_manifest_json"] = manifest_path
    artifacts["scan_csv"] = scan_csv(run_dir)
    return artifacts
