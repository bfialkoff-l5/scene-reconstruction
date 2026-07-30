from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from scene_recon.calibration.banks import CalibrationBanksResult
from scene_recon.calibration.paths import bank_contact_sheet, preview_video
from scene_recon.calibration.scan import ScanResult, write_csv_atomic

FRAMES_CSV_COLUMNS = (
    "frame_number",
    "time_s",
    "bank_ids",
    "selection_variant",
    "selection_tier",
    "quality_score",
    "sharpness",
    "motion_blur",
    "feature_count",
    "occupancy_frac",
    "edge_occupancy_frac",
    "corner_occupancy_frac",
    "brightness",
    "underexposure",
    "saturation",
)

TIER_SLICE_ENDS = {
    "compact": 20,
    "medium": 30,
    "baseline": 55,
}
TIER_COLORS_BGR = {
    "compact": (80, 200, 80),
    "medium": (0, 200, 255),
    "baseline": (255, 140, 0),
}


def _tier_for_baseline_index(order_index: int) -> str:
    if order_index < TIER_SLICE_ENDS["compact"]:
        return "compact"
    if order_index < TIER_SLICE_ENDS["medium"]:
        return "medium"
    return "baseline"


def _viable_bank_membership(
    banks_result: CalibrationBanksResult,
) -> tuple[
    dict[int, tuple[str, ...]],
    dict[str, tuple[int, ...]],
    dict[str, tuple[int, ...]],
    dict[str, tuple[int, str]],
]:
    frame_to_banks: dict[int, list[str]] = {}
    bank_to_selected: dict[str, tuple[int, ...]] = {}
    bank_baseline_order: dict[str, tuple[int, ...]] = {}
    bank_variant_tier: dict[str, tuple[int, str]] = {}
    for bank in banks_result.banks:
        if not bank.health.passed:
            continue
        selected = tuple(bank.selection.selected_frames)
        baseline = tuple(bank.selection.baseline_order)
        bank_to_selected[bank.bank_id] = selected
        bank_baseline_order[bank.bank_id] = baseline
        bank_variant_tier[bank.bank_id] = (
            bank.selection.selected_variant,
            bank.selection.selection_tier,
        )
        for frame_number in selected:
            frame_to_banks.setdefault(frame_number, []).append(bank.bank_id)
    return (
        {frame: tuple(sorted(bank_ids)) for frame, bank_ids in frame_to_banks.items()},
        bank_to_selected,
        bank_baseline_order,
        bank_variant_tier,
    )


def write_viable_frames_csv(
    path: Path,
    scan_result: ScanResult,
    banks_result: CalibrationBanksResult,
) -> Path:
    frame_to_banks, _, _, bank_variant_tier = _viable_bank_membership(banks_result)
    scan_by_number = {frame.frame_number: frame for frame in scan_result.frames}
    rows = []
    for frame_number in sorted(frame_to_banks):
        frame = scan_by_number[frame_number]
        bank_ids = frame_to_banks[frame_number]
        primary_bank = bank_ids[0]
        variant, tier = bank_variant_tier.get(primary_bank, (0, ""))
        rows.append(
            {
                "frame_number": frame.frame_number,
                "time_s": f"{frame.time_s:.6f}",
                "bank_ids": ";".join(bank_ids),
                "selection_variant": variant,
                "selection_tier": tier,
                "quality_score": f"{frame.quality_score:.8f}",
                "sharpness": f"{frame.sharpness:.8f}",
                "motion_blur": f"{frame.motion_blur:.8f}",
                "feature_count": frame.feature_count,
                "occupancy_frac": f"{frame.occupancy.occupancy_frac():.8f}",
                "edge_occupancy_frac": f"{frame.occupancy.edge_occupancy_frac():.8f}",
                "corner_occupancy_frac": f"{frame.occupancy.corner_occupancy_frac():.8f}",
                "brightness": f"{frame.brightness:.8f}",
                "underexposure": f"{frame.underexposure:.8f}",
                "saturation": f"{frame.saturation:.8f}",
            }
        )
    write_csv_atomic(path, rows, FRAMES_CSV_COLUMNS)
    return path


def _resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    height = max(2, int(round(source_height * width / source_width)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _annotate(frame: np.ndarray, label: str) -> np.ndarray:
    annotated = frame.copy()
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 32), (0, 0, 0), thickness=-1)
    cv2.putText(
        annotated,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


def _annotate_tiered(
    frame: np.ndarray,
    *,
    order_index: int,
    frame_number: int,
    time_s: float,
    tier: str,
    chosen: bool,
) -> np.ndarray:
    annotated = _resize_to_width(frame, 240)
    color = TIER_COLORS_BGR[tier]
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1] - 1, annotated.shape[0] - 1), color, 3)
    if chosen:
        cv2.rectangle(annotated, (4, 4), (annotated.shape[1] - 5, annotated.shape[0] - 5), (255, 255, 255), 2)
    suffix = " chosen" if chosen else ""
    label = f"#{order_index + 1:02d} {tier} f={frame_number} t={time_s:.1f}s{suffix}"
    return _annotate(annotated, label)


def _write_jpeg_atomic(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".jpg", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        if not cv2.imwrite(str(temp_path), image, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"failed to write contact sheet: {path}")
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _make_tiered_contact_sheet(
    frames: list[tuple[int, int, float, np.ndarray, str, bool]],
    *,
    title: str,
    columns: int = 5,
) -> np.ndarray:
    if not frames:
        return np.zeros((180, 240, 3), dtype=np.uint8)
    thumbnails = [
        _annotate_tiered(
            frame,
            order_index=order_index,
            frame_number=frame_number,
            time_s=time_s,
            tier=tier,
            chosen=chosen,
        )
        for order_index, frame_number, time_s, frame, tier, chosen in frames
    ]
    cell_height = max(image.shape[0] for image in thumbnails)
    rows = (len(thumbnails) + columns - 1) // columns
    title_height = 36
    thumbnail_width = thumbnails[0].shape[1]
    sheet = np.full(
        (title_height + rows * cell_height, columns * thumbnail_width, 3),
        28,
        dtype=np.uint8,
    )
    cv2.putText(
        sheet,
        title,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    for index, image in enumerate(thumbnails):
        row, column = divmod(index, columns)
        y = title_height + row * cell_height
        x = column * thumbnail_width
        sheet[y : y + image.shape[0], x : x + image.shape[1]] = image
    return sheet


def write_viable_bank_previews(
    previews_dir: Path,
    *,
    video_path: Path,
    scan_result: ScanResult,
    banks_result: CalibrationBanksResult,
    video_fps: float = 10.0,
    video_width: int = 640,
) -> dict[str, Path]:
    frame_to_banks, _, bank_baseline_order, bank_variant_tier = _viable_bank_membership(
        banks_result
    )
    chosen_frames = set(frame_to_banks)
    baseline_targets: dict[str, dict[int, int]] = {
        bank_id: {frame_number: index for index, frame_number in enumerate(baseline)}
        for bank_id, baseline in bank_baseline_order.items()
    }
    decode_frames = chosen_frames | {
        frame_number
        for baseline in bank_baseline_order.values()
        for frame_number in baseline
    }
    previews_dir.mkdir(parents=True, exist_ok=True)
    if not decode_frames:
        return {}

    scan_by_number = {frame.frame_number: frame for frame in scan_result.frames}
    bank_images: dict[str, list[tuple[int, int, float, np.ndarray, str, bool]]] = {
        bank_id: [] for bank_id in bank_baseline_order
    }
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video for Phase 3 previews: {video_path}")

    video_path_out = preview_video(previews_dir)
    video_height = max(2, int(round(scan_result.height * video_width / scan_result.width)))
    video_height += video_height % 2
    video_path_out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=video_path_out.parent, suffix=".mp4", delete=False) as handle:
        temp_video = Path(handle.name)
    writer = cv2.VideoWriter(
        str(temp_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (video_width, video_height),
    )
    if not writer.isOpened():
        capture.release()
        temp_video.unlink(missing_ok=True)
        raise RuntimeError(f"cannot create Phase 3 preview video: {video_path_out}")

    found: set[int] = set()
    max_target = max(decode_frames)
    frame_number = 0
    try:
        while frame_number <= max_target:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number in decode_frames:
                found.add(frame_number)
                metrics = scan_by_number[frame_number]
                if frame_number in chosen_frames:
                    resized = cv2.resize(
                        frame,
                        (video_width, video_height),
                        interpolation=cv2.INTER_AREA,
                    )
                    bank_label = ",".join(frame_to_banks[frame_number])
                    writer.write(
                        _annotate(
                            resized,
                            f"frame {frame_number}  t={metrics.time_s:.1f}s  {bank_label}",
                        )
                    )
                for bank_id, frame_lookup in baseline_targets.items():
                    if frame_number not in frame_lookup:
                        continue
                    order_index = frame_lookup[frame_number]
                    variant, _ = bank_variant_tier.get(bank_id, (0, ""))
                    tier = _tier_for_baseline_index(order_index)
                    chosen = order_index < variant
                    bank_images[bank_id].append(
                        (
                            order_index,
                            frame_number,
                            metrics.time_s,
                            frame,
                            tier,
                            chosen,
                        )
                    )
            frame_number += 1
    finally:
        capture.release()
        writer.release()

    missing = sorted(decode_frames - found)
    if missing:
        temp_video.unlink(missing_ok=True)
        raise RuntimeError(f"video ended before selected frames could be decoded: {missing[:10]}")
    os.replace(temp_video, video_path_out)

    artifacts: dict[str, Path] = {"selected_frames_video": video_path_out}
    for bank_id, images in bank_images.items():
        variant, tier = bank_variant_tier.get(bank_id, (0, ""))
        sheet_path = bank_contact_sheet(previews_dir, bank_id)
        ordered = sorted(images, key=lambda item: item[0])
        chosen_count = sum(1 for item in ordered if item[5])
        title = (
            f"{bank_id}  chosen={chosen_count}/{variant} ({tier})  "
            f"baseline={len(ordered)}  green=compact yellow=medium orange=baseline"
        )
        _write_jpeg_atomic(
            sheet_path,
            _make_tiered_contact_sheet(ordered, title=title),
        )
        artifacts[f"{bank_id}_contact_sheet"] = sheet_path
    return artifacts
