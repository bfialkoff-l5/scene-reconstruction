from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scene_recon.calibration.pair_synthetic import (
    _base_texture,
    rotation_frame,
    translation_frame,
    write_rotation_video,
    write_translation_video,
)
from scene_recon.calibration.scan_synthetic import rich_texture_frame, write_synthetic_video


def write_static_video(path: Path, *, width: int, height: int, frame_count: int = 60, fps: float = 30.0) -> None:
    base = _base_texture(width, height, seed=41)

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        del index
        return base.copy()

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_blurred_motion_video(
    path: Path,
    *,
    width: int,
    height: int,
    frame_count: int = 60,
    fps: float = 30.0,
) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        current = translation_frame(frame_width, frame_height, shift_px=float(index * 8), seed=42)
        previous = translation_frame(frame_width, frame_height, shift_px=float(max(0, index - 1) * 8), seed=42)
        blended = cv2.addWeighted(current, 0.45, previous, 0.55, 0.0)
        return cv2.GaussianBlur(blended, (9, 9), 2.5)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_mixed_motion_video(
    path: Path,
    *,
    width: int,
    height: int,
    fps: float = 30.0,
) -> None:
    """Static, translation, rotation, and parallax-rich segments for multi-bank tests."""

    static_frames = 20
    translation_frames = 40
    rotation_frames = 35
    parallax_frames = 45
    frame_count = static_frames + translation_frames + rotation_frames + parallax_frames

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        if index < static_frames:
            return _base_texture(frame_width, frame_height, seed=50)
        if index < static_frames + translation_frames:
            local = index - static_frames
            return translation_frame(frame_width, frame_height, shift_px=float(local * 7), seed=51)
        if index < static_frames + translation_frames + rotation_frames:
            local = index - static_frames - translation_frames
            return rotation_frame(frame_width, frame_height, angle_deg=float(local * 1.2), seed=52)
        local = index - static_frames - translation_frames - rotation_frames
        translated = translation_frame(frame_width, frame_height, shift_px=float(local * 5), seed=53)
        rotated = rotation_frame(frame_width, frame_height, angle_deg=float(local * 0.4), seed=54)
        return cv2.addWeighted(translated, 0.7, rotated, 0.3, 0.0)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_long_translation_video(
    path: Path,
    *,
    width: int,
    height: int,
    frame_count: int = 300,
    fps: float = 30.0,
) -> None:
    write_translation_video(path, width=width, height=height, frame_count=frame_count, fps=fps)


def write_parallax_rich_video(
    path: Path,
    *,
    width: int,
    height: int,
    frame_count: int = 80,
    fps: float = 30.0,
) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        translated = translation_frame(frame_width, frame_height, shift_px=float(index * 6), seed=60)
        rotated = rotation_frame(frame_width, frame_height, angle_deg=float(index * 0.5), seed=61)
        return cv2.addWeighted(translated, 0.65, rotated, 0.35, 0.0)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)
