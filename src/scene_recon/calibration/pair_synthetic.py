from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scene_recon.calibration.scan_synthetic import rich_texture_frame, write_synthetic_video


def _base_texture(width: int, height: int, *, seed: int = 0) -> np.ndarray:
    return rich_texture_frame(width, height, seed=seed)


def translation_frame(
    width: int,
    height: int,
    *,
    shift_px: float,
    seed: int = 3,
) -> np.ndarray:
    texture = _base_texture(width + int(abs(shift_px)) + 64, height, seed=seed)
    x0 = int(max(0, shift_px))
    return texture[:, x0 : x0 + width].copy()


def rotation_frame(
    width: int,
    height: int,
    *,
    angle_deg: float,
    seed: int = 4,
) -> np.ndarray:
    texture = _base_texture(width, height, seed=seed)
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        texture,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )


def planar_warp_frame(
    width: int,
    height: int,
    *,
    perspective_strength: float,
    seed: int = 5,
) -> np.ndarray:
    texture = _base_texture(width, height, seed=seed)
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    dst = np.float32(
        [
            [perspective_strength, perspective_strength * 0.5],
            [width - 1 - perspective_strength, perspective_strength * 0.25],
            [width - 1, height - 1],
            [0, height - 1 - perspective_strength * 0.5],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(texture, matrix, (width, height), borderMode=cv2.BORDER_REFLECT101)


def repetitive_checker_frame(width: int, height: int, *, offset: int = 0) -> np.ndarray:
    cell = 12
    y, x = np.indices((height, width))
    board = ((x + offset) // cell + y // cell) % 2
    gray = (board * 220 + 20).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def write_translation_video(path: Path, *, width: int, height: int, frame_count: int = 40, fps: float = 10.0) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        return translation_frame(frame_width, frame_height, shift_px=float(index * 6))

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_rotation_video(path: Path, *, width: int, height: int, frame_count: int = 40, fps: float = 10.0) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        return rotation_frame(frame_width, frame_height, angle_deg=float(index * 1.5))

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_planar_video(path: Path, *, width: int, height: int, frame_count: int = 40, fps: float = 30.0) -> None:
    """Slow in-plane zoom on a textured plane — homography-dominant, low parallax."""

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        scale = 1.0 + float(index) * 0.003
        texture = _base_texture(frame_width, frame_height, seed=5)
        center = (frame_width / 2.0, frame_height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, 0.0, scale)
        return cv2.warpAffine(
            texture,
            matrix,
            (frame_width, frame_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101,
        )

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_nonplanar_video(path: Path, *, width: int, height: int, frame_count: int = 40, fps: float = 10.0) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        translated = translation_frame(frame_width, frame_height, shift_px=float(index * 5), seed=7)
        rotated = rotation_frame(frame_width, frame_height, angle_deg=float(index * 0.4), seed=8)
        return cv2.addWeighted(translated, 0.75, rotated, 0.25, 0.0)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_duplicate_video(path: Path, *, width: int, height: int, frame_count: int = 30, fps: float = 30.0) -> None:
    base = _base_texture(width, height, seed=9)

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        if index % 2 == 0:
            return base.copy()
        return translation_frame(frame_width, frame_height, shift_px=0.4, seed=9)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_scene_cut_video(path: Path, *, width: int, height: int, frame_count: int = 50, fps: float = 30.0) -> None:
    gap_frames = 10
    first_segment = frame_count // 2
    # A different rich_texture_frame seed still shares its checkerboard and
    # corner fiducials. Those are real common features, so it is not a cut.
    # Use an independent textured scene with no shared calibration pattern.
    second_scene = np.random.default_rng(999).integers(0, 256, (height, width, 3), dtype=np.uint8)
    second_scene = cv2.GaussianBlur(second_scene, (3, 3), 0)

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        if index < first_segment:
            return translation_frame(frame_width, frame_height, shift_px=float(index * 4), seed=10)
        if index < first_segment + gap_frames:
            return np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        return np.roll(second_scene, (index - first_segment - gap_frames) * 4, axis=1).copy()

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_repetitive_texture_video(
    path: Path,
    *,
    width: int,
    height: int,
    frame_count: int = 30,
    fps: float = 30.0,
) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        textured = rich_texture_frame(frame_width, frame_height, seed=17)
        checker = repetitive_checker_frame(frame_width, frame_height, offset=index * 8)
        return cv2.addWeighted(textured, 0.35, checker, 0.65, 0.0)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_pure_rotation_video(path: Path, *, width: int, height: int, frame_count: int = 30, fps: float = 30.0) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        return rotation_frame(frame_width, frame_height, angle_deg=float(index * 0.05), seed=11)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_weak_parallax_video(path: Path, *, width: int, height: int, frame_count: int = 30, fps: float = 10.0) -> None:
    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        return translation_frame(frame_width, frame_height, shift_px=float(index) * 0.2, seed=12)

    write_synthetic_video(path, width=width, height=height, frame_count=frame_count, fps=fps, frame_builder=builder)


def write_loop_revisit_video(
    path: Path,
    *,
    width: int,
    height: int,
    segment_frames: int = 35,
    gap_frames: int = 30,
    fps: float = 10.0,
) -> None:
    """Fly through a scene, leave, then revisit the same texture from a new offset."""

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        if index < segment_frames:
            return translation_frame(
                frame_width,
                frame_height,
                shift_px=float(index * 6),
                seed=30,
            )
        if index < segment_frames + gap_frames:
            return rich_texture_frame(frame_width, frame_height, seed=777)
        revisit_index = index - segment_frames - gap_frames
        return translation_frame(
            frame_width,
            frame_height,
            shift_px=float(40 + revisit_index * 6),
            seed=30,
        )

    frame_count = segment_frames * 2 + gap_frames
    write_synthetic_video(
        path,
        width=width,
        height=height,
        frame_count=frame_count,
        fps=fps,
        frame_builder=builder,
    )


def write_phase3_evidence_video(path: Path, *, width: int, height: int) -> None:
    """Mixed-motion clip for Phase 3 confidence artifacts."""

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        translated = translation_frame(
            frame_width,
            frame_height,
            shift_px=float(index * 4),
            seed=20,
        )
        rotated = rotation_frame(
            frame_width,
            frame_height,
            angle_deg=float(index * 0.12),
            seed=21,
        )
        warped = planar_warp_frame(
            frame_width,
            frame_height,
            perspective_strength=float(6 + index * 0.15),
            seed=22,
        )
        blended = cv2.addWeighted(translated, 0.55, rotated, 0.25, 0.0)
        return cv2.addWeighted(blended, 0.85, warped, 0.15, 0.0)

    write_synthetic_video(path, width=width, height=height, frame_count=50, fps=30.0, frame_builder=builder)
