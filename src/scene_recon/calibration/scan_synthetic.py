from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _checkerboard(width: int, height: int, cell: int = 16) -> np.ndarray:
    y, x = np.indices((height, width))
    board = ((x // cell) + (y // cell)) % 2
    image = (board * 200 + 30).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def rich_texture_frame(width: int, height: int, *, seed: int = 0) -> np.ndarray:
    """High-contrast synthetic frame that yields stable ORB features across scales."""
    rng = _rng(seed)
    image = np.full((height, width, 3), 40, dtype=np.uint8)
    cell = max(8, min(width, height) // 16)
    y, x = np.indices((height, width))
    checker = ((x // cell) + (y // cell)) % 2
    image[checker == 0] = (20, 20, 20)
    image[checker == 1] = (220, 220, 220)

    for _ in range(80):
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        radius = int(rng.integers(3, max(4, min(width, height) // 12)))
        color = tuple(int(v) for v in rng.integers(0, 255, size=3))
        cv2.circle(image, center, radius, color, thickness=-1)

    for _ in range(40):
        start = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        end = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        color = tuple(int(v) for v in rng.integers(0, 255, size=3))
        cv2.line(image, start, end, color, thickness=2)

    noise = rng.integers(0, 35, size=(height, width, 3), dtype=np.uint8)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    margin = max(8, min(width, height) // 20)
    patch = max(16, margin * 2)
    corners = (
        (0, 0),
        (width - patch, 0),
        (0, height - patch),
        (width - patch, height - patch),
    )
    for index, (x0, y0) in enumerate(corners):
        checker = _checkerboard(patch, patch, cell=4)
        if index % 2:
            checker = 255 - checker
        image[y0 : y0 + patch, x0 : x0 + patch] = checker

    margin = max(6, min(width, height) // 24)
    for x in range(margin, width - margin, max(12, width // 16)):
        cv2.circle(image, (x, margin), 4, (255, 0, 255), thickness=-1)
        cv2.circle(image, (x, height - margin), 4, (255, 0, 255), thickness=-1)
    for y in range(margin, height - margin, max(12, height // 16)):
        cv2.circle(image, (margin, y), 4, (255, 0, 255), thickness=-1)
        cv2.circle(image, (width - margin, y), 4, (255, 0, 255), thickness=-1)
    return image


def sharp_frame(width: int, height: int) -> np.ndarray:
    return rich_texture_frame(width, height, seed=1)


def blurred_frame(width: int, height: int) -> np.ndarray:
    image = sharp_frame(width, height)
    return cv2.GaussianBlur(image, (31, 31), 0)


def motion_blurred_frame(width: int, height: int, *, kernel_size: int = 31) -> np.ndarray:
    image = sharp_frame(width, height)
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def center_only_frame(width: int, height: int) -> np.ndarray:
    image = np.full((height, width, 3), 20, dtype=np.uint8)
    patch_w = max(32, width // 2)
    patch_h = max(24, height // 2)
    patch = rich_texture_frame(patch_w, patch_h, seed=2)
    y0 = (height - patch_h) // 2
    x0 = (width - patch_w) // 2
    image[y0 : y0 + patch_h, x0 : x0 + patch_w] = patch
    return image


def underexposed_frame(width: int, height: int) -> np.ndarray:
    image = sharp_frame(width, height)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * 0.06, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def saturated_frame(width: int, height: int) -> np.ndarray:
    image = sharp_frame(width, height)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def write_synthetic_video(
    path: Path,
    *,
    width: int,
    height: int,
    frame_count: int,
    fps: float = 10.0,
    frame_builder,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot create video writer for {path}")
    try:
        for index in range(frame_count):
            writer.write(frame_builder(index, width, height))
    finally:
        writer.release()


def write_phase2_evidence_video(path: Path, *, width: int, height: int) -> None:
    """Multi-quality clip used by Phase 2 confidence artifacts and tests."""

    def builder(index: int, frame_width: int, frame_height: int) -> np.ndarray:
        if index < 8:
            return sharp_frame(frame_width, frame_height)
        if index < 12:
            return motion_blurred_frame(frame_width, frame_height)
        if index < 16:
            return center_only_frame(frame_width, frame_height)
        if index < 18:
            return underexposed_frame(frame_width, frame_height)
        if index < 20:
            return saturated_frame(frame_width, frame_height)
        return sharp_frame(frame_width, frame_height)

    write_synthetic_video(
        path,
        width=width,
        height=height,
        frame_count=24,
        fps=8.0,
        frame_builder=builder,
    )
