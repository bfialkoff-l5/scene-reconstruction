from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scene_recon.calibration.frame_extract import (
    extract_frames_cached,
    extract_frames_sequential,
    frame_extract_cache_key,
    frame_image_name,
)
from scene_recon.calibration.scan import sha256_file


def _write_test_video(path: Path, frame_count: int = 8) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    for index in range(frame_count):
        frame = np.full((48, 64, 3), index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_frame_image_name_preserves_order() -> None:
    assert frame_image_name(12) == "000012.png"
    assert frame_image_name(120045) == "120045.png"


def test_extract_frames_sequential_exact_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, frame_count=8)
    images_dir = tmp_path / "images"
    identities = extract_frames_sequential(video_path, (1, 3, 5), images_dir)
    assert sorted(identities) == ["000001.png", "000003.png", "000005.png"]
    for name in identities:
        assert (images_dir / name).is_file()
        assert identities[name] == sha256_file(images_dir / name)


def test_extract_frames_cached_single_pass_and_resume(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, frame_count=10)
    cache_root = tmp_path / "cache"
    frame_numbers = (2, 4, 6)
    key = frame_extract_cache_key(
        video_sha256="abc",
        width=64,
        height=48,
        frame_numbers=frame_numbers,
    )
    assert len(key) == 64

    first = extract_frames_cached(
        video_path=video_path,
        video_sha256="abc",
        width=64,
        height=48,
        frame_numbers=frame_numbers,
        cache_root=cache_root,
    )
    assert first.cache_hit is False
    assert first.frame_numbers == frame_numbers

    second = extract_frames_cached(
        video_path=video_path,
        video_sha256="abc",
        width=64,
        height=48,
        frame_numbers=frame_numbers,
        cache_root=cache_root,
    )
    assert second.cache_hit is True
    assert second.cache_key == first.cache_key
