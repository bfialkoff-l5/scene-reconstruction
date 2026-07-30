from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scene_recon.calibration.motion_cache import (
    recover_cache_entry,
    run_cached_motion_timeline,
)
from scene_recon.calibration.motion_synthetic import (
    write_blurred_motion_video,
    write_mixed_motion_video,
    write_static_video,
)
from scene_recon.calibration.motion_timeline import (
    MotionTimelineParams,
    compute_motion_timeline,
    motion_timeline_cache_key,
    read_motion_timeline_csv,
    write_motion_timeline_csv,
)
from scene_recon.calibration.pair_synthetic import write_rotation_video, write_translation_video


def test_static_video_has_low_flow_rms(tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    write_static_video(video, width=320, height=240, frame_count=40, fps=30.0)
    result = compute_motion_timeline(video, width=320, height=240, params=MotionTimelineParams(sample_hz=10.0))
    assert result.intervals
    assert max(interval.flow_rms for interval in result.intervals) < 0.5


def test_translation_video_has_usable_flow(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=320, height=240, frame_count=40, fps=30.0)
    result = compute_motion_timeline(video, width=320, height=240)
    assert np.median([interval.flow_rms for interval in result.intervals]) > 0.2


def test_rotation_video_reports_rotation(tmp_path: Path) -> None:
    video = tmp_path / "rotation.mp4"
    write_rotation_video(video, width=320, height=240, frame_count=40, fps=30.0)
    result = compute_motion_timeline(video, width=320, height=240)
    assert max(abs(interval.rotation_deg) for interval in result.intervals) > 0.05


def test_parallax_rich_video_has_residual_flow(tmp_path: Path) -> None:
    video = tmp_path / "mixed.mp4"
    write_mixed_motion_video(video, width=320, height=240, fps=30.0)
    result = compute_motion_timeline(video, width=320, height=240)
    assert max(interval.residual_flow_rms for interval in result.intervals) > 0.01


def test_motion_timeline_csv_roundtrip(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=320, height=240, frame_count=30, fps=30.0)
    result = compute_motion_timeline(video, width=320, height=240)
    csv_path = tmp_path / "motion_timeline.csv"
    write_motion_timeline_csv(csv_path, result.intervals)
    loaded = read_motion_timeline_csv(csv_path)
    assert len(loaded) == len(result.intervals)
    assert loaded[0].flow_rms == pytest.approx(result.intervals[0].flow_rms)


def test_motion_timeline_cache_is_deterministic(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=320, height=240, frame_count=35, fps=30.0)
    params = MotionTimelineParams(sample_hz=10.0, max_side=480)
    cache_root = tmp_path / "cache"
    first = run_cached_motion_timeline(video, width=320, height=240, cache_root=cache_root, params=params)
    second = run_cached_motion_timeline(video, width=320, height=240, cache_root=cache_root, params=params)
    assert second.cache_hit is True
    assert len(first.intervals) == len(second.intervals)
    assert first.intervals[0].affine_tx == pytest.approx(second.intervals[0].affine_tx)


def test_motion_timeline_cache_key_changes_with_params() -> None:
    base = {
        "video_sha256": "abc",
        "width": 640,
        "height": 480,
        "parameters": MotionTimelineParams().to_dict(),
    }
    key_a = motion_timeline_cache_key(**base)
    base["parameters"] = MotionTimelineParams(sample_hz=10.0).to_dict()
    key_b = motion_timeline_cache_key(**base)
    assert key_a != key_b


def test_blurred_video_still_produces_intervals(tmp_path: Path) -> None:
    video = tmp_path / "blur.mp4"
    write_blurred_motion_video(video, width=320, height=240, frame_count=40, fps=30.0)
    result = compute_motion_timeline(video, width=320, height=240)
    assert len(result.intervals) >= 3
