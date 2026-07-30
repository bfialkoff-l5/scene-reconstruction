from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.motion_synthetic import write_mixed_motion_video, write_static_video
from scene_recon.calibration.motion_timeline import MotionTimelineParams, compute_motion_timeline
from scene_recon.calibration.motion_windows import MotionWindowParams, enumerate_motion_windows
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.scan import ScanParams, scan_video
from tests.calibration.test_pair_geometry import SYNTHETIC_SCAN_PARAMS


def _scan_and_timeline(video: Path, *, width: int = 320, height: int = 240):
    scan = scan_video(video, width=width, height=height, params=SYNTHETIC_SCAN_PARAMS)
    timeline = compute_motion_timeline(
        video,
        width=width,
        height=height,
        params=MotionTimelineParams(sample_hz=10.0, max_side=320),
    )
    return scan, timeline


def test_static_video_rejects_windows(tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    write_static_video(video, width=320, height=240, frame_count=90, fps=30.0)
    scan, timeline = _scan_and_timeline(video)
    result = enumerate_motion_windows(
        timeline,
        scan.frames,
        params=MotionWindowParams(window_s=3.0, hop_s=1.5, min_windows=2, max_windows=4),
    )
    assert not result.selected_windows
    assert all(window.reject_reason == "static" for window in result.windows)


def test_mixed_motion_selects_spread_windows(tmp_path: Path) -> None:
    video = tmp_path / "mixed.mp4"
    write_mixed_motion_video(video, width=320, height=240, fps=30.0)
    scan, timeline = _scan_and_timeline(video)
    result = enumerate_motion_windows(
        timeline,
        scan.frames,
        params=MotionWindowParams(window_s=3.0, hop_s=1.5, min_windows=3, max_windows=6),
    )
    assert len(result.selected_windows) >= 2
    if len(result.selected_windows) >= 3:
        starts = [window.start_time_s for window in result.selected_windows]
        assert max(starts) - min(starts) > 2.0


def test_window_selection_is_deterministic(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=320, height=240, frame_count=120, fps=30.0)
    scan, timeline = _scan_and_timeline(video)
    params = MotionWindowParams(window_s=4.0, hop_s=2.0, min_windows=3, max_windows=5)
    first = enumerate_motion_windows(timeline, scan.frames, params=params)
    second = enumerate_motion_windows(timeline, scan.frames, params=params)
    assert [window.window_index for window in first.selected_windows] == [
        window.window_index for window in second.selected_windows
    ]
