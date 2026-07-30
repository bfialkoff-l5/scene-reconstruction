from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
import pytest

from scene_recon.calibration.scan import (
    SCANNER_SCHEMA_VERSION,
    ScanParams,
    analyze_frame,
    classify_frame,
    crete_reblur_blur_metric,
    metrics_from_csv_row,
    scan_video,
    serialize_scan_row,
    sha256_file,
    validate_frame_dimensions,
)
from scene_recon.calibration.scan_synthetic import (
    blurred_frame,
    center_only_frame,
    motion_blurred_frame,
    saturated_frame,
    sharp_frame,
    underexposed_frame,
    write_phase2_evidence_video,
    write_synthetic_video,
)


class FakeVideoCapture:
    def __init__(
        self,
        frames: list[np.ndarray],
        *,
        fps: float = 10.0,
        reported_count: int | None = None,
        opened: bool = True,
    ) -> None:
        self._frames = frames
        self._fps = fps
        self._reported_count = reported_count if reported_count is not None else len(frames)
        self._index = 0
        self._opened = opened

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop: float) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self._reported_count)
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._index < len(self._frames):
            frame = self._frames[self._index]
            self._index += 1
            return True, frame
        return False, None

    def release(self) -> None:
        return None


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.mp4"
    write_phase2_evidence_video(path, width=640, height=480)
    return path


def test_crete_blur_separates_sharp_directional_motion_and_gaussian_blur() -> None:
    sharp = sharp_frame(640, 480)
    motion = motion_blurred_frame(640, 480)
    gaussian = blurred_frame(640, 480)
    sharp_gray = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
    motion_gray = cv2.cvtColor(motion, cv2.COLOR_BGR2GRAY)
    gaussian_gray = cv2.cvtColor(gaussian, cv2.COLOR_BGR2GRAY)

    sharp_blur = crete_reblur_blur_metric(sharp_gray)
    motion_blur = crete_reblur_blur_metric(motion_gray)
    gaussian_blur = crete_reblur_blur_metric(gaussian_gray)

    assert sharp_blur < motion_blur
    assert sharp_blur < gaussian_blur
    assert motion_blur > 0.1
    assert gaussian_blur > 0.1


def test_sharp_frame_scores_higher_than_motion_blurred() -> None:
    params = ScanParams(scan_max_side=4096)
    sharp = analyze_frame(sharp_frame(640, 480), frame_number=0, time_s=0.0, params=params)
    blurred = analyze_frame(
        motion_blurred_frame(640, 480), frame_number=1, time_s=0.1, params=params
    )
    assert sharp.motion_blur < blurred.motion_blur
    assert sharp.accepted
    assert not blurred.accepted
    assert blurred.reject_reason in {"high_motion_blur", "low_sharpness", "low_features"}


def test_center_only_frame_rejected_for_poor_coverage() -> None:
    params = ScanParams(scan_max_side=4096)
    frame = analyze_frame(
        center_only_frame(640, 480), frame_number=0, time_s=0.0, params=params
    )
    assert frame.occupancy.edge_occupancy_frac() < params.min_edge_occupancy_frac
    assert not frame.accepted
    assert frame.reject_reason in {
        "poor_occupancy",
        "poor_edge_coverage",
        "poor_corner_coverage",
    }


def test_underexposed_and_saturated_frames_rejected() -> None:
    params = ScanParams(scan_max_side=4096)
    dark = analyze_frame(
        underexposed_frame(640, 480), frame_number=0, time_s=0.0, params=params
    )
    bright = analyze_frame(
        saturated_frame(640, 480), frame_number=1, time_s=0.1, params=params
    )
    assert not dark.accepted
    assert dark.reject_reason == "underexposed"
    assert not bright.accepted
    assert bright.reject_reason == "oversaturated"


def test_decode_failure_on_empty_video_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"")
    with pytest.raises(RuntimeError, match="cannot open video"):
        scan_video(path, width=640, height=480)


def test_truncated_video_marks_failure_with_mock_capture() -> None:
    frames = [sharp_frame(640, 480) for _ in range(3)]
    capture = FakeVideoCapture(frames, reported_count=6)

    def factory(_path: str) -> FakeVideoCapture:
        return capture

    result = scan_video(
        Path("fake.mp4"),
        width=640,
        height=480,
        video_sha256="0" * 64,
        capture_factory=factory,
    )
    assert result.frames[-1].reject_reason == "truncated"


def test_dimension_mismatch_raises() -> None:
    frame = sharp_frame(320, 240)
    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_frame_dimensions(frame, width=640, height=480)


def test_scan_video_is_deterministic(tiny_video: Path) -> None:
    scanned_at = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)
    digest = sha256_file(tiny_video)
    first = scan_video(
        tiny_video,
        width=640,
        height=480,
        video_sha256=digest,
        scanned_at=scanned_at,
    )
    second = scan_video(
        tiny_video,
        width=640,
        height=480,
        video_sha256=digest,
        scanned_at=scanned_at,
    )
    assert [frame.to_row() for frame in first.frames] == [frame.to_row() for frame in second.frames]


def test_classify_frame_reject_order_is_deterministic() -> None:
    params = ScanParams()
    accepted, reason = classify_frame(
        sharpness=0.9,
        motion_blur=0.1,
        feature_count=200,
        occupancy_frac=0.9,
        edge_occupancy_frac=0.9,
        corner_occupancy_frac=1.0,
        brightness=0.5,
        saturation=0.3,
        params=params,
    )
    assert accepted
    assert reason == ""

    _, reason = classify_frame(
        sharpness=0.01,
        motion_blur=0.9,
        feature_count=0,
        occupancy_frac=0.0,
        edge_occupancy_frac=0.0,
        corner_occupancy_frac=0.0,
        brightness=0.0,
        saturation=1.0,
        params=params,
    )
    assert reason == "underexposed"


def test_full_image_has_better_edge_corner_coverage_than_center_patch() -> None:
    params = ScanParams(scan_max_side=4096)
    full = analyze_frame(sharp_frame(640, 480), frame_number=0, time_s=0.0, params=params)
    center = analyze_frame(
        center_only_frame(640, 480), frame_number=1, time_s=0.1, params=params
    )
    assert full.occupancy.occupancy_frac() > center.occupancy.occupancy_frac()
    assert full.occupancy.edge_occupancy_frac() > center.occupancy.edge_occupancy_frac()


def test_csv_roundtrip_preserves_all_columns() -> None:
    params = ScanParams(scan_max_side=4096)
    frame = analyze_frame(sharp_frame(640, 480), frame_number=7, time_s=0.7, params=params)
    row = serialize_scan_row(frame)
    restored = metrics_from_csv_row(row)
    assert restored.to_row() == row


def test_default_params_accept_sharp_evidence_frames() -> None:
    params = ScanParams()
    frame = analyze_frame(sharp_frame(640, 480), frame_number=0, time_s=0.0, params=params)
    assert frame.accepted


def test_default_settings_regression_on_evidence_video(tmp_path: Path) -> None:
    path = tmp_path / "evidence.mp4"
    write_phase2_evidence_video(path, width=640, height=480)
    result = scan_video(path, width=640, height=480, params=ScanParams())
    accepted = sum(int(frame.accepted) for frame in result.frames)
    assert accepted > 0
    assert accepted < len(result.frames)
    assert result.manifest.scanner_schema_version == SCANNER_SCHEMA_VERSION
    assert result.manifest.width == 640
    assert result.manifest.height == 480


def test_scan_max_side_downscales_large_frames_only() -> None:
    params = ScanParams(scan_max_side=320)
    large = sharp_frame(1280, 720)
    small = sharp_frame(320, 240)
    large_metrics = analyze_frame(large, frame_number=0, time_s=0.0, params=params)
    small_metrics = analyze_frame(small, frame_number=0, time_s=0.0, params=params)
    assert large_metrics.feature_count > 0
    assert small_metrics.feature_count > 0


def test_occupancy_bins_must_be_eight() -> None:
    with pytest.raises(ValueError, match="occupancy_bins"):
        ScanParams(occupancy_bins=4)


def test_single_frame_video_scan(tmp_path: Path) -> None:
    path = tmp_path / "one.mp4"
    write_synthetic_video(
        path,
        width=640,
        height=480,
        frame_count=1,
        frame_builder=lambda _i, w, h: sharp_frame(w, h),
    )
    result = scan_video(path, width=640, height=480, params=ScanParams())
    assert len(result.frames) == 1
    assert result.frames[0].accepted
