from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.datum import CALIBRATION_INPUT_SOURCES, CalibrationDataset
from scene_recon.calibration.paths import UnsafeCalibrationPathError


def test_calibration_input_source_precedence_is_documented() -> None:
    assert CALIBRATION_INPUT_SOURCES[0] == "raw"
    assert CALIBRATION_INPUT_SOURCES[1] == "calibration-input"
    assert "raw" in CalibrationDataset.from_slug.__doc__
    assert "calibration-input" in CalibrationDataset.from_slug.__doc__
    assert "precedence" in CalibrationDataset.from_slug.__doc__.lower()


def test_calibration_dataset_from_raw(tmp_path: Path) -> None:
    slug = "0088_test"
    record_dir = tmp_path / "raw" / slug
    record_dir.mkdir(parents=True)
    video = record_dir / "AvatarS0093.mp4"
    video.write_bytes(b"not-a-real-video")

    dataset = CalibrationDataset.from_slug(tmp_path, slug)
    assert dataset.slug == slug
    assert dataset.video == video
    assert dataset.source == "raw"
    assert dataset.data_root == tmp_path


def test_calibration_dataset_from_calibration_input(tmp_path: Path) -> None:
    slug = "0088_test"
    input_dir = tmp_path / "calibration-input" / slug
    input_dir.mkdir(parents=True)
    video = input_dir / "clip.mp4"
    video.write_bytes(b"not-a-real-video")

    dataset = CalibrationDataset.from_path(input_dir)
    assert dataset.slug == slug
    assert dataset.video == video
    assert dataset.source == "calibration-input"


def test_calibration_dataset_prefers_raw_when_both_exist(tmp_path: Path) -> None:
    slug = "0088_test"
    raw_dir = tmp_path / "raw" / slug
    raw_dir.mkdir(parents=True)
    (raw_dir / "raw.mp4").write_bytes(b"raw")

    cal_dir = tmp_path / "calibration-input" / slug
    cal_dir.mkdir(parents=True)
    (cal_dir / "cal.mp4").write_bytes(b"cal")

    dataset = CalibrationDataset.from_slug(tmp_path, slug)
    assert dataset.video.name == "raw.mp4"
    assert dataset.source == "raw"


def test_calibration_dataset_rejects_multiple_videos(tmp_path: Path) -> None:
    slug = "0088_test"
    record_dir = tmp_path / "raw" / slug
    record_dir.mkdir(parents=True)
    (record_dir / "a.mp4").write_bytes(b"a")
    (record_dir / "b.mp4").write_bytes(b"b")

    with pytest.raises(ValueError, match="Multiple mp4"):
        CalibrationDataset.from_slug(tmp_path, slug)


def test_calibration_dataset_rejects_missing_slug(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CalibrationDataset.from_slug(tmp_path, "missing")


def test_calibration_dataset_rejects_unsafe_slug(tmp_path: Path) -> None:
    with pytest.raises(UnsafeCalibrationPathError, match="path separators"):
        CalibrationDataset.from_slug(tmp_path, "../escape")
