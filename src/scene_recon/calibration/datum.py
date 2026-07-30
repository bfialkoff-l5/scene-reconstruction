from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from scene_recon.calibration.paths import validate_slug

CALIBRATION_INPUT_SOURCES = ("raw", "calibration-input")
"""Input roots searched in order by :meth:`CalibrationDataset.from_slug`.

``raw`` is checked before ``calibration-input``; when both directories exist for
the same slug, the ``raw`` tree wins.
"""


@dataclass(frozen=True)
class CalibrationDataset:
    """Video-only calibration input, independent of production Record."""

    path: Path
    slug: str
    video: Path
    data_root: Path
    source: str

    @classmethod
    def from_slug(cls, data_root: Path, slug: str) -> CalibrationDataset:
        """Discover calibration input for *slug*.

        Searches ``{data_root}/raw/{slug}`` first, then
        ``{data_root}/calibration-input/{slug}``. When both directories exist,
        ``raw`` takes precedence over ``calibration-input``.
        """
        validate_slug(slug)
        for source in CALIBRATION_INPUT_SOURCES:
            candidate = data_root / source / slug
            if candidate.is_dir():
                return cls.from_path(candidate)
        raise FileNotFoundError(
            f"No calibration input found for slug {slug!r} under "
            f"{data_root}/raw or {data_root}/calibration-input"
        )

    @classmethod
    def from_path(cls, path: str | Path) -> CalibrationDataset:
        resolved = Path(path).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Calibration input path not found: {resolved}")

        parent_name = resolved.parent.name
        if parent_name not in CALIBRATION_INPUT_SOURCES:
            raise ValueError(
                f"Expected path under .../{{raw|calibration-input}}/{{slug}}, "
                f"got parent {parent_name!r}"
            )

        videos = sorted(resolved.glob("*.mp4"))
        if not videos:
            raise FileNotFoundError(f"No mp4 files found in {resolved}")
        if len(videos) > 1:
            names = ", ".join(video.name for video in videos)
            raise ValueError(
                f"Multiple mp4 files in {resolved}: {names}. "
                "Calibration expects exactly one video."
            )

        return cls(
            path=resolved,
            slug=resolved.name,
            video=videos[0],
            data_root=resolved.parent.parent,
            source=parent_name,
        )

    def frame_size(self) -> tuple[int, int]:
        cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {self.video}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()

        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"invalid frame size from {self.video}: {width}x{height}"
            )
        return width, height
