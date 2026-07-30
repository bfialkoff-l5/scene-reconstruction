from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from scene_recon.calibration.manifest import FrameExtractManifest
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.scan import sha256_file


FRAME_EXTRACT_VERSION = "1.0.0"


def frame_image_name(frame_number: int) -> str:
    return f"{frame_number:06d}.png"


@dataclass(frozen=True)
class FrameExtractResult:
    cache_key: str
    cache_dir: Path
    images_dir: Path
    frame_numbers: tuple[int, ...]
    image_identities: dict[str, str]
    manifest: FrameExtractManifest
    cache_hit: bool


def frame_extract_cache_key(
    *,
    video_sha256: str,
    width: int,
    height: int,
    frame_numbers: tuple[int, ...],
) -> str:
    payload = {
        "video_sha256": video_sha256,
        "width": width,
        "height": height,
        "frame_numbers": list(frame_numbers),
        "extract_version": FRAME_EXTRACT_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cache_entry_dir(cache_root: Path, cache_key: str) -> Path:
    return cache_root / cache_key[:2] / cache_key


def _manifest_path(entry_dir: Path) -> Path:
    return entry_dir / "manifest.json"


def _images_dir(entry_dir: Path) -> Path:
    return entry_dir / "images"


def _cleanup_stale_temp_files(entry_dir: Path) -> None:
    if not entry_dir.is_dir():
        return
    for path in entry_dir.glob(".*.tmp"):
        path.unlink(missing_ok=True)


def _write_png_atomic(path: Path, bgr) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.parent / f".{path.stem}.part.png"
    if not cv2.imwrite(str(temp_path), bgr):
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"failed to write {path}")
    os.replace(temp_path, path)


def extract_frames_sequential(
    video_path: Path,
    frame_numbers: tuple[int, ...],
    images_dir: Path,
) -> dict[str, str]:
    """Decode the video once and write PNGs for the requested frame numbers."""
    images_dir.mkdir(parents=True, exist_ok=True)
    want = set(frame_numbers)
    if not want:
        raise ValueError("no frames to extract")

    identities: dict[str, str] = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    try:
        idx = 0
        while want:
            if not cap.grab():
                break
            if idx in want:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"failed to retrieve frame {idx}")
                image_name = frame_image_name(idx)
                out_path = images_dir / image_name
                _write_png_atomic(out_path, bgr)
                identities[image_name] = sha256_file(out_path)
                want.remove(idx)
            idx += 1
    finally:
        cap.release()

    if want:
        missing = sorted(want)[:5]
        raise RuntimeError(f"video ended before frames: {missing}...")

    return identities


def extract_frames_cached(
    *,
    video_path: Path,
    video_sha256: str,
    width: int,
    height: int,
    frame_numbers: tuple[int, ...],
    cache_root: Path,
) -> FrameExtractResult:
    ordered = tuple(sorted(set(frame_numbers)))
    cache_key = frame_extract_cache_key(
        video_sha256=video_sha256,
        width=width,
        height=height,
        frame_numbers=ordered,
    )
    entry_dir = cache_entry_dir(cache_root, cache_key)
    images_dir = _images_dir(entry_dir)
    manifest_path = _manifest_path(entry_dir)

    if manifest_path.is_file() and images_dir.is_dir():
        manifest = FrameExtractManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        expected_names = {frame_image_name(number) for number in ordered}
        if set(manifest.image_identities) == expected_names:
            for image_name, digest in manifest.image_identities.items():
                image_path = images_dir / image_name
                if not image_path.is_file() or sha256_file(image_path) != digest:
                    break
            else:
                return FrameExtractResult(
                    cache_key=cache_key,
                    cache_dir=entry_dir,
                    images_dir=images_dir,
                    frame_numbers=ordered,
                    image_identities=dict(manifest.image_identities),
                    manifest=manifest,
                    cache_hit=True,
                )

    _cleanup_stale_temp_files(entry_dir)
    if entry_dir.exists():
        shutil.rmtree(entry_dir)
    entry_dir.mkdir(parents=True, exist_ok=True)

    identities = extract_frames_sequential(video_path, ordered, images_dir)
    manifest = FrameExtractManifest(
        version=FrameExtractManifest.current_version(),
        video_sha256=video_sha256,
        width=width,
        height=height,
        frame_count=len(ordered),
        frame_numbers=list(ordered),
        image_identities=identities,
        extracted_at=datetime.now(timezone.utc),
        parameters={
            "extract_version": FRAME_EXTRACT_VERSION,
            "video_path": str(video_path),
        },
    )
    write_json_atomic(manifest_path, manifest.to_dict())
    return FrameExtractResult(
        cache_key=cache_key,
        cache_dir=entry_dir,
        images_dir=images_dir,
        frame_numbers=ordered,
        image_identities=identities,
        manifest=manifest,
        cache_hit=False,
    )


def hardlink_frame(
    source_path: Path,
    dest_path: Path,
) -> str:
    """Hardlink a shared extracted PNG into a per-bank project."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        dest_path.unlink()
    os.link(source_path, dest_path)
    return "hardlink"
