from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from scene_recon.calibration.intrinsics_io import BrownIntrinsics
from scene_recon.calibration.opensfm_mask import apply_brown_mask_for_camera

PHASE4_CONFIG_VERSION = "1.0.0"

FORBIDDEN_PROJECT_FILES = frozenset(
    {
        "geo.txt",
        "ground_control_points.json",
        "reference_lla.json",
        "gcp_list.txt",
        "rotation_priors.json",
        "cameras.json",
        "intrinsicK.csv",
    }
)

FORBIDDEN_PROJECT_GLOBS = (
    "**/geo.txt",
    "**/ground_control_points.json",
    "**/reference_lla.json",
    "**/rotation_priors.json",
)

FORBIDDEN_EXIF_KEYS = frozenset(
    {
        "gps",
        "latitude",
        "longitude",
        "altitude",
        "opk_angles",
        "omega",
        "phi",
        "kappa",
        "compass",
    }
)

TIER_FRAME_COUNTS: dict[str, int] = {
    "compact": 20,
    "medium": 30,
    "baseline": 55,
}

TIER_RETRY_ORDER: tuple[str, ...] = ("compact", "medium", "baseline")


def calibration_camera_id(*, width: int, height: int) -> str:
    """Camera key that binds to EXIF-less PNGs (matches production Camera.camera_id)."""
    return f"v2   {width} {height} brown 0.85"


from scene_recon.calibration.frame_extract import frame_image_name


def build_pose_free_config(
    *,
    matching_order_neighbors: int,
    width: int,
    height: int,
    camera_id: str,
) -> dict[str, Any]:
    """Pose-free OpenSfM config: image-order matching, no GPS/rotation/GCP bundle terms."""
    config: dict[str, Any] = {
        "use_exif_size": True,
        "unknown_camera_models_are_different": False,
        "default_focal_prior": 0.85,
        "camera_projection_type": "BROWN",
        "matching_gps_distance": 0,
        "matching_gps_neighbors": 0,
        "matching_bow_gps_distance": 0,
        "matching_bow_gps_neighbors": 0,
        "matching_vlad_gps_distance": 0,
        "matching_vlad_gps_neighbors": 0,
        "matching_time_neighbors": 0,
        "matching_bow_neighbors": 0,
        "matching_vlad_neighbors": 0,
        "matching_order_neighbors": matching_order_neighbors,
        "bundle_use_gps": False,
        "bundle_use_rotation_prior": False,
        "bundle_use_gcp": False,
        "bundle_compensate_gps_bias": False,
        "optimize_camera_parameters": False,
        "brown_camera_parameter_optimize_mask": [],
    }
    return apply_brown_mask_for_camera(config, camera_id, [])


def config_fingerprint(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_config_yaml(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for key in sorted(config):
        value = config[key]
        lines.extend(_yaml_lines(key, value))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _yaml_lines(key: str, value: Any, indent: int = 0) -> list[str]:
    prefix = "  " * indent
    if isinstance(value, dict):
        lines = [f"{prefix}{key}:"]
        for subkey in sorted(value):
            lines.extend(_yaml_lines(subkey, value[subkey], indent + 1))
        return lines
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    elif value is None:
        rendered = "null"
    elif isinstance(value, list):
        rendered = json.dumps(value)
    else:
        rendered = str(value)
    return [f"{prefix}{key}: {rendered}"]


def brown_camera_from_intrinsics(
    intrinsics: BrownIntrinsics,
    *,
    camera_id: str,
) -> Any:
    """Build an OpenSfM Brown camera from pixel-space intrinsics."""
    from opensfm import pygeometry
    import numpy as np

    normalized = intrinsics.to_opensfm()
    camera = pygeometry.Camera.create_brown(
        normalized.focal,
        normalized.aspect_ratio,
        np.array([normalized.c_x, normalized.c_y], dtype=float),
        np.array(
            [normalized.k1, normalized.k2, normalized.k3, normalized.p1, normalized.p2],
            dtype=float,
        ),
    )
    camera.width = intrinsics.width
    camera.height = intrinsics.height
    camera.id = camera_id
    return camera


def opensfm_brown_mapping_report(intrinsics: BrownIntrinsics) -> dict[str, Any]:
    """Record pixel and OpenSfM-normalized Brown forms for audit."""
    normalized = intrinsics.to_opensfm()
    return {
        "pixel": {
            "fx": intrinsics.fx,
            "fy": intrinsics.fy,
            "cx": intrinsics.cx,
            "cy": intrinsics.cy,
            "k1": intrinsics.k1,
            "k2": intrinsics.k2,
            "p1": intrinsics.p1,
            "p2": intrinsics.p2,
            "k3": intrinsics.k3,
            "width": intrinsics.width,
            "height": intrinsics.height,
        },
        "opensfm": {
            "k1": normalized.k1,
            "k2": normalized.k2,
            "k3": normalized.k3,
            "p1": normalized.p1,
            "p2": normalized.p2,
            "focal": normalized.focal,
            "aspect_ratio": normalized.aspect_ratio,
            "c_x": normalized.c_x,
            "c_y": normalized.c_y,
        },
    }


def write_camera_models_overrides(
    path: Path,
    *,
    camera_id: str,
    intrinsics: BrownIntrinsics,
) -> dict[str, Any]:
    normalized = intrinsics.to_opensfm()
    payload = {
        camera_id: {
            "projection_type": "brown",
            "width": intrinsics.width,
            "height": intrinsics.height,
            "focal_x": normalized.focal,
            "focal_y": normalized.focal * normalized.aspect_ratio,
            "c_x": normalized.c_x,
            "c_y": normalized.c_y,
            "k1": normalized.k1,
            "k2": normalized.k2,
            "p1": normalized.p1,
            "p2": normalized.p2,
            "k3": normalized.k3,
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return opensfm_brown_mapping_report(intrinsics)


def assert_no_forbidden_priors(
    project_dir: Path,
    *,
    allow_generated_zero_reference: bool = False,
) -> None:
    """Fail if the project contains geospatial, pose, terrain, or production intrinsics."""
    project_dir = project_dir.resolve()
    for name in FORBIDDEN_PROJECT_FILES:
        path = project_dir / name
        if path.is_file():
            if (
                name == "reference_lla.json"
                and allow_generated_zero_reference
                and _is_zero_reference_lla(path)
            ):
                continue
            raise ValueError(f"forbidden calibration project file present: {path}")

    for pattern in FORBIDDEN_PROJECT_GLOBS:
        for path in project_dir.glob(pattern):
            if path.is_file():
                if (
                    path.name == "reference_lla.json"
                    and allow_generated_zero_reference
                    and _is_zero_reference_lla(path)
                ):
                    continue
                raise ValueError(f"forbidden calibration project file present: {path}")

    exif_dir = project_dir / "exif"
    if exif_dir.is_dir():
        for path in exif_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for key in FORBIDDEN_EXIF_KEYS:
                if key in payload and payload[key] not in (None, {}, [], ""):
                    raise ValueError(
                        f"forbidden EXIF key {key!r} in {path.relative_to(project_dir)}"
                    )
            gps = payload.get("gps")
            if isinstance(gps, dict) and any(gps.values()):
                raise ValueError(f"GPS metadata present in {path.relative_to(project_dir)}")


def _is_zero_reference_lla(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return all(float(payload.get(key, 0.0)) == 0.0 for key in ("latitude", "longitude", "altitude"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def matching_order_neighbors_for_frame_count(frame_count: int) -> int:
    if frame_count <= 1:
        return 0
    return max(1, frame_count - 1)


def tier_frame_count(tier: str) -> int:
    try:
        return TIER_FRAME_COUNTS[tier]
    except KeyError as exc:
        raise ValueError(f"unknown tier {tier!r}") from exc


def frames_for_tier(baseline_order: tuple[int, ...], tier: str) -> tuple[int, ...]:
    count = min(tier_frame_count(tier), len(baseline_order))
    if count <= 0:
        raise ValueError(f"baseline_order is empty; cannot build tier {tier!r}")
    return tuple(baseline_order[:count])


def tiers_to_try(baseline_order: tuple[int, ...]) -> tuple[str, ...]:
    available = [
        tier
        for tier in TIER_RETRY_ORDER
        if len(baseline_order) >= min(5, tier_frame_count(tier))
    ]
    if not available:
        return (TIER_RETRY_ORDER[0],)
    deduped: list[str] = []
    previous_count = -1
    for tier in available:
        count = len(frames_for_tier(baseline_order, tier))
        if count > previous_count:
            deduped.append(tier)
            previous_count = count
    return tuple(deduped)
