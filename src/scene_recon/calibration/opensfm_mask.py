from __future__ import annotations

from typing import Any

BROWN_PARAM_COUNT = 9

# OpenSfM Brown vector order (indices 0..8).
BROWN_PARAM_NAMES: tuple[str, ...] = (
    "k1",
    "k2",
    "k3",
    "p1",
    "p2",
    "focal",
    "aspect_ratio",
    "c_x",
    "c_y",
)

BROWN_PARAM_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(BROWN_PARAM_NAMES)
}


def brown_mask_for(*names: str) -> list[int]:
    """Return sorted unique Brown parameter indices for the given names."""
    indices: list[int] = []
    for name in names:
        if name not in BROWN_PARAM_INDEX:
            raise ValueError(f"unknown Brown parameter {name!r}")
        indices.append(BROWN_PARAM_INDEX[name])
    return sorted(set(indices))


def apply_brown_mask_to_config(
    config: dict[str, Any],
    mask: list[int] | None,
) -> dict[str, Any]:
    """Return a copy of *config* with an explicit Brown optimization mask."""
    updated = dict(config)
    updated["brown_camera_parameter_optimize_mask"] = mask
    return updated


def apply_brown_mask_for_camera(
    config: dict[str, Any],
    camera_id: str,
    mask: list[int],
) -> dict[str, Any]:
    """Return a copy of *config* with a per-camera Brown optimization mask."""
    updated = dict(config)
    per_camera = dict(updated.get("brown_camera_parameter_optimize_masks") or {})
    per_camera[camera_id] = mask
    updated["brown_camera_parameter_optimize_masks"] = per_camera
    return updated


def validate_brown_mask(mask: list[int]) -> list[int]:
    """Validate and return a sorted unique Brown mask."""
    unique = sorted(set(mask))
    for index in unique:
        if index < 0 or index >= BROWN_PARAM_COUNT:
            raise ValueError(
                f"Brown parameter index {index} is out of range "
                f"[0, {BROWN_PARAM_COUNT - 1}]"
            )
    return unique
