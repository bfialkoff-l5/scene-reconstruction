from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scene_recon.calibration.frame_extract import FrameExtractResult, frame_image_name, hardlink_frame
from scene_recon.calibration.intrinsics_io import BrownIntrinsics
from scene_recon.calibration.manifest import OpenSfMProjectManifest
from scene_recon.calibration.opensfm_config import (
    PHASE4_CONFIG_VERSION,
    assert_no_forbidden_priors,
    build_pose_free_config,
    calibration_camera_id,
    config_fingerprint,
    matching_order_neighbors_for_frame_count,
    opensfm_brown_mapping_report,
    write_camera_models_overrides,
    write_config_yaml,
)
from scene_recon.calibration.paths import write_json_atomic


BRANCH_BLIND = "blind"
BRANCH_LAB_BASELINE = "lab_baseline"


@dataclass(frozen=True)
class BankProjectLayout:
    project_dir: Path
    images_dir: Path
    manifest_path: Path
    link_manifest_path: Path


def project_dir(
    projects_root: Path,
    *,
    bank_id: str,
    branch: str,
    tier: str,
) -> Path:
    return projects_root / bank_id / branch / tier


def prepare_bank_project(
    *,
    projects_root: Path,
    bank_id: str,
    branch: str,
    tier: str,
    frame_numbers: tuple[int, ...],
    extract_result: FrameExtractResult,
    intrinsics: BrownIntrinsics,
    opensfm_identity: dict[str, Any],
    shared_extract_fingerprint: str,
) -> tuple[BankProjectLayout, OpenSfMProjectManifest]:
    if branch not in {BRANCH_BLIND, BRANCH_LAB_BASELINE}:
        raise ValueError(f"unknown branch {branch!r}")

    layout = BankProjectLayout(
        project_dir=project_dir(projects_root, bank_id=bank_id, branch=branch, tier=tier),
        images_dir=project_dir(projects_root, bank_id=bank_id, branch=branch, tier=tier) / "images",
        manifest_path=project_dir(projects_root, bank_id=bank_id, branch=branch, tier=tier)
        / "project_manifest.json",
        link_manifest_path=project_dir(projects_root, bank_id=bank_id, branch=branch, tier=tier)
        / "image_links.json",
    )
    if layout.project_dir.exists():
        _clear_project_dir(layout.project_dir)
    layout.images_dir.mkdir(parents=True, exist_ok=True)

    camera_id = calibration_camera_id(width=intrinsics.width, height=intrinsics.height)
    config = build_pose_free_config(
        matching_order_neighbors=matching_order_neighbors_for_frame_count(len(frame_numbers)),
        width=intrinsics.width,
        height=intrinsics.height,
        camera_id=camera_id,
    )
    write_config_yaml(layout.project_dir / "config.yaml", config)

    image_names = [frame_image_name(number) for number in frame_numbers]
    with (layout.project_dir / "image_list.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(f"images/{image_name}" for image_name in image_names))
        handle.write("\n")

    link_records: list[dict[str, Any]] = []
    for frame_number, image_name in zip(frame_numbers, image_names, strict=True):
        source = extract_result.images_dir / image_name
        dest = layout.images_dir / image_name
        mode = hardlink_frame(source, dest)
        link_records.append(
            {
                "image_name": image_name,
                "frame_number": frame_number,
                "source": str(source),
                "dest": str(dest),
                "mode": mode,
            }
        )

    brown_report = write_camera_models_overrides(
        layout.project_dir / "camera_models_overrides.json",
        camera_id=camera_id,
        intrinsics=intrinsics,
    )
    assert_no_forbidden_priors(layout.project_dir)

    manifest = OpenSfMProjectManifest(
        version=OpenSfMProjectManifest.current_version(),
        bank_id=bank_id,
        branch=branch,
        tier=tier,
        tier_frame_count=len(frame_numbers),
        frame_numbers=list(frame_numbers),
        image_names=image_names,
        camera_id=camera_id,
        config_fingerprint=config_fingerprint(config),
        opensfm_identity=dict(opensfm_identity),
        link_mode="hardlink",
        shared_extract_fingerprint=shared_extract_fingerprint,
        created_at=datetime.now(timezone.utc),
        parameters={
            "phase4_config_version": PHASE4_CONFIG_VERSION,
            "brown_mapping": brown_report,
            "branch_isolation": {
                "branch": branch,
                "uses_lab_intrinsics": branch == BRANCH_LAB_BASELINE,
                "influences_blind": False,
            },
        },
    )
    write_json_atomic(layout.manifest_path, manifest.to_dict())
    write_json_atomic(
        layout.link_manifest_path,
        {
            "schema": "phase4_image_links",
            "link_mode": "hardlink",
            "links": link_records,
        },
    )
    return layout, manifest


def _clear_project_dir(project_dir: Path) -> None:
    for child in sorted(project_dir.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    if project_dir.exists():
        for entry in project_dir.iterdir():
            if entry.is_file():
                entry.unlink()
            elif entry.is_dir():
                _clear_project_dir(entry)
                entry.rmdir()
