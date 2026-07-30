from __future__ import annotations

import json
from pathlib import Path

import pytest

from scene_recon.calibration.opensfm_runner import (
    OPENSFM_STAGES,
    project_fingerprint,
    run_pipeline,
    stage_marker_path,
)


def test_project_fingerprint_changes_when_image_list_changes(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "image_list.txt").write_text("000001.png\n", encoding="utf-8")
    (project / "config.yaml").write_text("matching_order_neighbors: 5\n", encoding="utf-8")
    first = project_fingerprint(project)
    (project / "image_list.txt").write_text("000001.png\n000002.png\n", encoding="utf-8")
    second = project_fingerprint(project)
    assert first != second


def test_run_pipeline_mocked_ordering_and_failure(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "image_list.txt").write_text("000001.png\n", encoding="utf-8")
    (project / "config.yaml").write_text("matching_order_neighbors: 1\n", encoding="utf-8")
    (project / "project_manifest.json").write_text(
        json.dumps({"frame_numbers": [1], "branch": "blind"}),
        encoding="utf-8",
    )

    calls: list[str] = []

    def runner(project_dir: Path, stage: str) -> None:
        calls.append(stage)
        if stage == "match_features":
            raise RuntimeError("boom")

    result = run_pipeline(project, resume=False, runner=runner)

    assert result.failed_stage == "match_features"
    assert calls == ["extract_metadata", "detect_features", "match_features"]
    assert stage_marker_path(project, "extract_metadata").is_file()
    assert not stage_marker_path(project, "create_tracks").exists()


def test_run_pipeline_resume_skips_matching_fingerprint(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "image_list.txt").write_text("000001.png\n", encoding="utf-8")
    (project / "config.yaml").write_text("matching_order_neighbors: 1\n", encoding="utf-8")
    (project / "project_manifest.json").write_text("{}", encoding="utf-8")

    calls: list[str] = []

    def runner(_project_dir: Path, stage: str) -> None:
        calls.append(stage)

    first = run_pipeline(project, resume=False, runner=runner)
    assert first.failed_stage is None
    assert calls == list(OPENSFM_STAGES)

    calls.clear()
    second = run_pipeline(project, resume=True, runner=runner)
    assert second.failed_stage is None
    assert calls == []
