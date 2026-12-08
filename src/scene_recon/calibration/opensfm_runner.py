from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from scene_recon.calibration.opensfm_config import assert_no_forbidden_priors
from scene_recon.calibration.paths import write_json_atomic

OPENSFM_STAGES: tuple[str, ...] = (
    "extract_metadata",
    "detect_features",
    "match_features",
    "create_tracks",
    "reconstruct",
    "compute_statistics",
)

STAGE_ACTIONS: dict[str, str] = {
    "extract_metadata": "scene_recon.calibration.opensfm_runner:_run_extract_metadata",
    "detect_features": "scene_recon.calibration.opensfm_runner:_run_detect_features",
    "match_features": "scene_recon.calibration.opensfm_runner:_run_match_features",
    "create_tracks": "scene_recon.calibration.opensfm_runner:_run_create_tracks",
    "reconstruct": "scene_recon.calibration.opensfm_runner:_run_reconstruct",
    "compute_statistics": "scene_recon.calibration.opensfm_runner:_run_compute_statistics",
}


@dataclass(frozen=True)
class StageResult:
    stage: str
    command: list[str]
    elapsed_s: float
    returncode: int
    log_path: Path
    fingerprint: str
    skipped: bool = False


@dataclass
class PipelineResult:
    project_dir: Path
    fingerprint: str
    stages: list[StageResult] = field(default_factory=list)
    failed_stage: str | None = None
    failure_reason: str | None = None


def opensfm_identity() -> dict[str, Any]:
    try:
        import opensfm

        version = getattr(opensfm, "__version__", "unknown")
    except ImportError:
        version = "unavailable"
    commit = _read_opensfm_commit()
    return {
        "opensfm_python_version": version,
        "opensfm_commit": commit,
        "runner": "python-api",
    }


def _read_opensfm_commit() -> str:
    repo_root = Path(__file__).resolve().parents[3] / "third_party" / "opensfm"
    git_head = repo_root / ".git"
    if git_head.is_file():
        ref = git_head.read_text(encoding="utf-8").strip().split(":")[-1]
        ref_path = repo_root / ".git" / ref
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()[:12]
    if (repo_root / ".git" / "HEAD").is_file():
        head = (repo_root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head.split(" ", 1)[1]
            ref_path = repo_root / ".git" / ref
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()[:12]
    return "unknown"


def project_fingerprint(project_dir: Path) -> str:
  manifest_path = project_dir / "project_manifest.json"
  config_path = project_dir / "config.yaml"
  image_list_path = project_dir / "image_list.txt"
  payload = {
      "project_manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None,
      "config": config_path.read_text(encoding="utf-8") if config_path.is_file() else None,
      "image_list": image_list_path.read_text(encoding="utf-8") if image_list_path.is_file() else None,
      "stages": OPENSFM_STAGES,
  }
  canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
  return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stage_marker_path(project_dir: Path, stage: str) -> Path:
    return project_dir / ".stage_markers" / f"{stage}.json"


def pipeline_marker_path(project_dir: Path) -> Path:
    return project_dir / ".stage_markers" / "pipeline_complete.json"


def stage_command(project_dir: Path, stage: str) -> list[str]:
    return ["opensfm", stage, str(project_dir)]


def run_stage(
    project_dir: Path,
    stage: str,
    *,
    runner: Callable[[Path, str], None] | None = None,
) -> StageResult:
    if stage not in OPENSFM_STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    assert_no_forbidden_priors(
        project_dir,
        allow_generated_zero_reference=stage != "extract_metadata",
    )
    fingerprint = project_fingerprint(project_dir)
    log_dir = project_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stage}.log"
    command = stage_command(project_dir, stage)
    start = time.perf_counter()
    error: Exception | None = None
    returncode = 0
    try:
        if runner is not None:
            runner(project_dir, stage)
        else:
            _run_stage_python(project_dir, stage, log_path)
    except Exception as exc:
        error = exc
        returncode = 1
        log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
    elapsed = time.perf_counter() - start

    marker = {
        "stage": stage,
        "command": command,
        "fingerprint": fingerprint,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed,
        "returncode": returncode,
        "log_path": str(log_path),
    }
    marker_path = stage_marker_path(project_dir, stage)
    write_json_atomic(marker_path, marker)
    result = StageResult(
        stage=stage,
        command=command,
        elapsed_s=elapsed,
        returncode=returncode,
        log_path=log_path,
        fingerprint=fingerprint,
    )
    if error is not None:
        raise error
    return result


def run_pipeline(
    project_dir: Path,
    *,
    resume: bool = True,
    runner: Callable[[Path, str], None] | None = None,
) -> PipelineResult:
    fingerprint = project_fingerprint(project_dir)
    result = PipelineResult(project_dir=project_dir, fingerprint=fingerprint)
    for stage in OPENSFM_STAGES:
        marker_path = stage_marker_path(project_dir, stage)
        if resume and marker_path.is_file():
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("fingerprint") == fingerprint and marker.get("returncode") == 0:
                result.stages.append(
                    StageResult(
                        stage=stage,
                        command=marker.get("command", stage_command(project_dir, stage)),
                        elapsed_s=float(marker.get("elapsed_s", 0.0)),
                        returncode=0,
                        log_path=Path(marker.get("log_path", project_dir / "logs" / f"{stage}.log")),
                        fingerprint=fingerprint,
                        skipped=True,
                    )
                )
                continue
        try:
            stage_result = run_stage(project_dir, stage, runner=runner)
            result.stages.append(stage_result)
        except Exception as exc:
            result.failed_stage = stage
            result.failure_reason = str(exc)
            break

    if result.failed_stage is None:
        write_json_atomic(
            pipeline_marker_path(project_dir),
            {
                "fingerprint": fingerprint,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "stages": [stage.stage for stage in result.stages],
            },
        )
    return result


def _run_stage_python(project_dir: Path, stage: str, log_path: Path) -> None:
    from opensfm.dataset import DataSet

    data = DataSet(str(project_dir))
    try:
        if stage == "extract_metadata":
            _run_extract_metadata(data)
            _assert_expected_camera_binding(data, project_dir)
        elif stage == "detect_features":
            _run_detect_features(data)
        elif stage == "match_features":
            _run_match_features(data)
        elif stage == "create_tracks":
            _run_create_tracks(data)
        elif stage == "reconstruct":
            _run_reconstruct(data)
            _assert_expected_camera_binding(data, project_dir, check_reconstruction=True)
        elif stage == "compute_statistics":
            _run_compute_statistics(data)
        else:
            raise ValueError(f"unsupported stage {stage!r}")
    finally:
        data.clean_up()
    log_path.write_text(f"completed {stage}\n", encoding="utf-8")


def _run_extract_metadata(data) -> None:
    from opensfm.actions import extract_metadata

    extract_metadata.run_dataset(data)


def _assert_expected_camera_binding(
    data,
    project_dir: Path,
    *,
    check_reconstruction: bool = False,
) -> None:
    manifest = json.loads(
        (project_dir / "project_manifest.json").read_text(encoding="utf-8")
    )
    expected_camera_id = str(manifest["camera_id"])
    image_names = [str(name) for name in manifest["image_names"]]

    mismatched_images = {
        image_name: data.load_exif(image_name).get("camera")
        for image_name in image_names
        if data.load_exif(image_name).get("camera") != expected_camera_id
    }
    if mismatched_images:
        raise RuntimeError(
            f"calibration camera override did not bind to images: {mismatched_images}"
        )

    overrides = json.loads(
        (project_dir / "camera_models_overrides.json").read_text(encoding="utf-8")
    )
    models = json.loads(
        (project_dir / "camera_models.json").read_text(encoding="utf-8")
    )
    if expected_camera_id not in models:
        raise RuntimeError(
            f"expected calibration camera {expected_camera_id!r} missing from camera_models.json"
        )
    expected_model = overrides[expected_camera_id]
    actual_model = models[expected_camera_id]
    parameter_names = (
        "focal_x",
        "focal_y",
        "c_x",
        "c_y",
        "k1",
        "k2",
        "k3",
        "p1",
        "p2",
    )
    mismatched_parameters = {
        name: (actual_model.get(name), expected_model.get(name))
        for name in parameter_names
        if abs(float(actual_model.get(name, 0.0)) - float(expected_model.get(name, 0.0)))
        > 1e-12
    }
    if mismatched_parameters:
        raise RuntimeError(
            "calibration camera model differs from requested override: "
            f"{mismatched_parameters}"
        )

    if check_reconstruction:
        unexpected_shot_cameras = {
            shot.id: shot.camera.id
            for reconstruction in data.load_reconstruction()
            for shot in reconstruction.shots.values()
            if shot.camera.id != expected_camera_id
        }
        if unexpected_shot_cameras:
            raise RuntimeError(
                "reconstruction shots use unexpected cameras: "
                f"{unexpected_shot_cameras}"
            )


def _run_detect_features(data) -> None:
    from opensfm.actions import detect_features

    detect_features.run_dataset(data)


def _run_match_features(data) -> None:
    from opensfm.actions import match_features

    match_features.run_dataset(data)


def _run_create_tracks(data) -> None:
    from opensfm.actions import create_tracks

    create_tracks.run_dataset(data)


def _run_reconstruct(data) -> None:
    from opensfm.actions import reconstruct

    reconstruct.run_dataset(data)


def _run_compute_statistics(data) -> None:
    from opensfm.actions import compute_statistics

    compute_statistics.run_dataset(data, diagram_max_points=-1)


def run_stage_subprocess(project_dir: Path, stage: str) -> StageResult:
    command = stage_command(project_dir, stage)
    log_path = project_dir / "logs" / f"{stage}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    log_path.write_text(
        "\n".join(
            [
                f"command: {' '.join(command)}",
                f"returncode: {completed.returncode}",
                "--- stdout ---",
                completed.stdout,
                "--- stderr ---",
                completed.stderr,
            ]
        ),
        encoding="utf-8",
    )
    fingerprint = project_fingerprint(project_dir)
    elapsed = time.perf_counter() - start
    if completed.returncode != 0:
        raise RuntimeError(f"{stage} failed with return code {completed.returncode}")
    marker = {
        "stage": stage,
        "command": command,
        "fingerprint": fingerprint,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed,
        "returncode": completed.returncode,
        "log_path": str(log_path),
    }
    write_json_atomic(stage_marker_path(project_dir, stage), marker)
    return StageResult(
        stage=stage,
        command=command,
        elapsed_s=elapsed,
        returncode=completed.returncode,
        log_path=log_path,
        fingerprint=fingerprint,
    )
