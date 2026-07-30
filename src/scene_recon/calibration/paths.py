from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RUN_TS_PATTERN = re.compile(r"^\d{14}$")


class UnsafeCalibrationPathError(ValueError):
    """Raised when a slug or run timestamp would escape calibration-results."""


def validate_slug(slug: str) -> str:
    if not slug or slug in {".", ".."}:
        raise UnsafeCalibrationPathError(f"invalid calibration slug: {slug!r}")
    if "/" in slug or "\\" in slug or ".." in slug:
        raise UnsafeCalibrationPathError(
            f"calibration slug must not contain path separators or '..': {slug!r}"
        )
    if not _SLUG_PATTERN.match(slug):
        raise UnsafeCalibrationPathError(
            f"calibration slug must match {_SLUG_PATTERN.pattern!r}, got {slug!r}"
        )
    return slug


def validate_run_ts(run_ts: str) -> str:
    if not _RUN_TS_PATTERN.fullmatch(run_ts):
        raise UnsafeCalibrationPathError(
            f"run timestamp must be exactly 14 digits (YYYYMMDDHHMMSS), got {run_ts!r}"
        )
    return run_ts


def _resolved_under(base: Path, candidate: Path) -> Path:
    base_resolved = base.resolve()
    candidate_resolved = candidate.resolve()
    if not candidate_resolved.is_relative_to(base_resolved):
        raise UnsafeCalibrationPathError(
            f"path {candidate_resolved} escapes calibration root {base_resolved}"
        )
    return candidate_resolved


def stamp_run_ts(when: datetime | None = None) -> str:
    return (when or datetime.now(timezone.utc)).strftime("%Y%m%d%H%M%S")


def calibration_results_dir(data_root: Path) -> Path:
    return data_root / "calibration-results"


def slug_dir(data_root: Path, slug: str) -> Path:
    validate_slug(slug)
    root = calibration_results_dir(data_root)
    return _resolved_under(root, root / slug)


def cache_dir(slug_dir_path: Path) -> Path:
    return slug_dir_path / ".cache"


def scan_cache_dir(slug_dir_path: Path) -> Path:
    return cache_dir(slug_dir_path) / "scan"


def descriptors_cache_dir(slug_dir_path: Path) -> Path:
    return cache_dir(slug_dir_path) / "descriptors"


def pair_geometry_cache_dir(slug_dir_path: Path) -> Path:
    return cache_dir(slug_dir_path) / "pair_geometry"


def motion_timeline_cache_dir(slug_dir_path: Path) -> Path:
    return cache_dir(slug_dir_path) / "motion_timeline"


def features_cache_dir(slug_dir_path: Path) -> Path:
    return cache_dir(slug_dir_path) / "features"


def frame_extract_cache_dir(slug_dir_path: Path) -> Path:
    return cache_dir(slug_dir_path) / "frame_extract"


def runs_dir(slug_dir_path: Path) -> Path:
    return slug_dir_path / "runs"


def run_dir(slug_dir_path: Path, run_ts: str) -> Path:
    validate_run_ts(run_ts)
    base = runs_dir(slug_dir_path)
    return _resolved_under(slug_dir_path, base / run_ts)


def list_runs(slug_dir_path: Path) -> list[Path]:
    base = runs_dir(slug_dir_path)
    if not base.is_dir():
        return []
    runs = [p for p in base.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 14]
    return sorted(runs, key=lambda p: p.name)


def latest_run(slug_dir_path: Path) -> Path:
    runs = list_runs(slug_dir_path)
    if not runs:
        raise FileNotFoundError(f"No runs found under {runs_dir(slug_dir_path)}")
    return runs[-1]


def resolve_run(slug_dir_path: Path, run_ts: str | None = None) -> Path:
    if run_ts:
        validate_run_ts(run_ts)
        path = run_dir(slug_dir_path, run_ts)
        if not path.is_dir():
            raise FileNotFoundError(f"Run not found: {path}")
        return path
    return latest_run(slug_dir_path)


def calibrate_json(run_dir_path: Path) -> Path:
    return run_dir_path / "calibrate.json"


def scan_csv(run_dir_path: Path) -> Path:
    return run_dir_path / "scan.csv"


def pair_edges_parquet(run_dir_path: Path) -> Path:
    return run_dir_path / "pair_edges.parquet"


def selection_csv(run_dir_path: Path) -> Path:
    return run_dir_path / "selection.csv"


def motion_timeline_csv(run_dir_path: Path) -> Path:
    return run_dir_path / "motion_timeline.csv"


def motion_windows_csv(run_dir_path: Path) -> Path:
    return run_dir_path / "motion_windows.csv"


def calibration_banks_json(run_dir_path: Path) -> Path:
    return run_dir_path / "calibration_banks.json"


def banks_dir(run_dir_path: Path) -> Path:
    return run_dir_path / "banks"


def summary_json(run_dir_path: Path) -> Path:
    return run_dir_path / "summary.json"


def frames_csv(run_dir_path: Path) -> Path:
    return run_dir_path / "frames.csv"


def previews_dir(run_dir_path: Path) -> Path:
    return run_dir_path / "previews"


def preview_video(previews_dir_path: Path) -> Path:
    return previews_dir_path / "selected_frames.mp4"


def bank_contact_sheet(previews_dir_path: Path, bank_id: str) -> Path:
    validate_slug(bank_id)
    return previews_dir_path / f"{bank_id}.jpg"


def internal_dir(run_dir_path: Path) -> Path:
    return run_dir_path / ".internal"


def flow_motion_timeline_png(report_dir_path: Path) -> Path:
    return report_dir_path / "flow_motion_timeline.png"


def selected_motion_windows_png(report_dir_path: Path) -> Path:
    return report_dir_path / "selected_motion_windows.png"


def affine_residual_motion_map_png(report_dir_path: Path) -> Path:
    return report_dir_path / "affine_residual_motion_map.png"


def bank_match_graphs_png(report_dir_path: Path) -> Path:
    return report_dir_path / "bank_match_graphs.png"


def bank_feature_heatmaps_png(report_dir_path: Path) -> Path:
    return report_dir_path / "bank_feature_heatmaps.png"


def bank_motion_diversity_png(report_dir_path: Path) -> Path:
    return report_dir_path / "bank_motion_diversity.png"


def intrinsic_k_seed(run_dir_path: Path) -> Path:
    return run_dir_path / "intrinsicK.seed.csv"


def intrinsic_k_candidate(run_dir_path: Path) -> Path:
    return run_dir_path / "intrinsicK.candidate.csv"


def intrinsic_k_accepted(run_dir_path: Path) -> Path:
    return run_dir_path / "intrinsicK.csv"


def opensfm_dir(run_dir_path: Path) -> Path:
    return run_dir_path / "opensfm"


def phase4_summary_json(run_dir_path: Path) -> Path:
    return run_dir_path / "phase4_summary.json"


def phase4_comparison_csv(run_dir_path: Path) -> Path:
    return run_dir_path / "phase4_comparison.csv"


def phase4_internal_dir(run_dir_path: Path) -> Path:
    return internal_dir(run_dir_path) / "phase4"


def phase4_projects_dir(run_dir_path: Path) -> Path:
    return phase4_internal_dir(run_dir_path) / "projects"


def phase4_report_dir(run_dir_path: Path) -> Path:
    return phase4_internal_dir(run_dir_path) / "report"


def phase5_summary_json(run_dir_path: Path) -> Path:
    return run_dir_path / "phase5_summary.json"


def phase5_internal_dir(run_dir_path: Path) -> Path:
    return internal_dir(run_dir_path) / "phase5"


def phase5_report_dir(run_dir_path: Path) -> Path:
    return phase5_internal_dir(run_dir_path) / "report"


def stage_convergence_png(report_dir_path: Path) -> Path:
    return report_dir_path / "stage_convergence.png"


def reprojection_by_stage_png(report_dir_path: Path) -> Path:
    return report_dir_path / "reprojection_by_stage.png"


def distortion_curve_by_stage_png(report_dir_path: Path) -> Path:
    return report_dir_path / "distortion_curve_by_stage.png"


def residual_vectors_by_stage_png(report_dir_path: Path) -> Path:
    return report_dir_path / "residual_vectors_by_stage.png"


def trials_dir(run_dir_path: Path) -> Path:
    return run_dir_path / "trials"


def validation_dir(run_dir_path: Path) -> Path:
    return run_dir_path / "validation"


PHASE1_EVIDENCE_SLUG = "phase1-opensfm-evidence"
PHASE2_EVIDENCE_SLUG = "phase2-scan-evidence"
PHASE3_EVIDENCE_SLUG = "phase3-pair-selection-evidence"


def phase1_evidence_run_dir(data_root: Path, run_ts: str | None = None) -> Path:
    slug_path = slug_dir(data_root, PHASE1_EVIDENCE_SLUG)
    if run_ts is None:
        run_ts = stamp_run_ts()
    return run_dir(slug_path, run_ts)


def phase2_evidence_run_dir(data_root: Path, run_ts: str | None = None) -> Path:
    slug_path = slug_dir(data_root, PHASE2_EVIDENCE_SLUG)
    if run_ts is None:
        run_ts = stamp_run_ts()
    return run_dir(slug_path, run_ts)


def parameter_lock_matrix_png(report_dir_path: Path) -> Path:
    return report_dir_path / "parameter_lock_matrix.png"


def covariance_correlation_png(report_dir_path: Path) -> Path:
    return report_dir_path / "covariance_correlation.png"


def opensfm_regression_json(report_dir_path: Path) -> Path:
    return report_dir_path / "opensfm_regression.json"


def calibration_report_dir(run_dir_path: Path) -> Path:
    return run_dir_path / "calibration_report"


def contracts_json(report_dir_path: Path) -> Path:
    return report_dir_path / "contracts.json"


def intrinsic_roundtrip_json(report_dir_path: Path) -> Path:
    return report_dir_path / "intrinsic_roundtrip.json"


def video_scan_timeline_png(report_dir_path: Path) -> Path:
    return report_dir_path / "video_scan_timeline.png"


def scan_reject_reasons_png(report_dir_path: Path) -> Path:
    return report_dir_path / "scan_reject_reasons.png"


def feature_occupancy_examples_png(report_dir_path: Path) -> Path:
    return report_dir_path / "feature_occupancy_examples.png"


def phase3_evidence_run_dir(data_root: Path, run_ts: str | None = None) -> Path:
    slug_path = slug_dir(data_root, PHASE3_EVIDENCE_SLUG)
    if run_ts is None:
        run_ts = stamp_run_ts()
    return run_dir(slug_path, run_ts)


def pair_graph_png(report_dir_path: Path) -> Path:
    return report_dir_path / "pair_graph.png"


def geometry_distributions_png(report_dir_path: Path) -> Path:
    return report_dir_path / "geometry_distributions.png"


def selected_timeline_png(report_dir_path: Path) -> Path:
    return report_dir_path / "selected_timeline.png"


def selected_feature_heatmap_png(report_dir_path: Path) -> Path:
    return report_dir_path / "selected_feature_heatmap.png"


def diversity_coverage_png(report_dir_path: Path) -> Path:
    return report_dir_path / "diversity_coverage.png"


def pair_health_json(report_dir_path: Path) -> Path:
    return report_dir_path / "pair_health.json"


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
        prefix=f".{path.name}.",
        suffix=".tmp",
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temp_path = handle.name
    os.replace(temp_path, path)
