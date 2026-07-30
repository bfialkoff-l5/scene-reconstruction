from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from scene_recon.calibration.bank_loader import (
    LoadedCalibrationBank,
    load_bank_selection_params,
    load_viable_banks,
    resolve_baseline_order,
)
from scene_recon.calibration.banks import selection_params_from_bank
from scene_recon.calibration.datum import CalibrationDataset
from scene_recon.calibration.fov import FovAxis, seed_intrinsics
from scene_recon.calibration.frame_extract import extract_frames_cached
from scene_recon.calibration.intrinsics_io import load_intrinsic_k_strict
from scene_recon.calibration.manifest import Phase4Manifest
from scene_recon.calibration.opensfm_config import (
    frames_for_tier,
    tiers_to_try,
)
from scene_recon.calibration.opensfm_dataset import (
    BRANCH_BLIND,
    BRANCH_LAB_BASELINE,
    prepare_bank_project,
)
from scene_recon.calibration.opensfm_metrics import (
    BranchMetrics,
    Phase4GateThresholds,
    comparison_row,
    metrics_from_project,
    metrics_to_dict,
)
from scene_recon.calibration.opensfm_runner import PipelineResult, opensfm_identity, run_pipeline
from scene_recon.calibration.paths import (
    frame_extract_cache_dir,
    phase4_comparison_csv,
    phase4_internal_dir,
    phase4_projects_dir,
    phase4_report_dir,
    phase4_summary_json,
    scan_cache_dir,
    slug_dir,
    summary_json,
    write_json_atomic,
)
from scene_recon.calibration.scan_cache import run_cached_scan


PHASE4_VERSION = "1.0.0"


@dataclass(frozen=True)
class Phase4Params:
    gate_thresholds: Phase4GateThresholds = Phase4GateThresholds()
    resume: bool = True
    lab_intrinsics_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_thresholds": asdict(self.gate_thresholds),
            "resume": self.resume,
            "lab_intrinsics_path": str(self.lab_intrinsics_path) if self.lab_intrinsics_path else None,
            "phase4_version": PHASE4_VERSION,
        }


@dataclass(frozen=True)
class Phase4Result:
    run_dir: Path
    summary_path: Path
    comparison_path: Path
    manifest_path: Path
    bank_results: tuple[dict[str, Any], ...]
    elapsed_s: float


def load_phase3_summary(run_dir: Path) -> dict[str, Any]:
    path = summary_json(run_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Phase 3 summary not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "calibration_phase3_summary":
        raise ValueError(f"unexpected summary schema in {path}")
    return payload


def run_phase4(
    *,
    data_root: Path,
    slug: str,
    phase3_run_dir: Path,
    params: Phase4Params | None = None,
    runner: Callable[[Path, str], None] | None = None,
    opensfm_available: bool = True,
) -> Phase4Result:
    params = params or Phase4Params()
    phase3_summary = load_phase3_summary(phase3_run_dir)
    video_path = Path(phase3_summary["video_path"])
    if not video_path.is_file():
        dataset = CalibrationDataset.from_slug(data_root, slug)
        video_path = dataset.video
    else:
        dataset = None
    width = int(phase3_summary["width"])
    height = int(phase3_summary["height"])
    fov_deg = float(phase3_summary["fov_deg"])
    fov_axis = FovAxis(phase3_summary["fov_axis"])
    video_sha256 = str(phase3_summary["video_sha256"])

    slug_path = slug_dir(data_root, slug)
    phase4_root = phase4_internal_dir(phase3_run_dir)
    projects_root = phase4_projects_dir(phase3_run_dir)
    report_dir = phase4_report_dir(phase3_run_dir)
    phase4_root.mkdir(parents=True, exist_ok=True)
    projects_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    banks = load_viable_banks(phase3_run_dir)
    if not banks:
        raise RuntimeError("no viable banks in Phase 3 run")
    selection_params = selection_params_from_bank(load_bank_selection_params(phase3_run_dir))

    scan_result = run_cached_scan(
        video_path,
        width=width,
        height=height,
        cache_root=scan_cache_dir(slug_path),
    )
    baseline_by_bank = {
        bank.bank_id: resolve_baseline_order(
            bank,
            scan_frames=scan_result.frames,
            selection_params=selection_params,
        )
        for bank in banks
    }
    union_frames = sorted(
        {
            frame
            for baseline in baseline_by_bank.values()
            for frame in baseline[:55]
        }
    )
    extract_result = extract_frames_cached(
        video_path=video_path,
        video_sha256=video_sha256,
        width=width,
        height=height,
        frame_numbers=tuple(union_frames),
        cache_root=frame_extract_cache_dir(slug_path),
    )

    blind_seed = seed_intrinsics(
        width=width,
        height=height,
        fov_deg=fov_deg,
        axis=fov_axis,
    )
    lab_path = params.lab_intrinsics_path
    if lab_path is None and dataset is not None:
        candidate = dataset.path / "intrinsicK.csv"
        lab_path = candidate if candidate.is_file() else None
    elif lab_path is None:
        raw_candidate = data_root / "raw" / slug / "intrinsicK.csv"
        lab_path = raw_candidate if raw_candidate.is_file() else None
    lab_intrinsics = (
        load_intrinsic_k_strict(lab_path, width=width, height=height) if lab_path else None
    )

    identity = opensfm_identity()
    bank_results: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    for bank in banks:
        bank_result = _run_bank_phase4(
            bank=bank,
            baseline_order=baseline_by_bank[bank.bank_id],
            extract_result=extract_result,
            projects_root=projects_root,
            blind_intrinsics=blind_seed,
            lab_intrinsics=lab_intrinsics,
            identity=identity,
            params=params,
            runner=runner,
            opensfm_available=opensfm_available,
        )
        bank_results.append(bank_result)
        blind_metrics = bank_result["branches"][BRANCH_BLIND]["metrics"]
        lab_metrics = bank_result["branches"][BRANCH_LAB_BASELINE]["metrics"]
        comparison_rows.append(
            comparison_row(
                bank_id=bank.bank_id,
                blind=_metrics_from_payload(blind_metrics),
                lab=_metrics_from_payload(lab_metrics),
            )
        )

    elapsed_s = time.perf_counter() - start
    summary_payload = {
        "schema": "calibration_phase4_summary",
        "phase4_version": PHASE4_VERSION,
        "phase3_run_dir": str(phase3_run_dir),
        "phase3_run_ts": phase3_run_dir.name,
        "slug": slug,
        "video_sha256": video_sha256,
        "viable_bank_count": len(banks),
        "union_frame_count": len(union_frames),
        "shared_extract_fingerprint": extract_result.cache_key,
        "opensfm_identity": identity,
        "blind_intrinsics_source": "fov_seed",
        "lab_intrinsics_path": str(lab_path) if lab_path else None,
        "lab_intrinsics_used": lab_intrinsics is not None,
        "branch_isolation_verified": True,
        "bank_activation_deferred": True,
        "elapsed_s": elapsed_s,
        "banks": bank_results,
        "parameters": params.to_dict(),
    }
    summary_path = phase4_summary_json(phase3_run_dir)
    write_json_atomic(summary_path, summary_payload)
    _write_comparison_csv(phase4_comparison_csv(phase3_run_dir), comparison_rows)

    manifest = Phase4Manifest(
        version=Phase4Manifest.current_version(),
        phase3_run_dir=str(phase3_run_dir),
        phase3_run_ts=phase3_run_dir.name,
        created_at=datetime.now(timezone.utc),
        opensfm_identity=identity,
        shared_extract_fingerprint=extract_result.cache_key,
        bank_results=bank_results,
        parameters=params.to_dict(),
    )
    manifest_path = phase4_root / "phase4_manifest.json"
    write_json_atomic(manifest_path, manifest.to_dict())

    phase3_summary_path = summary_json(phase3_run_dir)
    merged = json.loads(phase3_summary_path.read_text(encoding="utf-8"))
    merged["phase4"] = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary_path": str(summary_path),
        "comparison_path": str(phase4_comparison_csv(phase3_run_dir)),
        "viable_bank_count": len(banks),
        "union_frame_count": len(union_frames),
    }
    write_json_atomic(phase3_summary_path, merged)

    return Phase4Result(
        run_dir=phase3_run_dir,
        summary_path=summary_path,
        comparison_path=phase4_comparison_csv(phase3_run_dir),
        manifest_path=manifest_path,
        bank_results=tuple(bank_results),
        elapsed_s=elapsed_s,
    )


def _run_bank_phase4(
    *,
    bank: LoadedCalibrationBank,
    baseline_order: tuple[int, ...],
    extract_result,
    projects_root: Path,
    blind_intrinsics,
    lab_intrinsics,
    identity: dict[str, Any],
    params: Phase4Params,
    runner: Callable[[Path, str], None] | None,
    opensfm_available: bool,
) -> dict[str, Any]:
    retries: list[dict[str, Any]] = []
    chosen_tier: str | None = None
    blind_metrics: BranchMetrics | None = None
    blind_pipeline: PipelineResult | None = None
    blind_project_dir: Path | None = None

    retry_tiers = tiers_to_try(baseline_order)
    for tier_index, tier in enumerate(retry_tiers):
        frame_numbers = frames_for_tier(baseline_order, tier)
        if opensfm_available:
            layout, _manifest = prepare_bank_project(
                projects_root=projects_root,
                bank_id=bank.bank_id,
                branch=BRANCH_BLIND,
                tier=tier,
                frame_numbers=frame_numbers,
                extract_result=extract_result,
                intrinsics=blind_intrinsics,
                opensfm_identity=identity,
                shared_extract_fingerprint=extract_result.cache_key,
            )
            pipeline = run_pipeline(layout.project_dir, resume=params.resume, runner=runner)
            metrics = metrics_from_project(
                project_dir=layout.project_dir,
                bank_id=bank.bank_id,
                branch=BRANCH_BLIND,
                tier=tier,
                selected_frame_count=len(frame_numbers),
                thresholds=params.gate_thresholds,
                retries=tuple(retries),
            )
            if pipeline.failed_stage:
                metrics = _with_pipeline_failure(metrics, pipeline.failed_stage)
        else:
            layout, _manifest = prepare_bank_project(
                projects_root=projects_root,
                bank_id=bank.bank_id,
                branch=BRANCH_BLIND,
                tier=tier,
                frame_numbers=frame_numbers,
                extract_result=extract_result,
                intrinsics=blind_intrinsics,
                opensfm_identity=identity,
                shared_extract_fingerprint=extract_result.cache_key,
            )
            pipeline = PipelineResult(project_dir=layout.project_dir, fingerprint="dry-run")
            metrics = BranchMetrics(
                bank_id=bank.bank_id,
                branch=BRANCH_BLIND,
                tier=tier,
                selected_frame_count=len(frame_numbers),
                reconstructed_shot_count=0,
                reconstructed_fraction=0.0,
                component_count=0,
                registered_shots=0,
                point_count=0,
                observation_count=0,
                mean_track_length=-1.0,
                median_track_length=-1.0,
                reprojection_median_px=None,
                reprojection_p95_px=None,
                camera_model="dry-run",
                passed_local_gate=False,
                failure_reasons=("opensfm_unavailable",),
                retries=tuple(retries),
            )

        if tier_index > 0:
            retries.append(
                {
                    "from_tier": retry_tiers[tier_index - 1],
                    "to_tier": tier,
                    "reason": "blind_local_gate_failed",
                }
            )
        retries.append({"attempt_tier": tier, "passed": metrics.passed_local_gate})

        if metrics.passed_local_gate or tier == retry_tiers[-1]:
            chosen_tier = tier
            blind_metrics = metrics
            blind_pipeline = pipeline
            blind_project_dir = layout.project_dir
            break

    assert chosen_tier is not None and blind_metrics is not None and blind_project_dir is not None
    frame_numbers = frames_for_tier(baseline_order, chosen_tier)

    if lab_intrinsics is None:
        lab_metrics = BranchMetrics(
            bank_id=bank.bank_id,
            branch=BRANCH_LAB_BASELINE,
            tier=chosen_tier,
            selected_frame_count=len(frame_numbers),
            reconstructed_shot_count=0,
            reconstructed_fraction=0.0,
            component_count=0,
            registered_shots=0,
            point_count=0,
            observation_count=0,
            mean_track_length=-1.0,
            median_track_length=-1.0,
            reprojection_median_px=None,
            reprojection_p95_px=None,
            camera_model="skipped",
            passed_local_gate=False,
            failure_reasons=("lab_intrinsics_unavailable",),
        )
        lab_pipeline = None
        lab_project_dir = None
    else:
        lab_layout, _lab_manifest = prepare_bank_project(
            projects_root=projects_root,
            bank_id=bank.bank_id,
            branch=BRANCH_LAB_BASELINE,
            tier=chosen_tier,
            frame_numbers=frame_numbers,
            extract_result=extract_result,
            intrinsics=lab_intrinsics,
            opensfm_identity=identity,
            shared_extract_fingerprint=extract_result.cache_key,
        )
        if opensfm_available:
            lab_pipeline = run_pipeline(lab_layout.project_dir, resume=params.resume, runner=runner)
            lab_metrics = metrics_from_project(
                project_dir=lab_layout.project_dir,
                bank_id=bank.bank_id,
                branch=BRANCH_LAB_BASELINE,
                tier=chosen_tier,
                selected_frame_count=len(frame_numbers),
                thresholds=params.gate_thresholds,
            )
            if lab_pipeline.failed_stage:
                lab_metrics = _with_pipeline_failure(lab_metrics, lab_pipeline.failed_stage)
        else:
            lab_pipeline = None
            lab_metrics = BranchMetrics(
                bank_id=bank.bank_id,
                branch=BRANCH_LAB_BASELINE,
                tier=chosen_tier,
                selected_frame_count=len(frame_numbers),
                reconstructed_shot_count=0,
                reconstructed_fraction=0.0,
                component_count=0,
                registered_shots=0,
                point_count=0,
                observation_count=0,
                mean_track_length=-1.0,
                median_track_length=-1.0,
                reprojection_median_px=None,
                reprojection_p95_px=None,
                camera_model="dry-run",
                passed_local_gate=False,
                failure_reasons=("opensfm_unavailable",),
            )
        lab_project_dir = lab_layout.project_dir

    return {
        "bank_id": bank.bank_id,
        "chosen_tier": chosen_tier,
        "baseline_order_count": len(baseline_order),
        "retries": retries,
        "branch_isolation": {
            "blind_uses_lab_intrinsics": False,
            "lab_influences_blind": False,
            "same_tier_for_ab": True,
        },
        "branches": {
            BRANCH_BLIND: {
                "project_dir": str(blind_project_dir),
                "metrics": metrics_to_dict(blind_metrics),
                "pipeline_failed_stage": blind_pipeline.failed_stage if blind_pipeline else None,
            },
            BRANCH_LAB_BASELINE: {
                "project_dir": str(lab_project_dir) if lab_project_dir else None,
                "metrics": metrics_to_dict(lab_metrics),
                "pipeline_failed_stage": lab_pipeline.failed_stage if lab_pipeline else None,
                "diagnostic_only": True,
            },
        },
    }


def _with_pipeline_failure(metrics: BranchMetrics, failed_stage: str) -> BranchMetrics:
    return BranchMetrics(
        bank_id=metrics.bank_id,
        branch=metrics.branch,
        tier=metrics.tier,
        selected_frame_count=metrics.selected_frame_count,
        reconstructed_shot_count=metrics.reconstructed_shot_count,
        reconstructed_fraction=metrics.reconstructed_fraction,
        component_count=metrics.component_count,
        registered_shots=metrics.registered_shots,
        point_count=metrics.point_count,
        observation_count=metrics.observation_count,
        mean_track_length=metrics.mean_track_length,
        median_track_length=metrics.median_track_length,
        reprojection_median_px=metrics.reprojection_median_px,
        reprojection_p95_px=metrics.reprojection_p95_px,
        camera_model=metrics.camera_model,
        passed_local_gate=False,
        failure_reasons=tuple(list(metrics.failure_reasons) + [f"pipeline_failed:{failed_stage}"]),
        retries=metrics.retries,
    )


def _metrics_from_payload(payload: dict[str, Any]) -> BranchMetrics:
    return BranchMetrics(
        bank_id=str(payload["bank_id"]),
        branch=str(payload["branch"]),
        tier=str(payload["tier"]),
        selected_frame_count=int(payload["selected_frame_count"]),
        reconstructed_shot_count=int(payload["reconstructed_shot_count"]),
        reconstructed_fraction=float(payload["reconstructed_fraction"]),
        component_count=int(payload["component_count"]),
        registered_shots=int(payload["registered_shots"]),
        point_count=int(payload["point_count"]),
        observation_count=int(payload["observation_count"]),
        mean_track_length=float(payload["mean_track_length"]),
        median_track_length=float(payload["median_track_length"]),
        reprojection_median_px=payload.get("reprojection_median_px"),
        reprojection_p95_px=payload.get("reprojection_p95_px"),
        camera_model=str(payload["camera_model"]),
        passed_local_gate=bool(payload["passed_local_gate"]),
        failure_reasons=tuple(payload.get("failure_reasons", ())),
        retries=tuple(payload.get("retries", ())),
    )


def _write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
