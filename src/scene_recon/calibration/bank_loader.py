from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scene_recon.calibration.banks import BankSelectionParams, selection_params_from_bank
from scene_recon.calibration.pair_geometry import PairEdge, read_pair_edges_parquet
from scene_recon.calibration.paths import calibration_banks_json, internal_dir
from scene_recon.calibration.scan import FrameMetrics
from scene_recon.calibration.selector import SelectionParams, select_keyframes


@dataclass(frozen=True)
class LoadedCalibrationBank:
    bank_id: str
    status: str
    health_passed: bool
    baseline_order: tuple[int, ...] | None
    selected_variant: int
    selection_tier: str
    variant_candidates: tuple[dict[str, Any], ...]
    bank_dir: Path


def load_calibration_banks_payload(run_dir: Path) -> dict[str, Any]:
    path = calibration_banks_json(internal_dir(run_dir))
    if not path.is_file():
        raise FileNotFoundError(f"Phase 3 calibration banks not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_viable_banks(run_dir: Path) -> tuple[LoadedCalibrationBank, ...]:
    payload = load_calibration_banks_payload(run_dir)
    banks: list[LoadedCalibrationBank] = []
    for bank in payload["banks"]:
        if not bank.get("health_passed"):
            continue
        baseline = bank.get("baseline_order")
        banks.append(
            LoadedCalibrationBank(
                bank_id=bank["bank_id"],
                status=bank["status"],
                health_passed=bool(bank["health_passed"]),
                baseline_order=tuple(int(item) for item in baseline) if baseline else None,
                selected_variant=int(bank["selected_variant"]),
                selection_tier=str(bank["selection_tier"]),
                variant_candidates=tuple(bank.get("variant_candidates", ())),
                bank_dir=Path(bank["bank_dir"]),
            )
        )
    return tuple(banks)


def recover_baseline_order(
    *,
    bank_dir: Path,
    scan_frames: tuple[FrameMetrics, ...],
    selection_params: SelectionParams | None = None,
) -> tuple[int, ...]:
    """Reconstruct baseline_order from stored pair geometry when absent from JSON."""
    edges = read_pair_edges_parquet(bank_dir / "pair_edges.parquet")
    candidate_numbers = sorted({edge.frame_a for edge in edges} | {edge.frame_b for edge in edges})
    scan_by_number = {frame.frame_number: frame for frame in scan_frames}
    candidates = [scan_by_number[number] for number in candidate_numbers if number in scan_by_number]
    if not candidates:
        raise RuntimeError(f"no scan frames overlap pair edges in {bank_dir}")

    pair_result = _minimal_pair_result(bank_dir, edges, candidate_numbers)
    selection = select_keyframes(
        candidates,
        pair_result,
        params=selection_params or selection_params_from_bank(BankSelectionParams()),
        enforce_health=False,
        variant_min_selected=20,
    )
    return selection.baseline_order


def resolve_baseline_order(
    bank: LoadedCalibrationBank,
    *,
    scan_frames: tuple[FrameMetrics, ...],
    selection_params: SelectionParams | None = None,
) -> tuple[int, ...]:
    if bank.baseline_order:
        return bank.baseline_order
    return recover_baseline_order(
        bank_dir=bank.bank_dir,
        scan_frames=scan_frames,
        selection_params=selection_params,
    )


def load_bank_selection_params(run_dir: Path) -> BankSelectionParams:
    payload = load_calibration_banks_payload(run_dir)
    return BankSelectionParams.from_dict(payload.get("bank_selection_params", {}))


def _minimal_pair_result(
    bank_dir: Path,
    edges: tuple[PairEdge, ...],
    candidate_numbers: list[int],
) -> Any:
    from scene_recon.calibration.fov import FovAxis, seed_intrinsics
    from scene_recon.calibration.pair_geometry import PairGeometryManifest, PairGeometryParams, PairGeometryResult

    health_path = bank_dir / "health.json"
    width = 0
    height = 0
    if health_path.is_file():
        health = json.loads(health_path.read_text(encoding="utf-8"))
        width = int(health.get("width", 0) or 0)
        height = int(health.get("height", 0) or 0)
    if width <= 0 or height <= 0:
        width, height = 1920, 1080

    params = PairGeometryParams()
    intrinsics = seed_intrinsics(width=width, height=height, fov_deg=73.7, axis=FovAxis.HORIZONTAL)
    manifest = PairGeometryManifest(
        version=PairGeometryManifest.current_version(),
        pair_geometry_version="recovery",
        video_sha256="recovery",
        width=width,
        height=height,
        scan_cache_fingerprint="recovery",
        nominal_k_fingerprint="recovery",
        candidate_policy_fingerprint="recovery",
        candidate_count=len(candidate_numbers),
        candidate_frame_numbers=list(candidate_numbers),
        descriptor_cache_fingerprint="recovery",
        edge_count=len(edges),
        accepted_edge_count=sum(int(edge.accepted) for edge in edges),
        computed_at=manifest_now(),
        parameters={},
    )
    return PairGeometryResult(
        video_path=bank_dir / "video.mp4",
        video_sha256="recovery",
        width=width,
        height=height,
        params=params,
        nominal_intrinsics=intrinsics,
        scan_cache_fingerprint="recovery",
        nominal_k_fingerprint="recovery",
        candidate_frame_numbers=tuple(candidate_numbers),
        edges=edges,
        frame_features=tuple(),
        manifest=manifest,
    )


def manifest_now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)
