#!/usr/bin/env python3
"""Prototype runner: pose-blind 0088 with appearance loop-closure (not production)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scene_recon.calibration.appearance_retrieval import retrieval_policy_fingerprint
from scene_recon.calibration.datum import CalibrationDataset
from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.health import assess_pair_geometry_health
from scene_recon.calibration.pair_evidence import (
    PHASE3_0088_FOV_DEG,
    PHASE3_0088_SLUG,
    write_geometry_distributions_png,
    write_pair_graph_png,
)
from scene_recon.calibration.pair_geometry import (
    PairGeometryParams,
    write_pair_edges_parquet,
)
from scene_recon.calibration.pair_geometry_cache import run_cached_pair_geometry
from scene_recon.calibration.paths import (
    calibration_report_dir,
    descriptors_cache_dir,
    geometry_distributions_png,
    pair_edges_parquet,
    pair_geometry_cache_dir,
    pair_graph_png,
    pair_health_json,
    run_dir,
    scan_cache_dir,
    scan_csv,
    slug_dir,
    stamp_run_ts,
    write_json_atomic,
)
from scene_recon.calibration.scan import ScanParams, scan_rows_to_csv, write_csv_atomic
from scene_recon.calibration.scan_cache import run_cached_scan
from scene_recon.calibration.schema import SCAN_CSV_COLUMNS


def main() -> int:
    data_root = Path(sys.argv[1] if len(sys.argv) > 1 else ".phase3-evidence").resolve()
    run_ts = sys.argv[2] if len(sys.argv) > 2 else stamp_run_ts()

    dataset = CalibrationDataset.from_slug(data_root, PHASE3_0088_SLUG)
    width, height = dataset.frame_size()
    slug_path = slug_dir(data_root, PHASE3_0088_SLUG)
    run_dir_path = run_dir(slug_path, run_ts)
    report_dir = calibration_report_dir(run_dir_path)

    scan_params = ScanParams()
    pair_params = PairGeometryParams()

    scan_result = run_cached_scan(
        dataset.video,
        width=width,
        height=height,
        cache_root=scan_cache_dir(slug_path),
        params=scan_params,
    )
    write_csv_atomic(scan_csv(run_dir_path), scan_rows_to_csv(scan_result.frames), SCAN_CSV_COLUMNS)

    pair_result = run_cached_pair_geometry(
        scan_result,
        cache_root=pair_geometry_cache_dir(slug_path),
        params=pair_params,
        fov_deg=PHASE3_0088_FOV_DEG,
        fov_axis=FovAxis.HORIZONTAL,
        video_path=dataset.video,
        descriptors_cache_root=descriptors_cache_dir(slug_path),
        force_recompute=True,
    )

    health = assess_pair_geometry_health(scan_result.frames, pair_result)
    write_pair_edges_parquet(pair_edges_parquet(run_dir_path), pair_result.edges)

    artifacts = {
        "pair_graph_png": write_pair_graph_png(
            pair_graph_png(report_dir),
            scan_result.frames,
            pair_result.edges,
        ),
        "geometry_distributions_png": write_geometry_distributions_png(
            geometry_distributions_png(report_dir),
            pair_result.edges,
        ),
    }
    health_path = pair_health_json(report_dir)
    write_json_atomic(health_path, health.to_dict())
    artifacts["pair_health_json"] = health_path

    manifest = {
        "schema": "phase3_0088_blind_appearance_prototype",
        "slug": PHASE3_0088_SLUG,
        "video_path": str(dataset.video),
        "pose_blind": True,
        "appearance_retrieval_fingerprint": retrieval_policy_fingerprint(
            pair_params.appearance_retrieval_params()
        ),
        "accepted_scan_frames": sum(int(frame.accepted) for frame in scan_result.frames),
        "selected_count": 0,
        "candidate_count": len(pair_result.candidate_frame_numbers),
        "edge_count": len(pair_result.edges),
        "accepted_edge_count": sum(int(edge.accepted) for edge in pair_result.edges),
        "health_passed": health.passed,
        "health_report": health.to_dict(),
        "pair_geometry_timings": pair_result.timings.to_dict(),
        "descriptor_cache_hit": pair_result.descriptor_cache_hit,
        "pair_cache_hit": pair_result.cache_hit,
        "artifacts": {key: str(path) for key, path in artifacts.items()},
    }
    manifest_path = report_dir / "phase3_0088_appearance_prototype_manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
