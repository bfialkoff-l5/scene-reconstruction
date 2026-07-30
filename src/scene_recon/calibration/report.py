from __future__ import annotations

from pathlib import Path

from scene_recon.calibration.intrinsics_io import BrownIntrinsics, intrinsic_roundtrip_report
from scene_recon.calibration.manifest import CONTRACT_VERSIONS
from scene_recon.calibration.paths import (
    contracts_json,
    intrinsic_roundtrip_json,
    write_json_atomic,
)


def write_contracts_json(report_dir: Path) -> Path:
    path = contracts_json(report_dir)
    write_json_atomic(path, {"contract_versions": dict(CONTRACT_VERSIONS)})
    return path


def write_intrinsic_roundtrip_json(report_dir: Path, intrinsics: BrownIntrinsics) -> Path:
    path = intrinsic_roundtrip_json(report_dir)
    write_json_atomic(path, intrinsic_roundtrip_report(intrinsics))
    return path
