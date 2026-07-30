from __future__ import annotations

import json
from pathlib import Path

import pytest

from scene_recon.calibration.intrinsics_io import BrownIntrinsics
from scene_recon.calibration.manifest import CONTRACT_VERSIONS
from scene_recon.calibration.report import write_contracts_json, write_intrinsic_roundtrip_json


EXAMPLE_INTRINSICS = BrownIntrinsics(
    fx=2274.31688,
    fy=2276.21216,
    cx=945.863866,
    cy=493.567277,
    k1=-0.01915783,
    k2=0.12972421,
    p1=-0.01080202,
    p2=-0.00100774,
    k3=0.59895634,
    width=1920,
    height=1080,
)


def test_write_contracts_json(tmp_path: Path) -> None:
    report_dir = tmp_path / "calibration_report"
    path = write_contracts_json(report_dir)

    assert path == report_dir / "contracts.json"
    payload = json.loads(path.read_text())
    assert payload == {"contract_versions": dict(CONTRACT_VERSIONS)}


def test_write_intrinsic_roundtrip_json(tmp_path: Path) -> None:
    report_dir = tmp_path / "calibration_report"
    path = write_intrinsic_roundtrip_json(report_dir, EXAMPLE_INTRINSICS)

    assert path == report_dir / "intrinsic_roundtrip.json"
    payload = json.loads(path.read_text())
    assert payload["input"]["fx"] == pytest.approx(EXAMPLE_INTRINSICS.fx)
    assert payload["max_absolute_error"] == pytest.approx(0.0, abs=1e-12)
    assert set(payload) == {
        "input",
        "normalized",
        "reconstructed",
        "absolute_error",
        "max_absolute_error",
    }


def test_report_writers_leave_no_temp_files(tmp_path: Path) -> None:
    report_dir = tmp_path / "calibration_report"
    write_contracts_json(report_dir)
    write_intrinsic_roundtrip_json(report_dir, EXAMPLE_INTRINSICS)

    leftovers = list(report_dir.glob(".*.tmp"))
    assert leftovers == []
