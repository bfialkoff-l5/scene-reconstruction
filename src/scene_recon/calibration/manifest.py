from __future__ import annotations

import types
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, Self, Union, get_args, get_origin, get_type_hints

from scene_recon.calibration.fov import FovAxis

CONTRACT_VERSIONS: dict[str, str] = {
    "scan_manifest": "1",
    "descriptor_manifest": "1",
    "pair_geometry_manifest": "1",
    "selection_manifest": "1",
    "motion_timeline_manifest": "1",
    "calibration_banks_manifest": "1",
    "run_manifest": "1",
    "trial_manifest": "1",
    "validation_manifest": "1",
    "report_manifest": "1",
    "intrinsic_k_csv": "1",
    "opensfm_brown": "1",
    "camera_intrinsic_covariance": "1",
    "opensfm_regression": "1",
    "frame_extract_manifest": "1",
    "opensfm_project_manifest": "1",
    "phase4_manifest": "1",
    "phase5_manifest": "1",
}


def _serialize_value(value: Any) -> Any:
    if isinstance(value, FovAxis):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    return value


def _parse_value(field_type: Any, value: Any) -> Any:
    if value is None:
        return None

    origin = get_origin(field_type)
    if origin in (Union, types.UnionType):
        non_none = [arg for arg in get_args(field_type) if arg is not type(None)]
        if len(non_none) == 1:
            return _parse_value(non_none[0], value)
        return value

    if field_type is datetime:
        return datetime.fromisoformat(value)
    if isinstance(field_type, type) and issubclass(field_type, Enum):
        return field_type(value)
    if origin is dict:
        return value
    if origin in (list, tuple):
        return value
    return value


@dataclass
class ManifestBase:
    version: str

    manifest_kind: ClassVar[str]

    @classmethod
    def current_version(cls) -> str:
        return CONTRACT_VERSIONS[cls.manifest_kind]

    def validate_version(self) -> None:
        expected = self.current_version()
        if self.version != expected:
            raise ValueError(
                f"{self.__class__.__name__} version {self.version!r} != {expected!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        payload = {field.name: _serialize_value(getattr(self, field.name)) for field in fields(self)}
        payload["manifest_kind"] = self.manifest_kind
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        kind = data.get("manifest_kind")
        if kind != cls.manifest_kind:
            raise ValueError(
                f"expected manifest_kind {cls.manifest_kind!r}, got {kind!r}"
            )
        hints = get_type_hints(cls)
        field_names = {field.name for field in fields(cls)}
        kwargs: dict[str, Any] = {}
        for name in field_names:
            if name in data:
                kwargs[name] = _parse_value(hints[name], data[name])
        manifest = cls(**kwargs)
        manifest.validate_version()
        return manifest


@dataclass
class ScanManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "scan_manifest"

    version: str
    scanner_version: str
    scanner_schema_version: str
    video_sha256: str
    width: int
    height: int
    frame_count: int
    scanned_at: datetime
    parameters: dict[str, Any]


@dataclass
class DescriptorManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "descriptor_manifest"

    version: str
    descriptor_schema_version: str
    feature_schema_version: str
    video_sha256: str
    width: int
    height: int
    scan_cache_fingerprint: str
    candidate_policy_fingerprint: str
    frame_count: int
    frame_numbers: list[int]
    computed_at: datetime
    parameters: dict[str, Any]


@dataclass
class PairGeometryManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "pair_geometry_manifest"

    version: str
    pair_geometry_version: str
    video_sha256: str
    width: int
    height: int
    scan_cache_fingerprint: str
    nominal_k_fingerprint: str
    candidate_policy_fingerprint: str
    candidate_count: int
    candidate_frame_numbers: list[int]
    descriptor_cache_fingerprint: str
    edge_count: int
    accepted_edge_count: int
    computed_at: datetime
    parameters: dict[str, Any]
    timings: dict[str, Any] | None = None


@dataclass
class SelectionManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "selection_manifest"

    version: str
    selected_count: int
    candidate_count: int
    selected_at: datetime
    parameters: dict[str, Any]


@dataclass
class MotionTimelineManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "motion_timeline_manifest"

    version: str
    motion_timeline_version: str
    motion_timeline_schema_version: str
    video_sha256: str
    width: int
    height: int
    fps: float
    interval_count: int
    computed_at: datetime
    elapsed_s: float
    parameters: dict[str, Any]


@dataclass
class CalibrationBanksManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "calibration_banks_manifest"

    version: str
    video_sha256: str
    bank_count: int
    healthy_bank_count: int
    viable_bank_count: int
    phase_health_passed: bool
    total_unique_selected_frames: int
    computed_at: datetime
    parameters: dict[str, Any]


@dataclass
class FrameExtractManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "frame_extract_manifest"

    version: str
    video_sha256: str
    width: int
    height: int
    frame_count: int
    frame_numbers: list[int]
    image_identities: dict[str, str]
    extracted_at: datetime
    parameters: dict[str, Any]


@dataclass
class OpenSfMProjectManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "opensfm_project_manifest"

    version: str
    bank_id: str
    branch: str
    tier: str
    tier_frame_count: int
    frame_numbers: list[int]
    image_names: list[str]
    camera_id: str
    config_fingerprint: str
    opensfm_identity: dict[str, Any]
    link_mode: str
    shared_extract_fingerprint: str
    created_at: datetime
    parameters: dict[str, Any]


@dataclass
class Phase4Manifest(ManifestBase):
    manifest_kind: ClassVar[str] = "phase4_manifest"

    version: str
    phase3_run_dir: str
    phase3_run_ts: str
    created_at: datetime
    opensfm_identity: dict[str, Any]
    shared_extract_fingerprint: str
    bank_results: list[dict[str, Any]]
    parameters: dict[str, Any]


@dataclass
class Phase5Manifest(ManifestBase):
    manifest_kind: ClassVar[str] = "phase5_manifest"

    version: str
    phase4_run_dir: str
    phase4_run_ts: str
    created_at: datetime
    opensfm_identity: dict[str, Any]
    bank_ids: list[str]
    stage_history: list[dict[str, Any]]
    accepted_mask: list[int]
    parameter_status: dict[str, str]
    parameters: dict[str, Any]


@dataclass
class RunManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "run_manifest"

    version: str
    slug: str
    run_ts: str
    video_path: str
    video_sha256: str
    fov_deg: float
    fov_axis: FovAxis
    width: int
    height: int
    created_at: datetime
    contract_versions: dict[str, str]
    scan_manifest_path: str | None = None
    selection_manifest_path: str | None = None


@dataclass
class TrialManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "trial_manifest"

    version: str
    trial_id: str
    run_ts: str
    seed: int
    created_at: datetime
    parameters: dict[str, Any]


@dataclass
class ValidationManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "validation_manifest"

    version: str
    run_ts: str
    trial_id: str
    validated_at: datetime
    passed: bool
    gate_results: dict[str, Any]
    failure_reasons: list[str]


@dataclass
class ReportManifest(ManifestBase):
    manifest_kind: ClassVar[str] = "report_manifest"

    version: str
    run_ts: str
    generated_at: datetime
    accepted: bool
    contract_versions: dict[str, str]
    artifact_paths: dict[str, str]
