from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Iterator

import cv2
import numpy as np

from scene_recon.calibration.manifest import ScanManifest
from scene_recon.calibration.schema import SCAN_CSV_COLUMNS, SCAN_REJECT_REASONS

SCANNER_VERSION = "1.1.0"
SCANNER_SCHEMA_VERSION = "1"
SCAN_MAX_SIDE_DEFAULT = 960
OCCUPANCY_BINS = 8


def _edge_ring(bins: int) -> frozenset[tuple[int, int]]:
    return frozenset(
        (row, col)
        for row in range(bins)
        for col in range(bins)
        if row in (0, bins - 1) or col in (0, bins - 1)
    )


def _corner_regions(bins: int) -> tuple[frozenset[tuple[int, int]], ...]:
    return (
        frozenset({(0, 0), (0, 1), (1, 0), (1, 1)}),
        frozenset({(0, bins - 2), (0, bins - 1), (1, bins - 2), (1, bins - 1)}),
        frozenset({(bins - 2, 0), (bins - 1, 0), (bins - 2, 1), (bins - 1, 1)}),
        frozenset(
            {
                (bins - 2, bins - 2),
                (bins - 2, bins - 1),
                (bins - 1, bins - 2),
                (bins - 1, bins - 1),
            }
        ),
    )


@dataclass(frozen=True)
class ScanParams:
    """Deterministic scanner configuration serialized into cache keys."""

    scan_max_side: int = SCAN_MAX_SIDE_DEFAULT
    orb_n_features: int = 500
    orb_fast_threshold: int = 8
    occupancy_bins: int = OCCUPANCY_BINS
    sharpness_ref: float = 500.0
    min_sharpness: float = 0.15
    max_motion_blur: float = 0.65
    min_features: int = 25
    min_occupancy_frac: float = 0.25
    min_edge_occupancy_frac: float = 0.15
    min_corner_occupancy_frac: float = 0.25
    min_brightness: float = 0.08
    max_saturation: float = 0.92
    quality_weights: tuple[float, float, float, float, float] = (0.35, 0.2, 0.2, 0.15, 0.1)

    def __post_init__(self) -> None:
        validate_scan_params(self)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["quality_weights"] = list(self.quality_weights)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScanParams:
        weights = data.get("quality_weights", cls.quality_weights)
        params = cls(
            scan_max_side=int(data.get("scan_max_side", cls.scan_max_side)),
            orb_n_features=int(data.get("orb_n_features", cls.orb_n_features)),
            orb_fast_threshold=int(data.get("orb_fast_threshold", cls.orb_fast_threshold)),
            occupancy_bins=int(data.get("occupancy_bins", cls.occupancy_bins)),
            sharpness_ref=float(data.get("sharpness_ref", cls.sharpness_ref)),
            min_sharpness=float(data.get("min_sharpness", cls.min_sharpness)),
            max_motion_blur=float(data.get("max_motion_blur", cls.max_motion_blur)),
            min_features=int(data.get("min_features", cls.min_features)),
            min_occupancy_frac=float(data.get("min_occupancy_frac", cls.min_occupancy_frac)),
            min_edge_occupancy_frac=float(
                data.get("min_edge_occupancy_frac", cls.min_edge_occupancy_frac)
            ),
            min_corner_occupancy_frac=float(
                data.get("min_corner_occupancy_frac", cls.min_corner_occupancy_frac)
            ),
            min_brightness=float(data.get("min_brightness", cls.min_brightness)),
            max_saturation=float(data.get("max_saturation", cls.max_saturation)),
            quality_weights=tuple(float(item) for item in weights),
        )
        validate_scan_params(params)
        return params


def validate_scan_params(params: ScanParams) -> None:
    if params.occupancy_bins != OCCUPANCY_BINS:
        raise ValueError(
            f"scanner schema {SCANNER_SCHEMA_VERSION!r} requires occupancy_bins={OCCUPANCY_BINS}, "
            f"got {params.occupancy_bins}"
        )
    if params.scan_max_side < 64:
        raise ValueError(f"scan_max_side must be >= 64, got {params.scan_max_side}")


@dataclass(frozen=True)
class OccupancyGrid:
    bins: int
    occupied: tuple[tuple[bool, ...], ...]

    def __post_init__(self) -> None:
        if self.bins != OCCUPANCY_BINS:
            raise ValueError(f"occupancy grid bins must be {OCCUPANCY_BINS}, got {self.bins}")
        if len(self.occupied) != self.bins or any(len(row) != self.bins for row in self.occupied):
            raise ValueError(f"occupancy grid must be {self.bins}x{self.bins}")

    def occupancy_frac(self) -> float:
        total = self.bins * self.bins
        occupied = sum(int(cell) for row in self.occupied for cell in row)
        return occupied / total

    def edge_occupancy_frac(self) -> float:
        ring = _edge_ring(self.bins)
        occupied = sum(int(self.occupied[row][col]) for row, col in ring)
        return occupied / len(ring)

    def corner_occupancy_frac(self) -> float:
        regions = _corner_regions(self.bins)
        occupied_regions = sum(
            int(any(self.occupied[row][col] for row, col in region)) for region in regions
        )
        return occupied_regions / len(regions)


@dataclass(frozen=True)
class FrameMetrics:
    frame_number: int
    time_s: float
    sharpness: float
    motion_blur: float
    feature_count: int
    occupancy: OccupancyGrid
    brightness: float
    underexposure: float
    saturation: float
    quality_score: float
    accepted: bool
    reject_reason: str

    def to_row(self) -> dict[str, str | int]:
        return serialize_scan_row(self)


@dataclass(frozen=True)
class ScanResult:
    video_path: Path
    video_sha256: str
    width: int
    height: int
    params: ScanParams
    frames: tuple[FrameMetrics, ...]
    manifest: ScanManifest
    cache_hit: bool = False


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        delete=False,
        prefix=f".{path.name}.",
        suffix=".tmp",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        temp_path = handle.name
    os.replace(temp_path, path)


def read_scan_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"scan.csv missing header: {path}")
        if tuple(reader.fieldnames) != SCAN_CSV_COLUMNS:
            raise ValueError(
                f"scan.csv columns mismatch in {path}: "
                f"expected {SCAN_CSV_COLUMNS}, got {tuple(reader.fieldnames)}"
            )
        return [dict(row) for row in reader]


def resize_for_scan(frame: np.ndarray, scan_max_side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    longest = max(width, height)
    if longest <= scan_max_side:
        return frame
    scale = scan_max_side / longest
    target_w = max(1, int(round(width * scale)))
    target_h = max(1, int(round(height * scale)))
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def validate_frame_dimensions(frame: np.ndarray, width: int, height: int) -> None:
    frame_height, frame_width = frame.shape[:2]
    if frame_width != width or frame_height != height:
        raise ValueError(
            f"decoded frame dimension mismatch: expected {width}x{height}, "
            f"got {frame_width}x{frame_height}"
        )


def _crete_local_variation(gray: np.ndarray) -> np.ndarray:
    """Regional max-difference operator from Crete et al. (ICIP 2007)."""
    image = gray.astype(np.float64)
    horizontal = [
        np.abs(image[:, :-1] - image[:, 1:]),
        np.abs(image[:, :-2] - image[:, 2:]),
        np.abs(image[:, :-3] - image[:, 3:]),
    ]
    vertical = [
        np.abs(image[:-1, :] - image[1:, :]),
        np.abs(image[:-2, :] - image[2:, :]),
        np.abs(image[:-3, :] - image[3:, :]),
    ]
    v_horizontal = np.maximum(np.maximum(horizontal[0][:, :-2], horizontal[1][:, :-1]), horizontal[2])
    v_vertical = np.maximum(np.maximum(vertical[0][:-2, :], vertical[1][:-1, :]), vertical[2])
    height = min(v_horizontal.shape[0], v_vertical.shape[0])
    width = min(v_horizontal.shape[1], v_vertical.shape[1])
    return np.maximum(v_horizontal[:height, :width], v_vertical[:height, :width])


def crete_reblur_blur_metric(gray: np.ndarray) -> float:
    """No-reference blur via Crete re-blur edge loss.

    Re-blurs the image with a 7x7 Gaussian kernel and measures how much regional
    edge energy survives. Sharp frames lose substantial edge energy after re-blur;
    already-blurred frames change less. Returns blur in [0, 1] (0=sharp).
    """
    image = gray.astype(np.float64)
    reblurred = cv2.GaussianBlur(image, (7, 7), 0)
    edge_original = _crete_local_variation(image)
    edge_reblurred = _crete_local_variation(reblurred)
    mask = edge_original > 1.0
    if not np.any(mask):
        return 1.0
    survival = np.minimum(edge_original, edge_reblurred)[mask] / edge_original[mask]
    return float(np.clip(float(np.mean(survival)), 0.0, 1.0))


def _laplacian_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _exposure_metrics(frame_bgr: np.ndarray) -> tuple[float, float, float]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    brightness = float(hsv[:, :, 2].mean() / 255.0)
    saturation = float(hsv[:, :, 1].mean() / 255.0)
    underexposure = float(np.clip((0.12 - brightness) / 0.12, 0.0, 1.0))
    return brightness, underexposure, saturation


def _detect_features(gray: np.ndarray, params: ScanParams) -> tuple[int, np.ndarray]:
    detector = cv2.ORB_create(
        nfeatures=params.orb_n_features,
        fastThreshold=params.orb_fast_threshold,
    )
    keypoints = detector.detect(gray, None)
    if not keypoints:
        return 0, np.empty((0, 2), dtype=np.float32)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return len(keypoints), points


def _occupancy_grid(
    points: np.ndarray, width: int, height: int, params: ScanParams
) -> OccupancyGrid:
    bins = params.occupancy_bins
    occupied = [[False] * bins for _ in range(bins)]
    if points.size == 0:
        return OccupancyGrid(bins=bins, occupied=tuple(tuple(row) for row in occupied))

    cell_w = width / bins
    cell_h = height / bins
    for x, y in points:
        col = min(bins - 1, max(0, int(x / cell_w)))
        row = min(bins - 1, max(0, int(y / cell_h)))
        occupied[row][col] = True
    return OccupancyGrid(bins=bins, occupied=tuple(tuple(row) for row in occupied))


def normalize_sharpness(raw: float, params: ScanParams) -> float:
    return float(np.clip(raw / params.sharpness_ref, 0.0, 1.0))


def quality_score(
    *,
    sharpness: float,
    motion_blur: float,
    occupancy_frac: float,
    edge_occupancy_frac: float,
    corner_occupancy_frac: float,
    params: ScanParams,
) -> float:
    w_sharp, w_blur, w_occ, w_edge, w_corner = params.quality_weights
    blur_quality = 1.0 - motion_blur
    return float(
        np.clip(
            w_sharp * sharpness
            + w_blur * blur_quality
            + w_occ * occupancy_frac
            + w_edge * edge_occupancy_frac
            + w_corner * corner_occupancy_frac,
            0.0,
            1.0,
        )
    )


def classify_frame(
    *,
    sharpness: float,
    motion_blur: float,
    feature_count: int,
    occupancy_frac: float,
    edge_occupancy_frac: float,
    corner_occupancy_frac: float,
    brightness: float,
    saturation: float,
    params: ScanParams,
) -> tuple[bool, str]:
    if brightness < params.min_brightness:
        return False, "underexposed"
    if saturation > params.max_saturation:
        return False, "oversaturated"
    if sharpness < params.min_sharpness:
        return False, "low_sharpness"
    if motion_blur > params.max_motion_blur:
        return False, "high_motion_blur"
    if feature_count < params.min_features:
        return False, "low_features"
    if occupancy_frac < params.min_occupancy_frac:
        return False, "poor_occupancy"
    if edge_occupancy_frac < params.min_edge_occupancy_frac:
        return False, "poor_edge_coverage"
    if corner_occupancy_frac < params.min_corner_occupancy_frac:
        return False, "poor_corner_coverage"
    return True, ""


def analyze_frame(
    frame_bgr: np.ndarray,
    *,
    frame_number: int,
    time_s: float,
    params: ScanParams,
    expected_width: int | None = None,
    expected_height: int | None = None,
) -> FrameMetrics:
    if expected_width is not None and expected_height is not None:
        validate_frame_dimensions(frame_bgr, expected_width, expected_height)
    resized = resize_for_scan(frame_bgr, params.scan_max_side)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]

    raw_sharpness = _laplacian_sharpness(gray)
    sharpness = normalize_sharpness(raw_sharpness, params)
    motion_blur = crete_reblur_blur_metric(gray)
    feature_count, points = _detect_features(gray, params)
    occupancy = _occupancy_grid(points, width, height, params)
    brightness, underexposure, saturation = _exposure_metrics(resized)

    accepted, reject_reason = classify_frame(
        sharpness=sharpness,
        motion_blur=motion_blur,
        feature_count=feature_count,
        occupancy_frac=occupancy.occupancy_frac(),
        edge_occupancy_frac=occupancy.edge_occupancy_frac(),
        corner_occupancy_frac=occupancy.corner_occupancy_frac(),
        brightness=brightness,
        saturation=saturation,
        params=params,
    )
    score = quality_score(
        sharpness=sharpness,
        motion_blur=motion_blur,
        occupancy_frac=occupancy.occupancy_frac(),
        edge_occupancy_frac=occupancy.edge_occupancy_frac(),
        corner_occupancy_frac=occupancy.corner_occupancy_frac(),
        params=params,
    )
    return FrameMetrics(
        frame_number=frame_number,
        time_s=time_s,
        sharpness=sharpness,
        motion_blur=motion_blur,
        feature_count=feature_count,
        occupancy=occupancy,
        brightness=brightness,
        underexposure=underexposure,
        saturation=saturation,
        quality_score=score,
        accepted=accepted,
        reject_reason=reject_reason,
    )


def empty_occupancy_grid() -> OccupancyGrid:
    return OccupancyGrid(
        bins=OCCUPANCY_BINS,
        occupied=tuple(tuple(False for _ in range(OCCUPANCY_BINS)) for _ in range(OCCUPANCY_BINS)),
    )


def decode_failure_metrics(frame_number: int, time_s: float, reason: str) -> FrameMetrics:
    validate_reject_reason(reason)
    return FrameMetrics(
        frame_number=frame_number,
        time_s=time_s,
        sharpness=0.0,
        motion_blur=1.0,
        feature_count=0,
        occupancy=empty_occupancy_grid(),
        brightness=0.0,
        underexposure=1.0,
        saturation=0.0,
        quality_score=0.0,
        accepted=False,
        reject_reason=reason,
    )


def iter_video_frames(
    video_path: Path,
    *,
    capture_factory: Any | None = None,
) -> Iterator[tuple[int, float, np.ndarray | None]]:
    factory = capture_factory or cv2.VideoCapture
    capture = factory(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0
        reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_number = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                if reported_count > 0 and frame_number < reported_count:
                    yield frame_number, frame_number / fps, None
                break
            yield frame_number, frame_number / fps, frame
            frame_number += 1
    finally:
        capture.release()


def build_scan_manifest(
    *,
    video_sha256: str,
    width: int,
    height: int,
    frame_count: int,
    params: ScanParams,
    scanned_at: datetime,
) -> ScanManifest:
    return ScanManifest(
        version=ScanManifest.current_version(),
        scanner_version=SCANNER_VERSION,
        scanner_schema_version=SCANNER_SCHEMA_VERSION,
        video_sha256=video_sha256,
        width=width,
        height=height,
        frame_count=frame_count,
        scanned_at=scanned_at,
        parameters=params.to_dict(),
    )


def scan_video(
    video_path: Path,
    *,
    width: int,
    height: int,
    params: ScanParams | None = None,
    video_sha256: str | None = None,
    scanned_at: datetime | None = None,
    capture_factory: Any | None = None,
) -> ScanResult:
    """Sequential reduced-resolution scan with deterministic per-frame metrics."""
    resolved = Path(video_path).resolve()
    params = params or ScanParams()
    digest = video_sha256 or sha256_file(resolved)
    scanned_at = scanned_at or datetime.now(timezone.utc)

    frames: list[FrameMetrics] = []
    for frame_number, time_s, frame in iter_video_frames(
        resolved, capture_factory=capture_factory
    ):
        if frame is None:
            frames.append(decode_failure_metrics(frame_number, time_s, "truncated"))
            break
        validate_frame_dimensions(frame, width, height)
        frames.append(
            analyze_frame(
                frame,
                frame_number=frame_number,
                time_s=time_s,
                params=params,
                expected_width=width,
                expected_height=height,
            )
        )

    if not frames:
        frames.append(decode_failure_metrics(0, 0.0, "decode_error"))

    manifest = build_scan_manifest(
        video_sha256=digest,
        width=width,
        height=height,
        frame_count=len(frames),
        params=params,
        scanned_at=scanned_at,
    )
    return ScanResult(
        video_path=resolved,
        video_sha256=digest,
        width=width,
        height=height,
        params=params,
        frames=tuple(frames),
        manifest=manifest,
        cache_hit=False,
    )


def occupancy_to_mask(grid: OccupancyGrid) -> str:
    bits: list[str] = []
    for row in grid.occupied:
        for cell in row:
            bits.append("1" if cell else "0")
    expected = grid.bins * grid.bins
    if len(bits) != expected:
        raise ValueError(f"occupancy grid size mismatch: expected {expected}, got {len(bits)}")
    return "".join(bits)


def occupancy_from_mask(mask: str, *, bins: int = OCCUPANCY_BINS) -> OccupancyGrid:
    expected = bins * bins
    if len(mask) != expected or any(bit not in {"0", "1"} for bit in mask):
        raise ValueError(f"invalid occupancy mask: expected {expected} bits, got {len(mask)!r}")
    occupied = tuple(
        tuple(bit == "1" for bit in mask[row * bins : (row + 1) * bins]) for row in range(bins)
    )
    return OccupancyGrid(bins=bins, occupied=occupied)


def serialize_scan_row(frame: FrameMetrics) -> dict[str, str | int]:
    return {
        "frame_number": int(frame.frame_number),
        "time_s": f"{frame.time_s:.6f}",
        "sharpness": f"{frame.sharpness:.6f}",
        "motion_blur": f"{frame.motion_blur:.6f}",
        "feature_count": int(frame.feature_count),
        "occupancy_frac": f"{frame.occupancy.occupancy_frac():.6f}",
        "edge_occupancy_frac": f"{frame.occupancy.edge_occupancy_frac():.6f}",
        "corner_occupancy_frac": f"{frame.occupancy.corner_occupancy_frac():.6f}",
        "brightness": f"{frame.brightness:.6f}",
        "underexposure": f"{frame.underexposure:.6f}",
        "saturation": f"{frame.saturation:.6f}",
        "quality_score": f"{frame.quality_score:.6f}",
        "occupancy_mask": occupancy_to_mask(frame.occupancy),
        "accepted": "true" if frame.accepted else "false",
        "reject_reason": frame.reject_reason,
    }


def validate_reject_reason(reason: str) -> None:
    if reason and reason not in SCAN_REJECT_REASONS:
        raise ValueError(f"unknown reject reason: {reason!r}")


def _parse_bool(value: str) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"accepted must be 'true' or 'false', got {value!r}")


def _parse_float_field(name: str, value: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _parse_int_field(name: str, value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def validate_scan_csv_row(row: dict[str, str]) -> None:
    if tuple(row.keys()) != SCAN_CSV_COLUMNS:
        missing = [column for column in SCAN_CSV_COLUMNS if column not in row]
        extra = [column for column in row if column not in SCAN_CSV_COLUMNS]
        raise ValueError(f"scan row columns mismatch: missing={missing}, extra={extra}")

    accepted = _parse_bool(row["accepted"])
    reason = row["reject_reason"]
    validate_reject_reason(reason)
    if accepted and reason:
        raise ValueError("accepted frame must have empty reject_reason")
    if not accepted and not reason:
        raise ValueError("rejected frame must have non-empty reject_reason")

    occupancy = occupancy_from_mask(row["occupancy_mask"])
    occupancy_frac = _parse_float_field("occupancy_frac", row["occupancy_frac"])
    edge_frac = _parse_float_field("edge_occupancy_frac", row["edge_occupancy_frac"])
    corner_frac = _parse_float_field("corner_occupancy_frac", row["corner_occupancy_frac"])
    if abs(occupancy.occupancy_frac() - occupancy_frac) > 1e-5:
        raise ValueError("occupancy_frac does not match occupancy_mask")
    if abs(occupancy.edge_occupancy_frac() - edge_frac) > 1e-5:
        raise ValueError("edge_occupancy_frac does not match occupancy_mask")
    if abs(occupancy.corner_occupancy_frac() - corner_frac) > 1e-5:
        raise ValueError("corner_occupancy_frac does not match occupancy_mask")


def metrics_from_csv_row(row: dict[str, str]) -> FrameMetrics:
    validate_scan_csv_row(row)
    occupancy = occupancy_from_mask(row["occupancy_mask"])
    accepted = _parse_bool(row["accepted"])
    return FrameMetrics(
        frame_number=_parse_int_field("frame_number", row["frame_number"]),
        time_s=_parse_float_field("time_s", row["time_s"]),
        sharpness=_parse_float_field("sharpness", row["sharpness"]),
        motion_blur=_parse_float_field("motion_blur", row["motion_blur"]),
        feature_count=_parse_int_field("feature_count", row["feature_count"]),
        occupancy=occupancy,
        brightness=_parse_float_field("brightness", row["brightness"]),
        underexposure=_parse_float_field("underexposure", row["underexposure"]),
        saturation=_parse_float_field("saturation", row["saturation"]),
        quality_score=_parse_float_field("quality_score", row["quality_score"]),
        accepted=accepted,
        reject_reason=row["reject_reason"],
    )


def scan_rows_to_csv(rows: Iterable[FrameMetrics] | list[FrameMetrics]) -> list[dict[str, str | int]]:
    return [frame.to_row() for frame in rows]
