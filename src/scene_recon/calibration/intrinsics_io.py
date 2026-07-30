from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scene_recon.calibration.schema import INTRINSIC_K_COLS, INTRINSIC_K_ROWS


@dataclass(frozen=True)
class BrownIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float
    width: int
    height: int

    @property
    def max_dim(self) -> int:
        return max(self.width, self.height)

    def as_tuple(self) -> tuple[float, float, float, float, float, float, float, float, float]:
        return self.fx, self.fy, self.cx, self.cy, self.k1, self.k2, self.p1, self.p2, self.k3

    def to_opensfm(self) -> OpenSfMBrownParams:
        return OpenSfMBrownParams.from_pixel(self)


@dataclass(frozen=True)
class OpenSfMBrownParams:
    """OpenSfM Brown camera parameters in normalized coordinates.

    Parameter order matches OpenSfM's internal Brown vector:
    k1, k2, k3, p1, p2, focal, aspect_ratio, c_x, c_y.
  """

    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    focal: float
    aspect_ratio: float
    c_x: float
    c_y: float

    @classmethod
    def from_pixel(cls, intrinsics: BrownIntrinsics) -> OpenSfMBrownParams:
        if intrinsics.fx == 0.0:
            raise ValueError("fx must be non-zero to compute aspect ratio")
        max_dim = intrinsics.max_dim
        return cls(
            k1=intrinsics.k1,
            k2=intrinsics.k2,
            k3=intrinsics.k3,
            p1=intrinsics.p1,
            p2=intrinsics.p2,
            focal=intrinsics.fx / max_dim,
            aspect_ratio=intrinsics.fy / intrinsics.fx,
            c_x=(intrinsics.cx - intrinsics.width / 2.0) / max_dim,
            c_y=(intrinsics.cy - intrinsics.height / 2.0) / max_dim,
        )

    def to_pixel(self, *, width: int, height: int) -> BrownIntrinsics:
        max_dim = max(width, height)
        fx = self.focal * max_dim
        fy = self.focal * self.aspect_ratio * max_dim
        cx = self.c_x * max_dim + width / 2.0
        cy = self.c_y * max_dim + height / 2.0
        return BrownIntrinsics(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            k1=self.k1,
            k2=self.k2,
            p1=self.p1,
            p2=self.p2,
            k3=self.k3,
            width=width,
            height=height,
        )


def _format_cell(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    if value == 0.0:
        return "0"
    text = format(value, ".12g")
    if "." in text and "e" not in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _parse_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    with path.open(newline="") as handle:
        for row in csv.reader(handle):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            rows.append(row)
    return rows


def validate_intrinsic_k_csv(path: Path) -> BrownIntrinsics:
    rows = _parse_rows(path)
    if len(rows) != INTRINSIC_K_ROWS:
        raise ValueError(
            f"expected exactly {INTRINSIC_K_ROWS} rows in {path}, got {len(rows)}"
        )

    for row_index, row in enumerate(rows):
        if len(row) != INTRINSIC_K_COLS:
            raise ValueError(
                f"expected exactly {INTRINSIC_K_COLS} columns in row {row_index + 1} "
                f"of {path}, got {len(row)}"
            )

    for row_index in range(3):
        if rows[row_index][3] != "" or rows[row_index][4] != "":
            raise ValueError(
                f"row {row_index + 1} of {path} must end with two empty fields"
            )

    fx = float(rows[0][0])
    cx = float(rows[0][2])
    fy = float(rows[1][1])
    cy = float(rows[1][2])

    if not _is_zero(float(rows[0][1])):
        raise ValueError(f"row 1 of {path} must have 0 in column 2")
    if not _is_zero(float(rows[1][0])):
        raise ValueError(f"row 2 of {path} must have 0 in column 1")
    if not _is_zero(float(rows[2][0])) or not _is_zero(float(rows[2][1])):
        raise ValueError(f"row 3 of {path} must start with 0,0")
    if not math.isclose(float(rows[2][2]), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"row 3 of {path} must have 1 in column 3")

    k1, k2, p1, p2, k3 = (float(value) for value in rows[3])
    return BrownIntrinsics(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        k1=k1,
        k2=k2,
        p1=p1,
        p2=p2,
        k3=k3,
        width=0,
        height=0,
    )


def load_intrinsic_k_strict(path: Path, *, width: int, height: int) -> BrownIntrinsics:
    intrinsics = validate_intrinsic_k_csv(path)
    return BrownIntrinsics(
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.cx,
        cy=intrinsics.cy,
        k1=intrinsics.k1,
        k2=intrinsics.k2,
        p1=intrinsics.p1,
        p2=intrinsics.p2,
        k3=intrinsics.k3,
        width=width,
        height=height,
    )


def write_intrinsic_k(path: Path, intrinsics: BrownIntrinsics) -> None:
    rows = [
        [
            _format_cell(intrinsics.fx),
            "0",
            _format_cell(intrinsics.cx),
            "",
            "",
        ],
        [
            "0",
            _format_cell(intrinsics.fy),
            _format_cell(intrinsics.cy),
            "",
            "",
        ],
        ["0", "0", "1", "", ""],
        [
            _format_cell(intrinsics.k1),
            _format_cell(intrinsics.k2),
            _format_cell(intrinsics.p1),
            _format_cell(intrinsics.p2),
            _format_cell(intrinsics.k3),
        ],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)


def intrinsic_roundtrip_report(intrinsics: BrownIntrinsics) -> dict[str, Any]:
    normalized = intrinsics.to_opensfm()
    reconstructed = normalized.to_pixel(
        width=intrinsics.width,
        height=intrinsics.height,
    )
    fields = (
        "fx",
        "fy",
        "cx",
        "cy",
        "k1",
        "k2",
        "p1",
        "p2",
        "k3",
    )
    errors = {
        name: abs(getattr(intrinsics, name) - getattr(reconstructed, name))
        for name in fields
    }
    return {
        "input": {name: getattr(intrinsics, name) for name in fields},
        "normalized": asdict(normalized),
        "reconstructed": {name: getattr(reconstructed, name) for name in fields},
        "absolute_error": errors,
        "max_absolute_error": max(errors.values()),
    }


def _is_zero(value: float) -> bool:
    return math.isclose(value, 0.0, rel_tol=0.0, abs_tol=1e-12)
