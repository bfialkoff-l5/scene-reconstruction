#!/usr/bin/env python3
"""Write ODM geo.txt with yaw/pitch/roll (degrees) from scored candidate poses.

ODM format (see docs.opendronemap.org/geo/):
  WGS84 UTM <zone>
  <image> easting northing altamsl yaw_deg pitch_deg roll_deg

Used only for the triangulation orientation experiment (--sfm-algorithm triangulation).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from scene_recon.video import frame_filename  # noqa: E402


def write_geo_with_angles(selected: pd.DataFrame, output_path: Path) -> None:
    if selected.empty:
        raise ValueError("empty selection")
    utm_zone = str(selected.iloc[0]["utm_zone"])
    lines = [f"WGS84 UTM {utm_zone}"]
    for frame_number, row in selected.sort_index().iterrows():
        yaw = math.degrees(float(row["yaw_rad"]))
        pitch = math.degrees(float(row["pitch_rad"]))
        roll = math.degrees(float(row["roll_rad"]))
        lines.append(
            f"{frame_filename(int(frame_number))} "
            f"{row['easting']} {row['northing']} {row['altamsl']} "
            f"{yaw} {pitch} {roll}"
        )
    output_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates_scored_csv", type=Path)
    p.add_argument("position_geo_txt", type=Path, help="existing position-only geo.txt (defines frame set)")
    p.add_argument("output_geo_txt", type=Path)
    args = p.parse_args()

    candidates = pd.read_csv(args.candidates_scored_csv, index_col=0)
    frames: list[int] = []
    for ln in args.position_geo_txt.read_text().splitlines()[1:]:
        parts = ln.split()
        if parts:
            frames.append(int(parts[0].split(".")[0]))

    missing = [f for f in frames if f not in candidates.index]
    if missing:
        raise SystemExit(f"missing poses for {len(missing)} frames (e.g. {missing[:3]})")

    selected = candidates.loc[frames].sort_index()
    write_geo_with_angles(selected, args.output_geo_txt)
    print(f"wrote {len(selected)} lines -> {args.output_geo_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
