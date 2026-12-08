#!/usr/bin/env python3
"""Tabulate GPS georeferencing error across ODM runs for A/B/C comparison.

For each run dir it reads opensfm/stats/stats.json (gps_errors + reconstruction
stats) and log.json (odmVersion, feature_type), and prints CE90/LE90, per-axis
error, Z mean/std, reprojection error, shot count, and component count.

Usage: report_gps_errors.py <run_dir> [<run_dir> ...]
  where <run_dir> contains odm_input/  (e.g. .../runs/exp_A_351cpu)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(run_dir: Path):
    inp = run_dir / "odm_input"
    stats = None
    for cand in (inp / "opensfm" / "stats" / "stats.json", inp / "odm_report" / "stats.json"):
        if cand.is_file():
            stats = json.loads(cand.read_text())
            break
    log = {}
    if (inp / "log.json").is_file():
        log = json.loads((inp / "log.json").read_text())
    return stats, log


def main() -> None:
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        print(__doc__)
        sys.exit(1)
    rows = []
    for r in runs:
        stats, log = load(r)
        if not stats:
            rows.append((r.name, "NO stats.json (SfM/georef incomplete?)", None))
            continue
        g = stats.get("gps_errors", {})
        rs = stats.get("reconstruction_statistics", {})
        ver = log.get("odmVersion", "?")
        ft = (log.get("options", {}) or {}).get("feature_type", "?")
        rows.append((r.name, None, {
            "ver": ver, "feat": ft,
            "ce90": g.get("ce90"), "le90": g.get("le90"),
            "avg_err": g.get("average_error"),
            "ex": g.get("error", {}).get("x"), "ey": g.get("error", {}).get("y"), "ez": g.get("error", {}).get("z"),
            "zmean": g.get("mean", {}).get("z"), "zstd": g.get("std", {}).get("z"),
            "reproj_px": rs.get("reprojection_error_pixels"),
            "shots": f"{rs.get('reconstructed_shots_count')}/{rs.get('initial_shots_count')}",
            "comp": rs.get("components"),
        }))

    hdr = ["run", "ODM", "feat", "CE90", "LE90", "avgErr", "errX", "errY", "errZ", "Zmean", "Zstd", "reprojPx", "shots", "comp"]
    print("  ".join(f"{h:>9}" if i else f"{h:<18}" for i, h in enumerate(hdr)))
    for name, err, d in rows:
        if err:
            print(f"{name:<18}  {err}")
            continue
        def f(v, p=2):
            return f"{v:.{p}f}" if isinstance(v, (int, float)) else str(v)
        cols = [name.ljust(18), str(d["ver"]).rjust(9), str(d["feat"])[:9].rjust(9),
                f(d["ce90"]).rjust(9), f(d["le90"]).rjust(9), f(d["avg_err"]).rjust(9),
                f(d["ex"]).rjust(9), f(d["ey"]).rjust(9), f(d["ez"]).rjust(9),
                f(d["zmean"]).rjust(9), f(d["zstd"]).rjust(9), f(d["reproj_px"], 3).rjust(9),
                str(d["shots"]).rjust(9), str(d["comp"]).rjust(9)]
        print("  ".join(cols))


if __name__ == "__main__":
    main()
