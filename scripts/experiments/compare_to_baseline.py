#!/usr/bin/env python3
"""Compare an ODM run scoreboard to the documented best run (AGENTS.md / 20260624061747)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from scene_recon.matching.scoreboard import score_opensfm  # noqa: E402

# Documented bar from AGENTS.md "Current best run" (20260624061747).
BASELINE = {
    "run": "20260624061747",
    "reproj_err_px": 1.084,
    "track_len_mean": 7.27,
    "match_graph_components": 1,
    "cross_track_solid_ratio": 0.243,
    "gps_ce90": 5.0,
    "gps_le90": 2.0,
    "recon_shot_frac": 469 / 475,
    "ortho_ha": 33.5,
    "note": "laptop reference; not on disk here",
}


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: compare_to_baseline.py <run_dir> [<run_dir> ...]")
        return 2
    rows = []
    for arg in argv:
        run = Path(arg).resolve()
        odm = run if (run / "opensfm").is_dir() else run / "odm_input"
        opensfm = odm / "opensfm"
        sb = score_opensfm(opensfm, covis=None)
        cur = sb.to_json()
        tif = odm / "odm_orthophoto" / "odm_orthophoto.tif"
        cur["ortho_mb"] = round(tif.stat().st_size / 1e6, 1) if tif.is_file() else None
        cur["run"] = run.name
        rows.append(cur)

    out = {"baseline": BASELINE, "runs": rows}
    report = Path(argv[0]).resolve()
    if (report / "odm_input").is_dir():
        report = report / "match_analysis"
    else:
        report = report.parent / "match_analysis"
    report.mkdir(parents=True, exist_ok=True)
    out_path = report / "baseline_compare.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    keys = [
        ("gps_ce90", "GPS CE90 (m)", "lower"),
        ("gps_le90", "GPS LE90 (m)", "lower"),
        ("reproj_err_px", "reproj (px)", "lower"),
        ("track_len_mean", "track len mean", "higher"),
        ("cross_track_solid_ratio", "cross-track ratio", "higher"),
        ("match_graph_components", "components", "lower"),
        ("recon_shot_frac", "shot frac", "higher"),
        ("ortho_mb", "ortho MB", "info"),
    ]
    print(f"\n=== vs baseline {BASELINE['run']} ({BASELINE['note']}) ===\n")
    print(f"{'metric':<22} {'baseline':>10}  " + "  ".join(f"{r['run']:>14}" for r in rows))
    for key, label, _ in keys:
        b = BASELINE.get(key)
        vals = [r.get(key) for r in rows]
        fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
        print(f"{label:<22} {fmt(b) if b is not None else 'n/a':>10}  " + "  ".join(
            f"{fmt(v) if v is not None else 'n/a':>14}" for v in vals
        ))
    print(f"\nreport -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
