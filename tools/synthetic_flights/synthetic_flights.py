#!/usr/bin/env python3
"""Host CLI entrypoint for reusable GPU synthetic flight video generation.

Launches render_worker.py inside the GPU ModernGL/EGL Docker image
(`scene-recon-render:c270950ee59a3ffabeac51a8`), cleanly mounting the textured
ODM mesh directory, optional GT CSV, cache dir, output video dir, and catalog dir.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


DEFAULT_IMAGE = "scene-recon-render:c270950ee59a3ffabeac51a8"
TOOL_DIR = Path(__file__).resolve().parent


def build_default_clips(args: argparse.Namespace) -> list[dict]:
    start_s = "auto" if args.start_s == "auto" else float(args.start_s)
    has_gt_video = bool(args.gt_video)
    return [
        {
            "id": "gt_original",
            "group": "gt_original",
            "group_label": "Original GT",
            "title": "Original GT · Real vs Synthetic (~{agl}m AGL)" if has_gt_video else "Original GT (~{agl}m AGL)",
            "hud_label": "Original GT · Real vs Synthetic" if has_gt_video else "Original GT",
            "subtitle": (
                f"Side-by-side: original drone video ({args.gt_video.name}) vs 3D mesh render along unmodified GT trajectory"
                if has_gt_video
                else "Unmodified drone telemetry trajectory over 3D mesh"
            ),
            "mode": "gt_original",
            "start_s": start_s,
            "duration_s": args.duration_s,
            **({"gt_video": str(args.gt_video.resolve())} if has_gt_video else {}),
        },
        {
            "id": "novel_crosshatch",
            "group": "novel",
            "group_label": "Novel Synthetic",
            "title": "Multi-Angle Crosshatch (Low–High AGL)",
            "hud_label": "Crosshatch {agl}m",
            "subtitle": "Multi-lap 4-angle crosshatch with periodic low / med / high altitude cycling",
            "mode": "novel_crosshatch",
            "duration_s": args.crosshatch_duration_s,
            "n_angles": args.crosshatch_angles,
            "legs_per_angle": args.crosshatch_legs,
            "alt_low_m": args.crosshatch_alt_low,
            "alt_high_m": args.crosshatch_alt_high,
            "alt_cycles": args.crosshatch_alt_cycles,
            "min_agl_m": max(args.min_agl, 18.0),
            "pitch_low_deg": args.crosshatch_pitch_low,
            "pitch_high_deg": args.crosshatch_pitch_high,
            "inward_bias": args.crosshatch_inward_bias,
        },
    ]


def collect_mounts(ro_paths: list[Path], rw_paths: list[Path]) -> list[str]:
    """Deduplicate bind mounts cleanly, preferring rw if a path is needed both ways."""
    rw_resolved = sorted({p.resolve() for p in rw_paths})
    ro_resolved = sorted({p.resolve() for p in ro_paths})

    def is_covered(path: Path, roots: list[Path]) -> bool:
        return any(path == r or path.is_relative_to(r) for r in roots)

    final_rw: list[Path] = []
    for p in rw_resolved:
        if not is_covered(p, final_rw):
            final_rw.append(p)

    final_ro: list[Path] = []
    for p in ro_resolved:
        if is_covered(p, final_rw) or is_covered(p, final_ro):
            continue
        final_ro.append(p)

    flags: list[str] = []
    for p in final_rw:
        flags += ["--mount", f"type=bind,source={p},target={p}"]
    for p in final_ro:
        flags += ["--mount", f"type=bind,source={p},target={p},readonly"]
    return flags


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render synthetic 3D mesh flight videos using ModernGL+EGL on GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--site", required=True, help="Site identifier slug (e.g. bislah, eitan, dvira)")
    p.add_argument("--site-label", help="Human-friendly site name (default: capitalized --site)")
    p.add_argument("--odm-dir", type=Path, required=True, help="Path to ODM directory (containing odm_texturing, odm_georeferencing, opensfm)")
    p.add_argument("--gt-csv", type=Path, help="Path to GT telemetry CSV (required for gt_original / gt_lower)")
    p.add_argument("--gt-video", type=Path, help="Optional raw drone MP4 matching --gt-csv; renders gt_original side-by-side (Original | Synthetic)")
    p.add_argument("--sbs-panel-width", type=int, default=960, help="Per-panel width for side-by-side gt_original video")
    p.add_argument("--sbs-panel-height", type=int, default=540, help="Per-panel height for side-by-side gt_original video")
    p.add_argument("--only-clips", nargs="*", help="Optional subset of clip IDs to re-render (merges into existing catalog)")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for MP4s and poster JPEGs")
    p.add_argument("--catalog-out", type=Path, help="Path to output <site>-videos.json catalog")
    p.add_argument("--video-url-prefix", help="Relative URL prefix stored in catalog (default: videos/<site>)")
    p.add_argument("--cache-dir", type=Path, help="Reusable mesh & DSM disk cache dir (default: /opt/dlami/nvme/mesh-render-cache/<site>)")
    p.add_argument("--contact-sheet", type=Path, help="Optional PNG path for Nx3 visual verification contact sheet")
    p.add_argument("--spec", type=Path, help="Optional JSON file with custom clips array (overrides default 2-clip suite)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--duration-s", type=float, default=30.0)
    p.add_argument("--start-s", default="auto", help="GT clip start seconds or 'auto'")
    p.add_argument("--min-agl", type=float, default=17.0, help="Minimum safe clearance above local canopy DSM (m)")
    p.add_argument("--crosshatch-duration-s", type=float, default=120.0, help="Duration (s) for novel_crosshatch clip")
    p.add_argument("--crosshatch-angles", type=int, default=4, help="Number of sweep orientations over [0, pi)")
    p.add_argument("--crosshatch-legs", type=int, default=2, help="Parallel lawnmower legs per orientation")
    p.add_argument("--crosshatch-alt-low", type=float, default=22.0, help="Low AGL trough (m) for crosshatch cycling")
    p.add_argument("--crosshatch-alt-high", type=float, default=75.0, help="High AGL peak (m) for crosshatch cycling")
    p.add_argument("--crosshatch-alt-cycles", type=float, default=5.0, help="Full High-Med-Low-Med-High AGL cycles")
    p.add_argument("--crosshatch-pitch-low", type=float, default=-27.0, help="Camera pitch (deg) at Low AGL")
    p.add_argument("--crosshatch-pitch-high", type=float, default=-37.0, help="Camera pitch (deg) at High AGL")
    p.add_argument("--crosshatch-inward-bias", type=float, default=0.22, help="Gentle inward look-bias on outer turns")
    # Deprecated legacy flags retained for backward compatibility with older callers.
    p.add_argument("--alt-deltas", nargs="*", type=float, default=[-25.0, -42.0], help="(Deprecated) Legacy gt_lower altitude offsets")
    p.add_argument("--lower1-pitch-bias", type=float, default=0.0, help="(Deprecated) Legacy pitch bias deg for gt_lower_1")
    p.add_argument("--lower2-pitch-bias", type=float, default=-4.0, help="(Deprecated) Legacy pitch bias deg for gt_lower_2")
    p.add_argument("--figure8-alt-high", type=float, default=55.0, help="(Deprecated) Legacy figure-8 high AGL")
    p.add_argument("--figure8-alt-low", type=float, default=21.0, help="(Deprecated) Legacy figure-8 low AGL")
    p.add_argument("--figure8-alt-end", type=float, default=45.0, help="(Deprecated) Legacy figure-8 end AGL")
    p.add_argument("--figure8-pitch", type=float, default=-32.0, help="(Deprecated) Legacy figure-8 pitch")
    p.add_argument("--figure8-inward-bias", type=float, default=0.24, help="(Deprecated) Legacy figure-8 inward bias")
    p.add_argument("--figure8-center", nargs=2, type=float, metavar=("X", "Y"), help="(Deprecated) Legacy figure-8 center override")
    p.add_argument("--image", default=DEFAULT_IMAGE, help="Docker image with ModernGL + EGL + ffmpeg")
    p.add_argument("--dry-run", action="store_true", help="Print resolved job JSON and docker command without running")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    odm_dir = args.odm_dir.resolve()
    if not (odm_dir / "odm_texturing" / "odm_textured_model_geo.obj").is_file():
        raise SystemExit(f"Mesh OBJ not found under {odm_dir}/odm_texturing/")
    if not (odm_dir / "odm_georeferencing" / "odm_georeferencing_model_geo.txt").is_file():
        raise SystemExit(f"Georeferencing offset not found under {odm_dir}/odm_georeferencing/")

    gt_csv = args.gt_csv.resolve() if args.gt_csv else None
    if gt_csv is not None and not gt_csv.is_file():
        raise SystemExit(f"GT CSV not found: {gt_csv}")

    gt_video = args.gt_video.resolve() if args.gt_video else None
    if gt_video is not None and not gt_video.is_file():
        raise SystemExit(f"GT video not found: {gt_video}")

    output_dir = args.output_dir.resolve()
    cache_dir = (args.cache_dir or Path("/opt/dlami/nvme/mesh-render-cache") / args.site).resolve()
    catalog_out = (args.catalog_out or (output_dir / f"{args.site}-videos.json")).resolve()
    contact_sheet = args.contact_sheet.resolve() if args.contact_sheet else None
    video_url_prefix = args.video_url_prefix or f"videos/{args.site}"
    site_label = args.site_label or args.site.capitalize()

    if args.spec:
        spec_data = json.loads(args.spec.read_text())
        clips = spec_data["clips"] if isinstance(spec_data, dict) else spec_data
    else:
        clips = build_default_clips(args)

    # Ensure writable host directories exist before bind-mounting into container.
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    catalog_out.parent.mkdir(parents=True, exist_ok=True)
    if contact_sheet is not None:
        contact_sheet.parent.mkdir(parents=True, exist_ok=True)

    job = {
        "site": args.site,
        "site_label": site_label,
        "odm_dir": str(odm_dir),
        "gt_csv": str(gt_csv) if gt_csv else None,
        "gt_video": str(gt_video) if gt_video else None,
        "sbs_panel_width": args.sbs_panel_width,
        "sbs_panel_height": args.sbs_panel_height,
        "only_clips": list(args.only_clips) if args.only_clips else None,
        "output_dir": str(output_dir),
        "cache_dir": str(cache_dir),
        "catalog_out": str(catalog_out),
        "video_url_prefix": video_url_prefix,
        "contact_sheet": str(contact_sheet) if contact_sheet else None,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "clips": clips,
    }

    job_dir = Path(tempfile.mkdtemp(prefix=f"synth-flight-{args.site}-"))
    job_path = job_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n")

    ro_mounts = [TOOL_DIR, odm_dir, job_dir]
    if gt_csv is not None:
        ro_mounts.append(gt_csv.parent)
    if gt_video is not None:
        ro_mounts.append(gt_video.parent)
    for clip in clips:
        if clip.get("gt_csv"):
            ro_mounts.append(Path(clip["gt_csv"]).resolve().parent)
        if clip.get("gt_video"):
            ro_mounts.append(Path(clip["gt_video"]).resolve().parent)

    rw_mounts = [output_dir, cache_dir, catalog_out.parent]
    if contact_sheet is not None:
        rw_mounts.append(contact_sheet.parent)

    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "--memory", "16g", "--memory-swap", "16g", "--cpus", "6",
        "--user", f"{os.getuid()}:{os.getgid()}",
        *collect_mounts(ro_mounts, rw_mounts),
        "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "OPENBLAS_NUM_THREADS=1",
        "--entrypoint", "/code/venv/bin/python",
        args.image,
        str(TOOL_DIR / "render_worker.py"),
        "--job-json", str(job_path),
    ]

    if args.dry_run:
        print(json.dumps(job, indent=2))
        print("CMD:", " ".join(cmd))
        return

    try:
        subprocess.run(cmd, check=True)
    finally:
        try:
            job_path.unlink(missing_ok=True)
            job_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
