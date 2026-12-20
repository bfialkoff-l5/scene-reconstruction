#!/usr/bin/env python3
"""
Reusable, site-agnostic From-Scratch Repaired ODM/OpenSfM v2 Pipeline Runner (`region-odm-v2`).

Designed so Eitan, Bislah, and Ashkelon run the EXACT SAME mathematically verified recipe
(provenance-tracked, zero rotation priors, zero site-specific hacks).

Stages (individually resumable via --from-stage / --stop-after):
  1. prep              : Hardlink (or copy across filesystems) raw images, copy geo.txt, seed
                         cameras.json in OpenSfM ``(w-1)/2`` principal-point convention
                         (optional legacy ``+0.5/max(w,h)`` upgrade via ``--half-pixel-pp-fix``),
                         strip any rotation_priors.json, run ODM `dataset` stage (dop=3.5m), and
                         init OpenSfM metadata + config.yaml (`bundle_use_rotation_prior: false`).
  2. sparse            : `detect_features` (1920px RootSIFT, 8000 min frames,
                         sift_peak_threshold=0.066) -> deterministic 64-center float32 VLAD
                         codebook -> optional internal intrinsics pre-pass (`2b5_precal_intrinsics`,
                         zero feature re-extraction) -> `match_features` (FLANN/GPU + GPS64 +
                         Order10 + VLAD64@350m) -> `create_tracks` -> incremental `reconstruct`
                         (`optimize_camera_parameters: false`, `local_bundle_radius: 3`) ->
                         SO(3) roll-flip & continuity guard.
  3. selfcal           : Two-stage full-graph Self-Calibrated Brown BA (Stage 1: 80k tracks
                         ITERATIVE_SCHUR, gps_sd=1.5m; Stage 2: re-triangulate all tracks +
                         full-graph SPARSE_SCHUR matched weight + final <3.0px & >=1.0deg filter)
                         + `export_geocoords` + proper ODM topocentric <-> UTM swap.
  4. gate              : Stage-1 Sparse Gate verification JSON (`stage1_sparse_gate.json`).
  5. geolock           : Optional Tier 1 strict rigid 4-DOF (`dE, dN, dZ, yaw`) snap to
                         `--reference-ortho-gpkg` (+ optional `--reference-dtm-gpkg`) preserving
                         reprojection error to machine precision (< 1e-9 px).
  6. undistort         : `opensfm undistort` (1920px TIF) + `export_visualsfm --points` +
                         `export_openmvs`.
  7. dense             : OpenMVS GPU 960px depthmaps + `--sub-scene-area 120000` split + per-tile
                         fusion & `-20` visibility filter + raw & filtered PLY merge.
  8. mesh_ortho        : Default `openmvs_graphcut`: ODM `--skip-3dmodel` filterpoints + 2.5D
                         mesh -> OpenMVS Delaunay Graph-Cut `ReconstructMesh` (+ GPU `RefineMesh`
                         L1 + hole-free outer-skirt trim) -> GPU Face-ID Z-Buffer custom datacost
                         (`-D custom_datacost.spt`) + stock `texrecon` (`--skip_global_seam_leveling`)
                         -> ODM `--rerun-from mvs_texturing --skip-3dmodel` for 2.5D texturing,
                         georeferenced LAZ, and 5 cm GeoTIFF ortho. Legacy `--mesh-method poisson`
                         remains supported.
  9. calibrate_outputs : Export refined Brown intrinsics (`cameras.refined.json`,
                         `intrinsicK.refined.csv`), keyframe poses (`refined_extrinsics.csv`),
                         and optional zero-shortcut per-frame `gt_<stream>.refined.csv` visual
                         localization + VI polish for matched flight records.
 10. provenance        : Write `odm_input/provenance.json` and consolidated `benchmark.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from . import DEFAULT_DOCKER_IMAGE, STAGES
from .pose_io import load_geo_txt, parse_shot_filename
from .precal_intrinsics import (
    evaluate_precal_promotion,
    prepare_precal_workspace,
    promote_precal_camera,
    select_precal_subset,
)

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))


def ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy_images(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    src_files = sorted(f for f in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, f)))
    linked = 0
    copied = 0
    skipped = 0
    same_dev = os.stat(src_dir).st_dev == os.stat(dst_dir).st_dev
    for fname in src_files:
        s = os.path.join(src_dir, fname)
        d = os.path.join(dst_dir, fname)
        if os.path.exists(d):
            skipped += 1
            continue
        if same_dev:
            os.link(s, d)
            linked += 1
        else:
            shutil.copy2(s, d)
            copied += 1
    print(f"[{ts()}] Images prepared in {dst_dir}: total={len(src_files)}, linked={linked}, copied={copied}, existing={skipped}", flush=True)


def prepare_lab_cameras(src_cameras_json: str, workspace: str, odm_input: str, apply_half_pixel_fix: bool) -> dict:
    with open(src_cameras_json, "r") as f:
        raw = json.load(f)
    shutil.copy2(src_cameras_json, os.path.join(workspace, "cameras.seed_raw.json"))

    corrected = {}
    for cid, c in raw.items():
        d = dict(c)
        w, h = int(d["width"]), int(d["height"])
        scale = float(max(w, h))
        if apply_half_pixel_fix:
            shift = 0.5 / scale
            d["c_x"] = float(d["c_x"]) + shift
            d["c_y"] = float(d["c_y"]) + shift
        corrected[cid] = d

    lab_seed_path = os.path.join(workspace, "cameras.lab_seed.json")
    odm_cam_path = os.path.join(odm_input, "cameras.json")
    for p in [lab_seed_path, odm_cam_path]:
        with open(p, "w") as f:
            json.dump(corrected, f, indent=2)
    print(f"[{ts()}] Prepared lab seed cameras.json (half_pixel_pp_fix={apply_half_pixel_fix}) -> {lab_seed_path}", flush=True)
    return corrected


def host_gpu_available() -> bool:
    """Return True if an NVIDIA GPU appears available on the host for Docker `--gpus all`."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def prebuild_cpp_kernels(tmp_dir: str) -> dict:
    """Pre-compile C++17 OpenMP accelerator `.so` files on the host into `<workspace>/.tmp`.

    Stock `opendronemap/odm:3.6.1-gpu` omits `g++` while shipping forward-compatible
    GLIBC 2.39, `libstdc++.so.6`, and `libgomp.so.1`. Prebuilding into `<workspace>/.tmp`
    (mounted as `/datasets/.tmp` = `TMPDIR` inside the container) lets the container and
    host stages load native kernels directly without modifying the stock Docker image.
    """
    from . import brown_pose_ba, fast_create_tracks, fast_triangulate

    os.makedirs(tmp_dir, exist_ok=True)
    built = {}
    for name, mod in (
        ("fast_triangulate", fast_triangulate),
        ("fast_create_tracks", fast_create_tracks),
        ("brown_pose_ba", brown_pose_ba),
    ):
        try:
            so = mod.prebuild_so(tmp_dir)
            if so:
                built[name] = so
        except Exception as exc:
            print(f"[{ts()}] Warning: host prebuild of {name} skipped ({exc})", flush=True)
    if built:
        print(
            f"[{ts()}] Prebuilt host C++ accelerator kernels in {tmp_dir}: "
            + ", ".join(f"{k}={os.path.basename(v)}" for k, v in built.items()),
            flush=True,
        )
    return built


def docker_run(
    image: str,
    workspace: str,
    inner_cmd: list,
    entrypoint: str | None = None,
    gpus: bool = False,
    memory: str = "54g",
    extra_mounts: list | None = None,
    extra_env: dict | None = None,
    log_path: str | None = None,
):
    uid, gid = os.getuid(), os.getgid()
    tmp_dir = os.path.join(workspace, ".tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    cmd = [
        "docker", "run", "--rm",
        "--user", f"{uid}:{gid}",
        "--memory", memory,
        "-w", "/datasets/.tmp",
        "-v", f"{workspace}:/datasets",
        "-v", f"{RUNNER_DIR}:/runner:ro",
        "-e", "HOME=/datasets/.tmp",
        "-e", "TMPDIR=/datasets/.tmp",
        "-e", "PYTHONPATH=/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages:/code/SuperBuild/install/bin/opensfm",
    ]
    if extra_env:
        for k, v in extra_env.items():
            cmd += ["-e", f"{k}={v}"]
    # Explicitly NEVER pass SCENE_RECON_ROTATION_PRIORS or REGION_ODM_DEPTH_CAP.
    if gpus:
        cmd += ["--gpus", "all"]
    if os.path.isdir("/data/geo-resources"):
        cmd += ["-v", "/data/geo-resources:/geo:ro"]
    if extra_mounts:
        for m in extra_mounts:
            cmd += ["-v", m]
    if entrypoint is not None:
        cmd += ["--entrypoint", entrypoint]
    cmd.append(image)
    cmd += inner_cmd

    print(f"[{ts()}] EXEC: {' '.join(cmd)}", flush=True)
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "ab") as lf:
            header = f"\n[{ts()}] === CMD: {' '.join(cmd)} ===\n".encode("utf-8")
            lf.write(header)
            lf.flush()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                # Stream concise progress to stdout while full log goes to file
                try:
                    txt = line.decode("utf-8", errors="replace")
                    if not txt.startswith(("Estimated depth-maps", "Geometric-consistent", "Filtered depth-maps")):
                        sys.stdout.write(txt)
                        sys.stdout.flush()
                except Exception:
                    pass
            ret = proc.wait()
            if ret != 0:
                raise subprocess.CalledProcessError(ret, cmd)
    else:
        subprocess.run(cmd, check=True)


def load_coords_and_proj(odm_input: str):
    georef = os.path.join(odm_input, "odm_georeferencing")
    with open(os.path.join(georef, "coords.txt"), "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    e0, n0 = [float(x) for x in lines[1].split()[:2]]
    with open(os.path.join(georef, "proj.txt"), "r") as f:
        proj4 = f.read().strip()
    return e0, n0, proj4


def save_timings(workspace: str, timings: dict):
    with open(os.path.join(workspace, "stage_timings.json"), "w") as f:
        json.dump(timings, f, indent=2)


def write_consolidated_benchmark(workspace: str, odm_input: str, timings: dict, threads: int):
    lines = [
        f"Region ODM v2 (from-scratch) Benchmarking Summary — {ts()}",
        f"Workspace: {workspace}",
        f"CPU Cores: {threads}",
        "",
    ]
    total = 0.0
    for k, v in timings.items():
        if isinstance(v, (int, float)):
            lines.append(f"{k}: {v:.2f} seconds ({v / 60.0:.2f} min)")
            total += float(v)
    lines.append("")
    lines.append(f"TOTAL pipeline runtime: {total:.2f} seconds ({total / 60.0:.2f} min)")

    odm_bench = os.path.join(odm_input, "benchmark.txt")
    if os.path.exists(odm_bench):
        lines.append("")
        lines.append("--- ODM Stage Benchmark (odm_input/benchmark.txt) ---")
        lines.append(open(odm_bench, "r").read().strip())

    out_path = os.path.join(workspace, "benchmark.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[{ts()}] Wrote consolidated benchmark to {out_path}", flush=True)


def discover_flight_records(
    reconstruction: Mapping[str, Any],
    flight_records: Sequence[str] = (),
    raw_flights_dir: str = "",
) -> list[dict[str, Any]]:
    """Auto-discover raw flight `(video_path, gt_csv)` records matched to registered shots.

    Matches `<flight_slug>__<stream>__<frame>.<ext>` shot prefixes from `reconstruction`
    against explicit `--flight-records` directories and `<raw_flights_dir>/<flight_slug>/`
    subdirectories. Looks for `<dir>/<stream>.mp4` plus `<dir>/_derived_v2/gt_<stream>.csv`
    (falling back to `<dir>/gt_<stream>.csv`).
    """
    pair_counts: dict[tuple[str, str], int] = {}
    for shot_name in reconstruction.get("shots", {}).keys():
        fl, st, _fn = parse_shot_filename(shot_name)
        if not st:
            continue
        pair_counts[(fl, st)] = pair_counts.get((fl, st), 0) + 1

    valid_pairs = {k: v for k, v in pair_counts.items() if v >= 2}
    if not valid_pairs:
        return []

    candidate_dirs: list[Path] = []
    seen_dirs: set[Path] = set()

    def _add_dir(p: Path) -> None:
        rp = p.resolve()
        if rp.is_dir() and rp not in seen_dirs:
            seen_dirs.add(rp)
            candidate_dirs.append(rp)

    for rec_dir in flight_records:
        if rec_dir:
            _add_dir(Path(rec_dir))

    if raw_flights_dir:
        raw_root = Path(raw_flights_dir)
        if raw_root.is_dir():
            slugs = sorted({fl for fl, _st in valid_pairs.keys() if fl})
            for fl in slugs:
                _add_dir(raw_root / fl)
            if any(fl == "" for fl, _st in valid_pairs.keys()):
                _add_dir(raw_root)

    discovered: list[dict[str, Any]] = []
    matched_pairs: set[tuple[str, str]] = set()

    for d in candidate_dirs:
        # Prefer exact flight_slug == dir.name matches first; otherwise match any stream mp4 inside `d`
        exact = [pair for pair in sorted(valid_pairs.keys()) if pair[0] and pair[0] == d.name]
        candidates = exact if exact else sorted(valid_pairs.keys())

        for fl, st in candidates:
            if (fl, st) in matched_pairs:
                continue
            vid = d / f"{st}.mp4"
            if not vid.is_file():
                continue
            gt_candidates = [
                d / "_derived_v2" / f"gt_{st}.csv",
                d / f"gt_{st}.csv",
            ]
            gt_path = next((p for p in gt_candidates if p.is_file()), None)
            if gt_path is None:
                continue

            matched_pairs.add((fl, st))
            discovered.append(
                {
                    "flight_slug": fl,
                    "stream": st,
                    "flight_dir": str(d),
                    "video_path": str(vid),
                    "gt_csv": str(gt_path),
                    "keyframe_count": int(valid_pairs[(fl, st)]),
                }
            )

    return discovered


def run_precal_intrinsics_pass(
    *,
    workspace: str,
    odm_input: str,
    args: argparse.Namespace,
    fast_mode: bool,
    use_gpu_match: bool,
    match_cmd: str,
    tracks_cmd: str,
    recon_cmd: str,
    blas_guard_env: dict[str, str],
) -> dict[str, Any]:
    """Execute Pillar 1 internal intrinsics pre-pass (`2b5_precal_intrinsics`) inside `.precal_tmp`."""
    t0 = time.time()
    report_path = os.path.join(workspace, "precal_intrinsics_report.json")
    images_dir = os.path.join(odm_input, "images")
    all_images = sorted(
        f for f in os.listdir(images_dir) if os.path.isfile(os.path.join(images_dir, f))
    )
    n_images = len(all_images)

    if args.no_precal_pass:
        report: dict[str, Any] = {
            "status": "skipped",
            "promoted": False,
            "reason": "Disabled via --no-precal-pass.",
            "total_images": n_images,
            "precal_min_images": int(args.precal_min_images),
            "precal_max_images": int(args.precal_max_images),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"[{ts()}] 2b5_precal_intrinsics skipped ({report['reason']})", flush=True)
        return report

    if (not args.force_precal_pass) and (n_images <= int(args.precal_min_images)):
        report = {
            "status": "skipped",
            "promoted": False,
            "reason": (
                f"Dataset size ({n_images}) <= --precal-min-images ({args.precal_min_images}); "
                f"pass --force-precal-pass to run pre-pass on small datasets."
            ),
            "total_images": n_images,
            "precal_min_images": int(args.precal_min_images),
            "precal_max_images": int(args.precal_max_images),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"[{ts()}] 2b5_precal_intrinsics skipped ({report['reason']})", flush=True)
        return report

    geo_coords = load_geo_txt(os.path.join(odm_input, "geo.txt"))
    subset, subset_diag = select_precal_subset(
        all_images,
        geo_coords,
        max_images=int(args.precal_max_images),
        return_diagnostics=True,
    )
    precal_ws = os.path.join(workspace, ".precal_tmp")
    precal_log = os.path.join(workspace, "precal_intrinsics.log")
    print(
        f"\n[{ts()}] --- Sparse sub-stage: 2b5_precal_intrinsics "
        f"(subset={len(subset)}/{n_images}, flights={subset_diag['num_flights']}, "
        f"per_flight={subset_diag['per_flight_counts']}) ---",
        flush=True,
    )

    prep_info = prepare_precal_workspace(odm_input, precal_ws, subset)
    osfm_bin = "/code/SuperBuild/install/bin/opensfm/bin/opensfm"
    no_fast_cpp_flag = " --no-fast-cpp" if not fast_mode else ""
    min_s1_obs = 4 if len(subset) < 120 else 6

    try:
        precal_steps = [
            ("precal_2c_match_features", match_cmd, use_gpu_match),
            ("precal_2d_create_tracks", tracks_cmd, False),
            ("precal_2e_reconstruct", recon_cmd, False),
        ]
        if not args.skip_roll_repair:
            precal_steps.append(
                (
                    "precal_2f_repair_rolled_shots",
                    f"python3 /runner/repair_rolled_shots.py "
                    f"--opensfm-dir /datasets/odm_input/opensfm "
                    f"--input-recon /datasets/odm_input/opensfm/reconstruction.json "
                    f"--gps-sd {args.gps_sd_stage1} "
                    f"--threads {args.threads}",
                    False,
                )
            )
        precal_steps.append(
            (
                "precal_3a_selfcal_full_ba",
                f"python3 /runner/run_selfcal_full_ba.py "
                f"--opensfm-dir /datasets/odm_input/opensfm "
                f"--gps-sd {args.gps_sd_stage1} "
                f"--threads {args.threads} "
                f"--min-stage1-obs {min_s1_obs} "
                f"--cameras-selfcal-out /datasets/odm_input/cameras.selfcal.json "
                f"--cameras-main-out /datasets/odm_input/cameras.json{no_fast_cpp_flag}",
                False,
            )
        )

        # Run sub-stages inside stock container mounted at precal_ws:/datasets
        for step_name, step_cmd, step_gpu in precal_steps:
            print(f"[{ts()}]   [precal] {step_name}...", flush=True)
            docker_run(
                args.docker_image,
                precal_ws,
                ["-c", step_cmd],
                entrypoint="bash",
                gpus=step_gpu,
                memory=args.docker_memory,
                extra_env=blas_guard_env if fast_mode else None,
                log_path=precal_log,
            )

        # Optional export_geocoords so check_sparse_gate GPS residuals are UTM-consistent
        precal_odm = os.path.join(precal_ws, "odm_input")
        precal_osfm = os.path.join(precal_odm, "opensfm")
        coords_p = os.path.join(precal_odm, "odm_georeferencing", "coords.txt")
        proj_p = os.path.join(precal_odm, "odm_georeferencing", "proj.txt")
        if os.path.isfile(coords_p) and os.path.isfile(proj_p):
            e0, n0, proj4 = load_coords_and_proj(precal_odm)
            docker_run(
                args.docker_image,
                precal_ws,
                [
                    "-c",
                    f'{osfm_bin} export_geocoords --reconstruction --proj "{proj4}" '
                    f"--offset-x {e0} --offset-y {n0} /datasets/odm_input/opensfm",
                ],
                entrypoint="bash",
                memory=args.docker_memory,
                log_path=precal_log,
            )
            geocoords_p = os.path.join(precal_osfm, "reconstruction.geocoords.json")
            if os.path.isfile(geocoords_p):
                shutil.copy2(geocoords_p, os.path.join(precal_osfm, "reconstruction.json"))

        # Stage-4 sparse gate on pre-cal subset
        print(f"[{ts()}]   [precal] precal_4_sparse_gate...", flush=True)
        docker_run(
            args.docker_image,
            precal_ws,
            [
                "-c",
                "python3 /runner/check_sparse_gate.py "
                "--odm-input /datasets/odm_input "
                "--lab-cameras /datasets/cameras.lab_seed.json "
                "--out-json /datasets/stage1_sparse_gate.json",
            ],
            entrypoint="bash",
            memory=args.docker_memory,
            log_path=precal_log,
        )

        # Evaluate safety gates & promotion decision
        seed_path = os.path.join(workspace, "cameras.lab_seed.json")
        if not os.path.isfile(seed_path):
            seed_path = os.path.join(odm_input, "cameras.json")
        with open(seed_path, "r", encoding="utf-8") as fh:
            seed_cam = json.load(fh)
        with open(os.path.join(precal_odm, "cameras.selfcal.json"), "r", encoding="utf-8") as fh:
            precal_cam = json.load(fh)
        with open(os.path.join(precal_ws, "stage1_sparse_gate.json"), "r", encoding="utf-8") as fh:
            gate_json = json.load(fh)

        report = evaluate_precal_promotion(
            seed_cam_dict=seed_cam,
            precal_cam_dict=precal_cam,
            gate_json=gate_json,
            total_subset_images=len(subset),
        )
        report["subset_diagnostics"] = subset_diag
        report["workspace_prep"] = {
            "images_linked": prep_info["images_linked"],
            "features_linked": prep_info["features_linked"],
            "exif_linked": prep_info["exif_linked"],
            "kernels_linked": prep_info["kernels_linked"],
            "vlad_linked": prep_info["vlad_linked"],
        }
        report["precal_gate_summary"] = {
            "registered_shots": gate_json.get("registered_shots"),
            "total_images": gate_json.get("total_images"),
            "registration_pct": gate_json.get("registration_pct"),
            "num_3d_points": gate_json.get("num_3d_points"),
            "reprojection_px": gate_json.get("reprojection_px"),
            "cross_flight_pct": gate_json.get("cross_flight_tracks", {}).get("cross_flight_pct"),
        }

        if report["promoted"]:
            promoted_files = promote_precal_camera(odm_input, precal_cam)
            precal_save = os.path.join(odm_input, "cameras.precal.json")
            with open(precal_save, "w", encoding="utf-8") as pfh:
                json.dump(precal_cam, pfh, indent=2)
            report["promoted_files"] = promoted_files + [precal_save]
            d = report["deltas"]
            s_px = report["seed_camera"]["px"]
            p_px = report["precal_camera"]["px"]
            print(
                f"[{ts()}] 2b5_precal_intrinsics PROMOTED K_precal -> camera_models*.json: "
                f"fx {s_px['fx']:.2f} -> {p_px['fx']:.2f} px ({d['dfx_pct']:+.2f}%), "
                f"cx {s_px['cx']:.2f} -> {p_px['cx']:.2f} px ({d['dcx_px']:+.2f}px), "
                f"cy {s_px['cy']:.2f} -> {p_px['cy']:.2f} px ({d['dcy_px']:+.2f}px)",
                flush=True,
            )
        else:
            print(
                f"[{ts()}] 2b5_precal_intrinsics status={report['status']}: {report['reason']}",
                flush=True,
            )
    except Exception as exc:
        print(
            f"[{ts()}] WARNING: 2b5_precal_intrinsics sub-pipeline failed ({exc}); "
            f"keeping lab seed K safely.",
            flush=True,
        )
        report = {
            "status": "rejected_gates",
            "promoted": False,
            "reason": f"Pre-cal sub-pipeline error: {exc}; keeping lab seed K.",
            "error": str(exc),
            "subset_diagnostics": subset_diag,
        }
    finally:
        if os.path.exists(precal_ws):
            shutil.rmtree(precal_ws, ignore_errors=True)

    report["elapsed_sec"] = round(time.time() - t0, 2)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[{ts()}] Wrote pre-cal report -> {report_path} ({report['elapsed_sec']:.1f}s)", flush=True)
    return report


def build_texrecon_3d_cmd(
    *,
    nvm_ctr: str = "/datasets/odm_input/opensfm/undistorted/reconstruction.nvm",
    mesh_ctr: str = "/datasets/odm_input/odm_meshing/odm_mesh.ply",
    out_prefix_ctr: str = "/datasets/odm_input/odm_texturing/odm_textured_model_geo",
    datacost_spt_ctr: str | None = "/datasets/odm_input/odm_texturing/custom_datacost.spt",
    keep_unseen_faces: bool = True,
    skip_global_seam_leveling: bool = True,
    tex_threads: int = 6,
    max_texture_size: int = 8192,
) -> list[str]:
    """Build stock `/code/SuperBuild/install/bin/texrecon` argument list for 3D texturing."""
    cmd = [nvm_ctr, mesh_ctr, out_prefix_ctr]
    if datacost_spt_ctr:
        cmd += ["-D", datacost_spt_ctr]
    else:
        cmd += ["-d", "gmi", "-o", "gauss_clamping"]
    cmd += ["-t", "none", "--no_intermediate_results"]
    if keep_unseen_faces:
        cmd.append("--keep_unseen_faces")
    if skip_global_seam_leveling:
        cmd.append("--skip_global_seam_leveling")
    cmd += [
        f"--num_threads={int(tex_threads)}",
        f"--max_texture_size={int(max_texture_size)}",
    ]
    return cmd


def _run_custom_3d_texturing(
    *,
    workspace: str,
    odm_input: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run Tier 2 3D texturing: optional radiometric norm -> GPU datacost (-D .spt) -> stock texrecon -> lossless 4K atlas repack."""
    from . import atlas_repack, radiometric_norm, texrecon_datacost, viewer_publish

    tex_dir = Path(odm_input) / "odm_texturing"
    # Clean stale texture atlases/OBJ/MTL from prior runs so no orphaned PNGs remain
    if tex_dir.is_dir():
        shutil.rmtree(tex_dir, ignore_errors=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    mesh_ply = Path(odm_input) / "odm_meshing" / "odm_mesh.ply"
    spt_host = tex_dir / "custom_datacost.spt"
    spt_ctr: str | None = None
    datacost_stats: dict[str, Any] | None = None
    radnorm_stats: dict[str, Any] | None = None
    repack_stats: dict[str, Any] | None = None

    gpu_ok = host_gpu_available()
    img_ok = viewer_publish.docker_image_exists(texrecon_datacost.DEFAULT_RENDER_IMAGE)

    # Tier 2A: Cross-flight Lambertian & flight-coherent linear-light radiometric normalization
    rad_dir = Path(workspace) / ".tmp" / "radnorm"
    nvm_host_for_tex: Path | None = None
    nvm_ctr_for_tex = "/datasets/odm_input/opensfm/undistorted/reconstruction.nvm"
    if getattr(args, "radiometric_norm", True):
        if gpu_ok and img_ok:
            print(f"[{ts()}] Running Tier 2A cross-flight radiometric normalization -> {rad_dir}", flush=True)
            radnorm_stats = radiometric_norm.run_radiometric_norm_in_docker(
                odm_input=odm_input,
                mesh_ply=mesh_ply,
                out_dir=rad_dir,
                summary_json=Path(workspace) / "radiometric_norm_summary.json",
                docker_image=texrecon_datacost.DEFAULT_RENDER_IMAGE,
                memory=args.docker_memory,
                log_path=os.path.join(workspace, "radiometric_norm.log"),
            )
            nvm_host_for_tex = rad_dir / "reconstruction.nvm"
            nvm_ctr_for_tex = "/datasets/.tmp/radnorm/reconstruction.nvm"
        else:
            print(
                f"[{ts()}] WARNING: --radiometric-norm requested but skipped "
                f"(gpu_available={gpu_ok}, render_image_present={img_ok}).",
                flush=True,
            )

    try:
        if args.custom_texrecon_datacost:
            if gpu_ok and img_ok:
                print(
                    f"[{ts()}] Building GPU custom texrecon datacost (max_angle_deg={args.texrecon_max_angle_deg}) -> {spt_host}",
                    flush=True,
                )
                datacost_stats = texrecon_datacost.build_texrecon_datacost_in_docker(
                    odm_input=odm_input,
                    mesh_ply=mesh_ply,
                    out_spt=spt_host,
                    nvm_path=nvm_host_for_tex,
                    docker_image=texrecon_datacost.DEFAULT_RENDER_IMAGE,
                    memory=args.docker_memory,
                    max_angle_deg=args.texrecon_max_angle_deg,
                    angle_power=args.texrecon_angle_power,
                    sharpness_weight=args.texrecon_sharpness_weight,
                    cost_scale=args.texrecon_cost_scale,
                    cost_gamma=args.texrecon_cost_gamma,
                    min_ratio=args.texrecon_min_ratio,
                    min_keep_views=args.texrecon_min_keep_views,
                    log_path=os.path.join(workspace, "texrecon_datacost.log"),
                )
                spt_ctr = "/datasets/odm_input/odm_texturing/custom_datacost.spt"
            else:
                print(
                    f"[{ts()}] WARNING: --custom-texrecon-datacost requested but skipped "
                    f"(gpu_available={gpu_ok}, render_image_present={img_ok}); "
                    f"falling back to stock texrecon -d gmi -o gauss_clamping.",
                    flush=True,
                )

        tex_cmd = build_texrecon_3d_cmd(
            nvm_ctr=nvm_ctr_for_tex,
            datacost_spt_ctr=spt_ctr,
            keep_unseen_faces=bool(args.texturing_keep_unseen_faces),
            skip_global_seam_leveling=bool(args.texturing_skip_global_seam_leveling),
            tex_threads=int(args.tex_threads),
            max_texture_size=8192,
        )
        docker_run(
            args.docker_image,
            workspace,
            tex_cmd,
            entrypoint="/code/SuperBuild/install/bin/texrecon",
            gpus=False,
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "odm_tex3d.log"),
        )
    finally:
        if rad_dir.exists():
            shutil.rmtree(rad_dir, ignore_errors=True)

    # Match ODM mvstex.py compatibility contract: copy odm_textured_model_geo.mtl -> odm_textured_model.mtl
    geo_mtl = tex_dir / "odm_textured_model_geo.mtl"
    if geo_mtl.is_file():
        shutil.copy2(geo_mtl, tex_dir / "odm_textured_model.mtl")

    # Reclaim large (~350-500 MB) binary .spt once texrecon succeeds while keeping .stats.json for provenance
    geo_obj = tex_dir / "odm_textured_model_geo.obj"
    if geo_obj.is_file() and spt_host.is_file():
        try:
            spt_host.unlink()
        except OSError:
            pass

    # Tier 2C: Lossless 4K UV atlas repacking (eliminates 160-500 fragmented small PNGs with 0.00 metric loss)
    if getattr(args, "repack_atlases", True) and geo_obj.is_file():
        repack_stats = atlas_repack.repack_textured_obj_atlases(
            geo_obj,
            atlas_size=int(getattr(args, "atlas_size", 4096)),
            pad_px=2,
            bleed_iters=4,
            shrink_last_sheet=True,
            io_threads=min(int(args.threads), 8),
        )
        (Path(workspace) / "atlas_repack_summary.json").write_text(
            json.dumps(repack_stats, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "used_radiometric_norm": radnorm_stats is not None,
        "radiometric_norm_stats": radnorm_stats,
        "used_custom_datacost": spt_ctr is not None,
        "datacost_stats": datacost_stats,
        "repacked_atlases": repack_stats is not None,
        "atlas_repack_stats": repack_stats,
    }


def _run_stage8d_with_clean_ortho_views(
    *,
    workspace: str,
    odm_input: str,
    args: argparse.Namespace,
    common_odm_flags: list[str],
) -> None:
    """Run ODM 2.5D texturing -> georef -> DEM -> 5cm orthophoto with symmetrically border-cropped views.

    Symmetrically cropping `(mx, my)` from all 4 edges preserves the exact NVM principal point
    `(W/2, H/2)` and focal length `f` while eliminating black undistortion borders from 2.5D
    `mvs_texturing` and `odm_orthophoto.tif`. Always restores original undistorted images in `finally`.
    """
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from . import texrecon_datacost

    undist_imgs_dir = Path(odm_input) / "opensfm" / "undistorted" / "images"
    orig_backup = Path(odm_input) / "opensfm" / "undistorted" / "images_orig_full"
    cropped_dir = Path(odm_input) / "opensfm" / "undistorted" / "images_ortho_clean"
    swapped = False

    if undist_imgs_dir.is_dir() and not orig_backup.exists():
        img_files = sorted(
            [p for p in undist_imgs_dir.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff", ".png", ".jpg", ".jpeg")]
        )
        if img_files:
            with Image.open(img_files[0]) as im0:
                W, H = im0.size
            cam_json = Path(odm_input) / "cameras.json"
            _, _, bstats = texrecon_datacost.compute_undistort_valid_mask(
                img_files,
                W,
                H,
                cameras_json=cam_json if cam_json.is_file() else None,
                erosion_px=8,
                n_sample=8,
            )
            t_b, b_b, l_b, r_b = bstats.get("curved_lt99_tblr_px", [0, 0, 0, 0])
            mx = min(W // 6, max(int(l_b), int(r_b)) + 4) if max(int(l_b), int(r_b)) > 0 else 0
            my = min(H // 6, max(int(t_b), int(b_b)) + 4) if max(int(t_b), int(b_b)) > 0 else 0
            if mx > 0 or my > 0:
                print(
                    f"[{ts()}] Stage 8d ortho border-mask: symmetric crop mx={mx}px, my={my}px "
                    f"({W}x{H} -> {W - 2*mx}x{H - 2*my}) across {len(img_files):,} views...",
                    flush=True,
                )
                if cropped_dir.exists():
                    shutil.rmtree(cropped_dir, ignore_errors=True)
                cropped_dir.mkdir(parents=True, exist_ok=True)
                box = (mx, my, W - mx, H - my)

                def _crop_one(src: Path) -> None:
                    dst_path = cropped_dir / src.name
                    if src.suffix.lower() in (".tif", ".tiff"):
                        import warnings
                        import numpy as np
                        import rasterio
                        from rasterio.errors import NotGeoreferencedWarning

                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", NotGeoreferencedWarning)
                            with Image.open(src) as im:
                                arr = np.asarray(im.crop(box))
                            if arr.ndim == 2:
                                arr = arr[:, :, np.newaxis]
                            profile = {
                                "driver": "GTiff",
                                "height": int(arr.shape[0]),
                                "width": int(arr.shape[1]),
                                "count": int(arr.shape[2]),
                                "dtype": arr.dtype,
                                "compress": "lzw",
                                "predictor": 2,
                                "interleave": "pixel",
                                "tiled": False,
                            }
                            with rasterio.open(dst_path, "w", **profile) as dst:
                                for b in range(arr.shape[2]):
                                    dst.write(arr[:, :, b], b + 1)
                    else:
                        with Image.open(src) as im:
                            im.crop(box).save(dst_path)

                with ThreadPoolExecutor(max_workers=min(int(args.threads), 12)) as ex:
                    list(ex.map(_crop_one, img_files))
                os.rename(undist_imgs_dir, orig_backup)
                os.rename(cropped_dir, undist_imgs_dir)
                swapped = True

    try:
        docker_run(
            args.docker_image,
            workspace,
            common_odm_flags + [
                "--skip-3dmodel",
                "--rerun-from", "mvs_texturing",
                "--max-concurrency", str(args.tex_threads),
            ],
            gpus=True,
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "odm_tex_ortho_m20.log"),
        )
    finally:
        if swapped and orig_backup.is_dir():
            if undist_imgs_dir.exists():
                shutil.rmtree(undist_imgs_dir, ignore_errors=True)
            os.rename(orig_backup, undist_imgs_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Site-agnostic Region ODM v2 from-scratch pipeline runner")
    ap.add_argument("--site", required=True, help="Site name (e.g. eitan, bislah, ashkelon)")
    ap.add_argument("--workspace", required=True, help="Output workspace directory on NVMe")
    ap.add_argument("--images-dir", required=True, help="Source raw images directory")
    ap.add_argument("--geo-txt", required=True, help="Source geo.txt file")
    ap.add_argument("--cameras-json", required=True, help="Source lab cameras.json seed")
    ap.add_argument(
        "--half-pixel-pp-fix",
        action="store_true",
        help=(
            "Apply legacy +0.5/max(w,h) principal-point upgrade for seeds that used w/2,h/2. "
            "Do NOT use when cameras.json already follows OpenSfM (w-1)/2 (including "
            "scene_recon.region.odm.camera_seed output)."
        ),
    )
    ap.add_argument("--skip-roll-repair", action="store_true", help="Skip post-reconstruct SO(3) roll-flip & continuity repair guard")
    ap.add_argument(
        "--no-fast-mode",
        action="store_true",
        help="Disable strictly lossless GPU/C++ accelerators and run stock OpenSfM stages",
    )
    # Pillar 1: Internal single-pass camera intrinsics pre-pass
    ap.add_argument(
        "--no-precal-pass",
        action="store_true",
        help="Disable internal 2b5_precal_intrinsics camera pre-calibration pass",
    )
    ap.add_argument(
        "--force-precal-pass",
        action="store_true",
        help="Force 2b5_precal_intrinsics even when total images <= --precal-min-images",
    )
    ap.add_argument(
        "--precal-max-images",
        type=int,
        default=180,
        help="Maximum stratified subset size for 2b5_precal_intrinsics (default: 180)",
    )
    ap.add_argument(
        "--precal-min-images",
        type=int,
        default=220,
        help="Minimum dataset size to auto-run 2b5_precal_intrinsics unless --force-precal-pass (default: 220)",
    )
    # Pillar 2: Tier 1 Rigid 4-DOF Reference-Map Geo-Lock
    ap.add_argument(
        "--reference-ortho-gpkg",
        default="",
        help="Optional reference orthophoto .gpkg (or GeoTIFF) enabling Stage geolock rigid 4-DOF snap",
    )
    ap.add_argument(
        "--reference-dtm-gpkg",
        default="",
        help="Optional reference DTM .gpkg (or GeoTIFF) for 1-DOF vertical dZ snap in Stage geolock",
    )
    # Pillar 3: Calibrated camera artifacts & per-frame GT visual localization
    ap.add_argument(
        "--flight-records",
        nargs="+",
        default=[],
        help="Explicit raw flight directories containing <stream>.mp4 and _derived_v2/gt_<stream>.csv",
    )
    ap.add_argument(
        "--raw-flights-dir",
        default="",
        help="Parent directory containing <flight_slug>/ subdirectories auto-matched against reconstruction shots",
    )
    ap.add_argument(
        "--skip-gt-refinement",
        action="store_true",
        help="In Stage calibrate_outputs, export cameras.refined.json / intrinsicK.refined.csv / refined_extrinsics.csv only",
    )
    ap.add_argument("--baseline-recon", default="", help="Optional baseline opensfm/reconstruction.json for gate comparison")
    ap.add_argument(
        "--docker-image",
        default=DEFAULT_DOCKER_IMAGE,
        help=f"Docker image (default stock {DEFAULT_DOCKER_IMAGE}; 3.6.0-gpu never published)",
    )
    ap.add_argument("--docker-memory", default="110g")
    ap.add_argument("--gps-accuracy-init", type=float, default=3.5)
    ap.add_argument("--gps-sd-stage1", type=float, default=1.5)
    ap.add_argument("--local-bundle-radius", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mvs-threads", type=int, default=14)
    ap.add_argument("--tex-threads", type=int, default=8)
    ap.add_argument("--depthmap-resolution", type=int, default=1280)
    ap.add_argument("--number-views-fuse", type=int, default=3)
    ap.add_argument("--openmvs-filter-th", type=int, default=0, help="OpenMVS --filter-point-cloud threshold (0 = skip -20 canopy-loss filter)")
    ap.add_argument(
        "--pc-filter",
        type=float,
        default=15.0,
        help=(
            "ODM FPCFilter --std threshold (default: 15.0; preserves 98.9-99.98%% of valid "
            "1-6 pts/m^2 ground patches while stripping isolated sub-ceiling floaters and deep "
            "underground spikes, and keeps point_cloud_stats.json spacing populated; 0 disables)"
        ),
    )
    ap.add_argument(
        "--mesh-method",
        choices=("openmvs_graphcut", "poisson"),
        default="openmvs_graphcut",
        help="3D surface meshing backend (default: openmvs_graphcut; legacy: poisson)",
    )
    ap.add_argument(
        "--mesh-target-faces",
        type=int,
        default=4000000,
        help="Target triangle count for OpenMVS Delaunay Graph-Cut ReconstructMesh (default: 4000000)",
    )
    ap.add_argument(
        "--mesh-min-point-distance",
        type=float,
        default=2.8,
        help="OpenMVS ReconstructMesh --min-point-distance (default: 2.8 for 1280px dense)",
    )
    ap.add_argument(
        "--mesh-smooth",
        type=int,
        default=0,
        help="OpenMVS ReconstructMesh --smooth iterations (default: 0; volume-preserving Taubin replaces Laplacian smoothing)",
    )
    ap.add_argument(
        "--mesh-close-holes",
        type=int,
        default=60,
        help="OpenMVS ReconstructMesh / RefineMesh --close-holes max edge loop size (default: 60)",
    )
    ap.add_argument(
        "--mesh-taubin-iters",
        type=int,
        default=2,
        help="Volume-preserving Taubin lambda/mu smoothing iterations before RefineMesh (default: 2)",
    )
    ap.add_argument(
        "--refine-mesh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run GPU OpenMVS RefineMesh after Graph-Cut ReconstructMesh (default: True)",
    )
    ap.add_argument(
        "--refine-mode",
        choices=("l1", "tiled_l0"),
        default="l1",
        help=(
            "RefineMesh mode: monolithic L1 (locked universal default via Phase 3 Psagot & "
            "Kfar Saba A/B: sharper Tenengrad, 2x fewer holes, zero roof tears, 11x faster) "
            "or optional tiled native 1920x1080 L0 (tiled_l0)"
        ),
    )
    ap.add_argument(
        "--refine-scales",
        type=int,
        default=1,
        help="OpenMVS RefineMesh --scales multi-scale iterations (default: 1)",
    )
    ap.add_argument(
        "--refine-regularity-weight",
        type=float,
        default=0.035,
        help="OpenMVS RefineMesh --regularity-weight smoothness vs photo-consistency balance (default: 0.035)",
    )
    ap.add_argument(
        "--trim-outer-skirt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply hole-free full-footprint outer-skirt & underground-plunge trim to 3D mesh (default: True)",
    )
    ap.add_argument(
        "--custom-texrecon-datacost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build GPU Face-ID Z-Buffer + Photometric Consensus .spt datacost (-D) for 3D texrecon (default: True)",
    )
    ap.add_argument(
        "--texrecon-max-angle-deg",
        type=float,
        default=85.0,
        help="Maximum incidence angle (deg) admitted by custom texrecon datacost (default: 85.0)",
    )
    ap.add_argument(
        "--texrecon-cost-scale",
        type=float,
        default=0.90,
        help="Potts MRF unary cost contrast scale for custom texrecon datacost (default: 0.90)",
    )
    ap.add_argument(
        "--texrecon-cost-gamma",
        type=float,
        default=1.10,
        help="Potts MRF unary cost gamma exponent for custom texrecon datacost (default: 1.10)",
    )
    ap.add_argument(
        "--texrecon-min-ratio",
        type=float,
        default=0.50,
        help="Minimum relative GSD quality ratio admitted per face in custom texrecon datacost (default: 0.50)",
    )
    ap.add_argument(
        "--texrecon-min-keep-views",
        type=int,
        default=2,
        help="Minimum top-ranked unmasked views kept per face in custom texrecon datacost (default: 2)",
    )
    ap.add_argument(
        "--texrecon-sharpness-weight",
        type=float,
        default=0.40,
        help="Local Sobel sharpness weight in custom texrecon datacost (default: 0.40)",
    )
    ap.add_argument(
        "--texrecon-angle-power",
        type=float,
        default=1.40,
        help="Cosine incidence angle exponent in custom texrecon datacost (default: 1.40)",
    )
    ap.add_argument(
        "--texturing-skip-global-seam-leveling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --skip_global_seam_leveling to 3D texrecon (default: True)",
    )
    ap.add_argument(
        "--texturing-keep-unseen-faces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep unseen faces in texrecon (prevents interior hole punching in 3D flythroughs)",
    )
    ap.add_argument(
        "--radiometric-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Tier 2A cross-flight linear-light radiometric exposure & white-balance normalization before 3D texturing (default: True)",
    )
    ap.add_argument(
        "--repack-atlases",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Tier 2C lossless 4K UV atlas repacker after 3D texrecon (default: True)",
    )
    ap.add_argument(
        "--atlas-size",
        type=int,
        default=4096,
        help="Target sheet dimension for Tier 2C lossless UV atlas repacking (default: 4096)",
    )
    ap.add_argument("--sub-scene-area", type=int, default=0)
    ap.add_argument("--mesh-octree-depth", type=int, default=12)
    ap.add_argument("--mesh-size", type=int, default=2000000)
    ap.add_argument("--orthophoto-resolution", type=float, default=5.0)
    # Stage 11–13: Unified quality audit, synthetic flight videos, and direct Recon Viewer v2 publish
    ap.add_argument(
        "--skip-mesh-quality",
        action="store_true",
        help="Skip Stage 11 (3D mesh / canopy / texture / GPU flythrough quality audit)",
    )
    ap.add_argument(
        "--skip-synthetic-flights",
        action="store_true",
        help="Skip Stage 12 (GPU synthetic flight & Real-vs-Synthetic comparison videos)",
    )
    ap.add_argument(
        "--synth-gt-csv",
        default="",
        help="Optional explicit GT CSV for Stage 12 synthetic flights (default: auto-pick best refined flight)",
    )
    ap.add_argument(
        "--synth-gt-video",
        default="",
        help="Optional explicit raw drone MP4 for Stage 12 side-by-side comparison",
    )
    ap.add_argument(
        "--synth-duration-s",
        type=float,
        default=30.0,
        help="Duration in seconds for each synthetic flight clip (default: 30.0)",
    )
    ap.add_argument(
        "--review-variant",
        default="odm_v2_main",
        help="Variant key under which to publish in Recon Viewer v2 (default: odm_v2_main)",
    )
    ap.add_argument(
        "--review-label",
        default="",
        help="Optional display label in Recon Viewer v2 dropdown",
    )
    ap.add_argument(
        "--fast-viewer-cache",
        default="/home/ubuntu/recon-viewer-cache",
        help="Derived streaming cache root for Recon Viewer v2 (:8080 / :8000)",
    )
    ap.add_argument(
        "--fast-viewer-tmp",
        default="/opt/dlami/nvme/fast-viewer-tmp",
        help="Scratch NVMe temp directory for Recon Viewer v2 packer",
    )
    ap.add_argument(
        "--skip-publish-viewer",
        action="store_true",
        help="Skip Stage 13 (direct publish to Recon Viewer v2)",
    )
    ap.add_argument("--from-stage", choices=STAGES, default="prep")
    ap.add_argument("--stop-after", choices=STAGES, default="publish_viewer")
    return ap


def main(argv: Sequence[str] | None = None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    workspace = os.path.abspath(args.workspace)
    odm_input = os.path.join(workspace, "odm_input")
    os.makedirs(odm_input, exist_ok=True)

    timings_path = os.path.join(workspace, "stage_timings.json")
    timings = json.load(open(timings_path)) if os.path.exists(timings_path) else {}

    start_idx = STAGES.index(args.from_stage)
    stop_idx = STAGES.index(args.stop_after)

    def should_run(stage: str) -> bool:
        idx = STAGES.index(stage)
        return start_idx <= idx <= stop_idx

    # =========================================================================
    # STAGE 1: PREP (raw inputs + ODM dataset stage + OpenSfM metadata/config)
    # =========================================================================
    if should_run("prep"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 1: PREP ====================", flush=True)
        link_or_copy_images(os.path.abspath(args.images_dir), os.path.join(odm_input, "images"))
        shutil.copy2(os.path.abspath(args.geo_txt), os.path.join(odm_input, "geo.txt"))
        rp = os.path.join(odm_input, "rotation_priors.json")
        if os.path.exists(rp):
            os.remove(rp)
        prepare_lab_cameras(
            os.path.abspath(args.cameras_json),
            workspace,
            odm_input,
            apply_half_pixel_fix=args.half_pixel_pp_fix,
        )

        # Run ODM dataset stage to create images.json, img_list.txt, odm_georeferencing/coords.txt & proj.txt
        docker_run(
            args.docker_image,
            workspace,
            [
                "--project-path", "/datasets",
                "odm_input",
                "--end-with", "dataset",
                "--gps-accuracy", str(args.gps_accuracy_init),
                "--cameras", "/datasets/odm_input/cameras.json",
                "--max-concurrency", str(args.threads),
                "--skip-report",
            ],
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "stage1_prep.log"),
        )

        # Init OpenSfM metadata & verified config.yaml (bundle_use_rotation_prior: false)
        docker_run(
            args.docker_image,
            workspace,
            [
                "-c",
                f"python3 /runner/init_opensfm_metadata.py "
                f"--odm-input /datasets/odm_input "
                f"--vlad-file /datasets/sift_vlad_64.npz "
                f"--gps-accuracy {args.gps_accuracy_init} "
                f"--threads {args.threads} "
                f"--local-bundle-radius {args.local_bundle_radius} "
                f"--overwrite",
            ],
            entrypoint="bash",
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "stage1_prep.log"),
        )
        timings["1_prep"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 2: SPARSE (RootSIFT 1920 -> VLAD64 -> PreCal -> Match -> Tracks -> Reconstruct)
    # =========================================================================
    blas_guard_env = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    fast_mode = not args.no_fast_mode
    if fast_mode and (should_run("sparse") or should_run("selfcal") or should_run("calibrate_outputs")):
        prebuild_cpp_kernels(os.path.join(workspace, ".tmp"))

    if should_run("sparse"):
        print(f"\n[{ts()}] ==================== STAGE 2: SPARSE (fast_mode={fast_mode}) ====================", flush=True)
        osfm_bin = "/code/SuperBuild/install/bin/opensfm/bin/opensfm"
        sparse_log = os.path.join(workspace, "opensfm_sparse.log")

        use_gpu_match = fast_mode and host_gpu_available()
        if fast_mode:
            match_cmd = (
                f"python3 /runner/fast_match_features.py "
                f"--opensfm-dir /datasets/odm_input/opensfm "
                f"--threads {args.threads}"
                + ("" if use_gpu_match else " --cpu-fallback")
            )
            tracks_cmd = (
                f"python3 /runner/fast_create_tracks.py "
                f"--opensfm-dir /datasets/odm_input/opensfm "
                f"--threads {args.threads}"
            )
            recon_cmd = "python3 /runner/fast_reconstruct.py --opensfm-dir /datasets/odm_input/opensfm"
        else:
            match_cmd = f"{osfm_bin} match_features /datasets/odm_input/opensfm"
            tracks_cmd = f"{osfm_bin} create_tracks /datasets/odm_input/opensfm"
            recon_cmd = f"{osfm_bin} reconstruct /datasets/odm_input/opensfm"

        # 2a, 2a5 (post-detect propeller+horizon ROI mask), & 2b: Feature detection + VLAD codebook
        for sub_name, sub_cmd, sub_gpu in (
            ("2a_detect_features", f"{osfm_bin} detect_features /datasets/odm_input/opensfm", False),
            (
                "2a5_filter_features",
                f"python3 /runner/filter_opensfm_features.py "
                f"--opensfm-dir /datasets/odm_input/opensfm --threads {args.threads}",
                False,
            ),
            (
                "2b_build_vlad_codebook",
                "python3 /runner/build_vlad_codebook.py --features-dir /datasets/odm_input/opensfm/features --output /datasets/sift_vlad_64.npz --clusters 64 --seed 42",
                False,
            ),
        ):
            t0 = time.time()
            print(f"\n[{ts()}] --- Sparse sub-stage: {sub_name} ---", flush=True)
            docker_run(
                args.docker_image,
                workspace,
                ["-c", sub_cmd],
                entrypoint="bash",
                gpus=sub_gpu,
                memory=args.docker_memory,
                extra_env=blas_guard_env if fast_mode else None,
                log_path=sparse_log,
            )
            timings[sub_name] = round(time.time() - t0, 2)
            save_timings(workspace, timings)

        # 2b5: Internal zero-re-extraction camera intrinsics pre-pass
        t_precal = time.time()
        run_precal_intrinsics_pass(
            workspace=workspace,
            odm_input=odm_input,
            args=args,
            fast_mode=fast_mode,
            use_gpu_match=use_gpu_match,
            match_cmd=match_cmd,
            tracks_cmd=tracks_cmd,
            recon_cmd=recon_cmd,
            blas_guard_env=blas_guard_env,
        )
        timings["2b5_precal_intrinsics"] = round(time.time() - t_precal, 2)
        save_timings(workspace, timings)

        # 2c -> 2d -> 2e -> (2f) full dataset sparse solve (now with promoted K_precal if accepted)
        post_precal_steps = [
            ("2c_match_features", match_cmd, use_gpu_match),
            ("2d_create_tracks", tracks_cmd, False),
            ("2e_reconstruct", recon_cmd, False),
        ]
        if not args.skip_roll_repair:
            post_precal_steps.append((
                "2f_repair_rolled_shots",
                f"python3 /runner/repair_rolled_shots.py "
                f"--opensfm-dir /datasets/odm_input/opensfm "
                f"--input-recon /datasets/odm_input/opensfm/reconstruction.json "
                f"--gps-sd {args.gps_sd_stage1} "
                f"--threads {args.threads}",
                False,
            ))
        for sub_name, sub_cmd, sub_gpu in post_precal_steps:
            t0 = time.time()
            print(f"\n[{ts()}] --- Sparse sub-stage: {sub_name} ---", flush=True)
            docker_run(
                args.docker_image,
                workspace,
                ["-c", sub_cmd],
                entrypoint="bash",
                gpus=sub_gpu,
                memory=args.docker_memory,
                extra_env=blas_guard_env if fast_mode else None,
                log_path=sparse_log,
            )
            timings[sub_name] = round(time.time() - t0, 2)
            save_timings(workspace, timings)

    # =========================================================================
    # STAGE 3: TWO-STAGE SELF-CALIBRATED BROWN BA + EXPORT GEOCOORDS (UTM SWAP)
    # =========================================================================
    if should_run("selfcal"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 3: SELFCAL FULL BA + GEOCOORDS ====================", flush=True)
        no_fast_cpp_flag = " --no-fast-cpp" if not fast_mode else ""
        docker_run(
            args.docker_image,
            workspace,
            [
                "-c",
                f"python3 /runner/run_selfcal_full_ba.py "
                f"--opensfm-dir /datasets/odm_input/opensfm "
                f"--gps-sd {args.gps_sd_stage1} "
                f"--threads {args.threads} "
                f"--cameras-selfcal-out /datasets/odm_input/cameras.selfcal.json "
                f"--cameras-main-out /datasets/odm_input/cameras.json{no_fast_cpp_flag}",
            ],
            entrypoint="bash",
            memory=args.docker_memory,
            extra_env=blas_guard_env if fast_mode else None,
            log_path=os.path.join(workspace, "selfcal_full_ba.log"),
        )
        # Also copy converged cameras.json to workspace root for quick inspection
        shutil.copy2(os.path.join(odm_input, "cameras.json"), os.path.join(workspace, "cameras.json"))
        timings["3a_selfcal_full_ba"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

        # Export geocoords & perform proper ODM topocentric <-> UTM swap BEFORE undistort!
        t1 = time.time()
        e0, n0, proj4 = load_coords_and_proj(odm_input)
        osfm_bin = "/code/SuperBuild/install/bin/opensfm/bin/opensfm"
        docker_run(
            args.docker_image,
            workspace,
            [
                "-c",
                f'{osfm_bin} export_geocoords --reconstruction --proj "{proj4}" '
                f"--offset-x {e0} --offset-y {n0} /datasets/odm_input/opensfm",
            ],
            entrypoint="bash",
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "export_geocoords.log"),
        )
        osfm_dir = os.path.join(odm_input, "opensfm")
        shutil.copy2(
            os.path.join(osfm_dir, "reconstruction.selfcal.topo.json"),
            os.path.join(osfm_dir, "reconstruction.topocentric.json"),
        )
        shutil.copy2(
            os.path.join(osfm_dir, "reconstruction.geocoords.json"),
            os.path.join(osfm_dir, "reconstruction.json"),
        )
        print(f"[{ts()}] Swapped UTM reconstruction.geocoords.json -> opensfm/reconstruction.json (offset E0={e0}, N0={n0})", flush=True)
        timings["3b_export_geocoords"] = round(time.time() - t1, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 4: STAGE-1 SPARSE GATE CHECK
    # =========================================================================
    if should_run("gate"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 4: SPARSE GATE ====================", flush=True)
        extra_mounts = []
        base_arg = ""
        if args.baseline_recon and os.path.exists(args.baseline_recon):
            extra_mounts.append(f"{os.path.abspath(args.baseline_recon)}:/baseline_recon.json:ro")
            base_arg = "--baseline-recon /baseline_recon.json"
        docker_run(
            args.docker_image,
            workspace,
            [
                "-c",
                f"python3 /runner/check_sparse_gate.py "
                f"--odm-input /datasets/odm_input "
                f"--lab-cameras /datasets/cameras.lab_seed.json "
                f"--out-json /datasets/stage1_sparse_gate.json {base_arg}",
            ],
            entrypoint="bash",
            memory=args.docker_memory,
            extra_mounts=extra_mounts,
            log_path=os.path.join(workspace, "stage1_sparse_gate.log"),
        )
        timings["4_sparse_gate"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 5: TIER 1 RIGID 4-DOF REFERENCE-MAP GEO-LOCK (OPTIONAL)
    # =========================================================================
    if should_run("geolock"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 5: GEOLOCK (4-DOF) ====================", flush=True)
        if args.reference_ortho_gpkg:
            from .geolock_4dof import GeoLockGateError, run_geolock_4dof

            ref_ortho = os.path.abspath(args.reference_ortho_gpkg)
            ref_dtm = os.path.abspath(args.reference_dtm_gpkg) if args.reference_dtm_gpkg else None
            out_json = os.path.join(workspace, "geolock_4dof_report.json")
            out_png = os.path.join(workspace, "geolock_4dof_verification.png")
            try:
                res = run_geolock_4dof(
                    odm_input=odm_input,
                    reference_ortho_gpkg=ref_ortho,
                    images_dir=os.path.join(odm_input, "images"),
                    reference_dtm_gpkg=ref_dtm,
                    out_json=out_json,
                    out_png=out_png,
                    threads=min(args.threads, 8),
                )
                tf = res.transform
                h = res.report["horizontal"]
                ri = res.report["reprojection_invariance"]
                print(
                    f"[{ts()}] Geo-lock PASS: dE={tf.de_m:+.3f}m dN={tf.dn_m:+.3f}m "
                    f"dZ={tf.dz_m:+.3f}m yaw={tf.yaw_deg:+.4f}deg | "
                    f"inliers={h['num_inliers']}/{h['num_matches']} hull={h['hull_coverage_pct']:.1f}% "
                    f"RMSE={h['rmse_before_m']}->{h['rmse_after_m']}m | "
                    f"max_reproj_delta={ri['max_reproj_delta_px']:.2e}px",
                    flush=True,
                )
            except GeoLockGateError as exc:
                print(
                    f"[{ts()}] WARNING: Geo-lock safety gate did not pass ({exc}); "
                    f"preserving raw GPS georeferencing safely.",
                    flush=True,
                )
            timings["4b_geolock_4dof"] = round(time.time() - t0, 2)
            save_timings(workspace, timings)
        else:
            print(f"[{ts()}] Stage geolock skipped (no --reference-ortho-gpkg supplied).", flush=True)

    # =========================================================================
    # STAGE 6: UNDISTORT + EXPORT VISUALSFM + EXPORT OPENMVS
    # =========================================================================
    if should_run("undistort"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 6: UNDISTORT & EXPORTS ====================", flush=True)
        osfm_bin = "/code/SuperBuild/install/bin/opensfm/bin/opensfm"
        # Clean stale undistorted dir if re-running
        undist_dir = os.path.join(odm_input, "opensfm", "undistorted")
        if os.path.exists(undist_dir):
            shutil.rmtree(undist_dir)
        docker_run(
            args.docker_image,
            workspace,
            [
                "-c",
                f"{osfm_bin} undistort /datasets/odm_input/opensfm && "
                f"{osfm_bin} export_visualsfm --points /datasets/odm_input/opensfm && "
                f"{osfm_bin} export_openmvs /datasets/odm_input/opensfm && "
                f"touch /datasets/odm_input/opensfm/updated_config.txt",
            ],
            entrypoint="bash",
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "opensfm_undistort_selfcal.log"),
        )
        timings["5_undistort_export"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 7: OPENMVS DENSE (960px GPU depthmaps + sub-scene fusion + -20 filter)
    # =========================================================================
    if should_run("dense"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 7: OPENMVS DENSE ====================", flush=True)
        with open(os.path.join(odm_input, "cameras.json"), "r") as f:
            cam0 = next(iter(json.load(f).values()))
        max_dim = max(int(cam0["width"]), int(cam0["height"]))
        docker_run(
            args.docker_image,
            workspace,
            [
                "-c",
                f"python3 /runner/run_openmvs_dense.py "
                f"--openmvs-dir /datasets/odm_input/opensfm/undistorted/openmvs "
                f"--max-resolution {max_dim} "
                f"--depthmap-resolution {args.depthmap_resolution} "
                f"--min-resolution 640 "
                f"--sub-scene-area {args.sub_scene_area} "
                f"--threads {args.mvs_threads} "
                f"--number-views-fuse {args.number_views_fuse} "
                f"--filter-th {args.openmvs_filter_th} "
                f"--cuda-device -1 "
                f"--summary-json /datasets/openmvs_dense_summary.json",
            ],
            entrypoint="bash",
            gpus=True,
            memory=args.docker_memory,
            log_path=os.path.join(workspace, "odm_dense_selfcal.log"),
        )
        timings["6_openmvs_dense"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 8: FILTERPOINTS -> 3D MESHING (OPENMVS / POISSON) -> 3D TEXTURING -> 2.5D/GEOREF/ORTHO
    # =========================================================================
    if should_run("mesh_ortho"):
        print(
            f"\n[{ts()}] ==================== STAGE 8: MESHING, TEXTURING & ORTHO "
            f"(mesh_method={args.mesh_method}) ====================",
            flush=True,
        )
        from . import openmvs_mesh

        common_odm_flags = [
            "--project-path", "/datasets",
            "odm_input",
            "--cameras", "/datasets/odm_input/cameras.json",
            "--use-fixed-camera-params",
            "--gps-accuracy", str(args.gps_accuracy_init),
            "--ignore-gsd",
            "--crop", "0.0",
            "--pc-filter", str(args.pc_filter),
            "--pc-quality", "high",
            "--mesh-octree-depth", str(args.mesh_octree_depth),
            "--mesh-size", str(args.mesh_size),
            "--orthophoto-resolution", str(args.orthophoto_resolution),
            *(["--texturing-keep-unseen-faces"] if args.texturing_keep_unseen_faces else []),
            "--skip-report",
        ]

        if args.mesh_method == "openmvs_graphcut":
            # 8a: ODM odm_filterpoints -> odm_meshing with --skip-3dmodel (skip wasted PoissonRecon)
            t0 = time.time()
            docker_run(
                args.docker_image,
                workspace,
                common_odm_flags + [
                    "--skip-3dmodel",
                    "--rerun-from", "odm_filterpoints",
                    "--end-with", "odm_meshing",
                    "--max-concurrency", str(args.mvs_threads),
                ],
                gpus=True,
                memory=args.docker_memory,
                log_path=os.path.join(workspace, "odm_mesh_m20.log"),
            )
            timings["7a1_filter_and_25dmesh"] = round(time.time() - t0, 2)
            save_timings(workspace, timings)

            # 8b: OpenMVS Delaunay Graph-Cut ReconstructMesh -> optional GPU RefineMesh -> optional skirt trim
            t_mvs = time.time()
            openmvs_mesh.build_openmvs_mesh(
                workspace,
                docker_image=args.docker_image,
                docker_memory=args.docker_memory,
                threads=args.mvs_threads,
                depthmap_resolution=args.depthmap_resolution,
                number_views_fuse=args.number_views_fuse,
                target_faces=args.mesh_target_faces,
                min_point_distance=args.mesh_min_point_distance,
                smooth=args.mesh_smooth,
                close_holes=args.mesh_close_holes,
                taubin_iters=args.mesh_taubin_iters,
                refine_mesh=bool(args.refine_mesh),
                refine_mode=args.refine_mode,
                refine_scales=args.refine_scales,
                refine_regularity_weight=args.refine_regularity_weight,
                trim_outer_skirt=bool(args.trim_outer_skirt),
                log_path=os.path.join(workspace, "openmvs_3d_mesh.log"),
                docker_exec=docker_run,
            )
            timings["7a2_openmvs_3d_mesh"] = round(time.time() - t_mvs, 2)
            save_timings(workspace, timings)

            # 8c: 3D texturing (GPU custom datacost -D .spt + stock texrecon + legacy .mtl copy)
            t_tex3d = time.time()
            _run_custom_3d_texturing(
                workspace=workspace,
                odm_input=odm_input,
                args=args,
            )
            timings["7b1_3d_texturing"] = round(time.time() - t_tex3d, 2)
            save_timings(workspace, timings)

        # 8d: ODM 2.5D texturing -> odm_georeferencing (LAZ) -> odm_dem -> 5cm odm_orthophoto
        # Verified in ODM 3.6.1: --skip-3dmodel never touches odm_texturing/odm_textured_model_geo.obj.
        # Symmetrically crop any curved undistortion black borders during 2.5D texturing (preserves exact
        # NVM principal point (W/2, H/2) & focal length while preventing black border bleed in orthophoto).
            t1 = time.time()
            _run_stage8d_with_clean_ortho_views(
                workspace=workspace,
                odm_input=odm_input,
                args=args,
                common_odm_flags=common_odm_flags,
            )
            timings["7b2_25d_georef_ortho"] = round(time.time() - t1, 2)
            save_timings(workspace, timings)
        else:
            # Legacy --mesh-method poisson path (with optional outer-skirt trim & custom datacost)
            t0 = time.time()
            docker_run(
                args.docker_image,
                workspace,
                common_odm_flags + [
                    "--rerun-from", "odm_filterpoints",
                    "--end-with", "odm_meshing",
                    "--max-concurrency", str(args.mvs_threads),
                ],
                gpus=True,
                memory=args.docker_memory,
                log_path=os.path.join(workspace, "odm_mesh_m20.log"),
            )
            if args.trim_outer_skirt:
                mesh_ply = Path(odm_input) / "odm_meshing" / "odm_mesh.ply"
                pc_ply = openmvs_mesh.resolve_trim_point_cloud(odm_input)
                tmp_trimmed = mesh_ply.with_suffix(".trimmed.tmp.ply")
                openmvs_mesh.trim_mesh_outer_skirt(mesh_ply, pc_ply, tmp_trimmed)
                os.replace(tmp_trimmed, mesh_ply)
            timings["7a_filter_and_mesh"] = round(time.time() - t0, 2)
            save_timings(workspace, timings)

            if args.custom_texrecon_datacost:
                t_tex3d = time.time()
                _run_custom_3d_texturing(
                    workspace=workspace,
                    odm_input=odm_input,
                    args=args,
                )
                timings["7b1_3d_texturing"] = round(time.time() - t_tex3d, 2)
                save_timings(workspace, timings)

                t1 = time.time()
                docker_run(
                    args.docker_image,
                    workspace,
                    common_odm_flags + [
                        "--skip-3dmodel",
                        "--rerun-from", "mvs_texturing",
                        "--max-concurrency", str(args.tex_threads),
                    ],
                    gpus=True,
                    memory=args.docker_memory,
                    log_path=os.path.join(workspace, "odm_tex_ortho_m20.log"),
                )
                timings["7b2_25d_georef_ortho"] = round(time.time() - t1, 2)
                save_timings(workspace, timings)
            else:
                t1 = time.time()
                poisson_tex_flags = list(common_odm_flags)
                if args.texturing_skip_global_seam_leveling:
                    poisson_tex_flags.append("--texturing-skip-global-seam-leveling")
                docker_run(
                    args.docker_image,
                    workspace,
                    poisson_tex_flags + [
                        "--rerun-from", "mvs_texturing",
                        "--max-concurrency", str(args.tex_threads),
                    ],
                    gpus=True,
                    memory=args.docker_memory,
                    log_path=os.path.join(workspace, "odm_tex_ortho_m20.log"),
                )
                timings["7b_tex_georef_ortho"] = round(time.time() - t1, 2)
                save_timings(workspace, timings)

    # =========================================================================
    # STAGE 9: CALIBRATED CAMERA ARTIFACTS & PER-FRAME GT VISUAL LOCALIZATION
    # =========================================================================
    if should_run("calibrate_outputs"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 9: CALIBRATE OUTPUTS ====================", flush=True)
        from . import pose_io, refine_gt_poses

        cal_dir = os.path.join(workspace, "calibrated_camera")
        os.makedirs(cal_dir, exist_ok=True)

        recon_path = os.path.join(odm_input, "opensfm", "reconstruction.json")
        with open(recon_path, "r", encoding="utf-8") as fh:
            recons = json.load(fh)
        rec0 = recons[0]

        lab_seed_path = os.path.join(workspace, "cameras.lab_seed.json")
        geolock_rep_path = os.path.join(workspace, "geolock_4dof_report.json")
        precal_rep_path = os.path.join(workspace, "precal_intrinsics_report.json")

        per_flight_loc: dict[str, Any] = {}
        boresight_summary: dict[str, Any] = {}

        if not args.skip_gt_refinement:
            matched_flights = discover_flight_records(
                rec0,
                flight_records=args.flight_records,
                raw_flights_dir=args.raw_flights_dir,
            )
            if matched_flights:
                use_gpu_loc = host_gpu_available()
                print(
                    f"[{ts()}] Discovered {len(matched_flights)} flight record(s) for per-frame GT localization "
                    f"(use_gpu={use_gpu_loc}): "
                    + ", ".join(f"{r['flight_slug'] or r['stream']}:{r['stream']}" for r in matched_flights),
                    flush=True,
                )
                # Hoist once-per-site tracks.csv parse + 3D spatial index (was reloaded per flight).
                site_tracks = None
                site_spatial = None
                tracks_path = os.path.join(odm_input, "opensfm", "tracks.csv")
                if os.path.isfile(tracks_path):
                    t_trk = time.time()
                    all_shots = set(rec0.get("shots", {}).keys())
                    cam_map0 = rec0.get("cameras") or {}
                    if cam_map0:
                        cam0 = pose_io.clean_brown_camera_entry(next(iter(cam_map0.values())))
                        site_tracks = refine_gt_poses.load_keyframe_tracks_csv(
                            Path(tracks_path), all_shots, rec0.get("points") or {}, cam0
                        )
                        print(
                            f"[{ts()}] Hoisted site tracks.csv ({len(site_tracks)} shots) in "
                            f"{time.time() - t_trk:.1f}s",
                            flush=True,
                        )
                pts_dict = rec0.get("points") or {}
                if pts_dict:
                    import numpy as np

                    pts_3d = np.asarray(
                        [pt["coordinates"] for pt in pts_dict.values()], dtype=np.float64
                    ).reshape(-1, 3)
                    site_spatial = refine_gt_poses.SpatialPointIndex(pts_3d, cell_size_m=20.0)
                for rec_info in matched_flights:
                    key = rec_info["flight_slug"] or rec_info["stream"]
                    print(
                        f"[{ts()}]   Localizing {key} ({rec_info['stream']}, "
                        f"{rec_info['keyframe_count']} keyframes)...",
                        flush=True,
                    )
                    f_rep = refine_gt_poses.refine_flight_gt_csv(
                        odm_input=odm_input,
                        gt_csv=rec_info["gt_csv"],
                        video_path=rec_info["video_path"],
                        out_dir=cal_dir,
                        stream_name=rec_info["stream"],
                        flight_slug=rec_info["flight_slug"] or None,
                        workers=min(args.threads, 12),
                        use_gpu=use_gpu_loc,
                        reconstruction=rec0,
                        preloaded_kf_tracks=site_tracks,
                        shared_spatial_index=site_spatial,
                    )
                    per_flight_loc[key] = f_rep
                    boresight_summary[key] = f_rep.get("boresight", {})
                    print(
                        f"[{ts()}]   Localized {key}: {f_rep['total_rows']} rows, "
                        f"airborne visual lock {f_rep['airborne_visual_localization_pct']:.2f}% "
                        f"({f_rep['airborne_visual_localized_frames']}/{f_rep['airborne_span_frames']}), "
                        f"med reproj={f_rep['reprojection_px']['median_of_frame_medians']} px, "
                        f"wall={f_rep['timings_s']['total_s']:.2f}s",
                        flush=True,
                    )
            else:
                print(
                    f"[{ts()}] No matching raw flight records provided/found; exporting refined camera artifacts only.",
                    flush=True,
                )
        else:
            print(f"[{ts()}] Skipping per-frame GT video localization (--skip-gt-refinement).", flush=True)

        cal_report = pose_io.export_calibrated_camera_artifacts(
            odm_input=odm_input,
            out_dir=cal_dir,
            lab_seed_cameras=lab_seed_path if os.path.isfile(lab_seed_path) else None,
            geolock_report=geolock_rep_path if os.path.isfile(geolock_rep_path) else None,
            reconstruction=rec0,
            boresight_summary=boresight_summary or None,
            per_flight_localization=per_flight_loc or None,
        )

        # Merge precal_intrinsics_report.json into camera_calibration_report.json when present
        if os.path.isfile(precal_rep_path):
            with open(precal_rep_path, "r", encoding="utf-8") as fh:
                cal_report["precal_intrinsics"] = json.load(fh)
            cal_rep_out = cal_report["artifacts"]["camera_calibration_report_json"]
            with open(cal_rep_out, "w", encoding="utf-8") as fh:
                json.dump(cal_report, fh, indent=2)
                fh.write("\n")

        print(
            f"[{ts()}] Exported calibrated camera artifacts ({cal_report['keyframe_count']} keyframes, "
            f"fx={cal_report['intrinsics_refined_px']['fx']:.2f}px, "
            f"fy={cal_report['intrinsics_refined_px']['fy']:.2f}px) -> {cal_dir}",
            flush=True,
        )
        timings["7c_calibrate_outputs"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 10: PROVENANCE & BENCHMARK SUMMARY
    # =========================================================================
    if should_run("provenance"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 10: PROVENANCE ====================", flush=True)
        e0, n0, proj4 = load_coords_and_proj(odm_input)
        mesh_path = os.path.join(odm_input, "odm_texturing", "odm_textured_model_geo.obj")
        ortho_path = os.path.join(odm_input, "odm_orthophoto", "odm_orthophoto.tif")
        laz_path = os.path.join(odm_input, "odm_georeferencing", "odm_georeferenced_model.laz")

        dense_summary = {}
        dense_sum_path = os.path.join(workspace, "openmvs_dense_summary.json")
        if os.path.exists(dense_sum_path):
            dense_summary = json.load(open(dense_sum_path))

        selfcal_summary = {}
        sc_path = os.path.join(odm_input, "opensfm", "selfcal_ba_summary.json")
        if os.path.exists(sc_path):
            selfcal_summary = json.load(open(sc_path))

        # Pillar 1 summary
        precal_prov: dict[str, Any] = {"status": "not_run"}
        precal_rep_path = os.path.join(workspace, "precal_intrinsics_report.json")
        if os.path.isfile(precal_rep_path):
            pr = json.load(open(precal_rep_path))
            precal_prov = {
                "status": pr.get("status"),
                "promoted": bool(pr.get("promoted", False)),
                "deltas": pr.get("deltas"),
                "subset_diagnostics": pr.get("subset_diagnostics"),
                "report_json": precal_rep_path,
            }

        # Pillar 2 summary
        geolock_prov: dict[str, Any] = {"status": "skipped"}
        aligned_to = "gps_utm_wgs84_36n"
        geolock_rep_path = os.path.join(workspace, "geolock_4dof_report.json")
        if os.path.isfile(geolock_rep_path):
            gr = json.load(open(geolock_rep_path))
            passed = bool(gr.get("gates", {}).get("passed", False))
            if passed:
                aligned_to = "reference_ortho_4dof_geolock"
            geolock_prov = {
                "status": "passed" if passed else "failed",
                "passed": passed,
                "transform": gr.get("transform"),
                "horizontal": {
                    "num_inliers": gr.get("horizontal", {}).get("num_inliers"),
                    "hull_coverage_pct": gr.get("horizontal", {}).get("hull_coverage_pct"),
                    "rmse_before_m": gr.get("horizontal", {}).get("rmse_before_m"),
                    "rmse_after_m": gr.get("horizontal", {}).get("rmse_after_m"),
                },
                "vertical_dtm_dz_m": gr.get("vertical_dtm", {}).get("dz_m") if gr.get("vertical_dtm") else 0.0,
                "max_reproj_delta_px": gr.get("reprojection_invariance", {}).get("max_reproj_delta_px"),
                "report_json": geolock_rep_path,
                "verification_png": os.path.join(workspace, "geolock_4dof_verification.png"),
            }

        # Pillar 3 summary
        cal_prov: dict[str, Any] = {"status": "not_run"}
        cal_rep_path = os.path.join(workspace, "calibrated_camera", "camera_calibration_report.json")
        if os.path.isfile(cal_rep_path):
            cr = json.load(open(cal_rep_path))
            pf_summary = {}
            for fl_k, fl_v in (cr.get("per_flight_localization") or {}).items():
                pf_summary[fl_k] = {
                    "stream": fl_v.get("stream"),
                    "total_rows": fl_v.get("total_rows"),
                    "airborne_visual_localization_pct": fl_v.get("airborne_visual_localization_pct"),
                    "reproj_med_px": (fl_v.get("reprojection_px") or {}).get("median_of_frame_medians"),
                    "refined_csv": (fl_v.get("artifacts") or {}).get("refined_csv"),
                }
            cal_prov = {
                "status": "completed",
                "keyframe_count": cr.get("keyframe_count"),
                "intrinsics_refined_px": cr.get("intrinsics_refined_px"),
                "per_flight_localization": pf_summary,
                "artifacts": cr.get("artifacts"),
            }

        cam_conv = selfcal_summary.get("converged_camera", {})
        w = int(cam_conv.get("width", 1920))
        h = int(cam_conv.get("height", 1080))
        scale = max(w, h)
        note = ""
        if cam_conv:
            fx = cam_conv["focal_x"] * scale
            fy = cam_conv["focal_y"] * scale
            cx = cam_conv["c_x"] * scale + (w - 1.0) * 0.5
            cy = cam_conv["c_y"] * scale + (h - 1.0) * 0.5
            note = (
                f"From-scratch region-odm-v2 self-calibrated Brown K "
                f"(fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}, "
                f"k1={cam_conv['k1']:.5f}, k2={cam_conv['k2']:.5f}, k3={cam_conv['k3']:.5f}, "
                f"p1={cam_conv['p1']:.5f}, p2={cam_conv['p2']:.5f})."
            )

        mesh_tag = (
            f"openmvs-gc{args.mesh_target_faces // 1000}k"
            + (f"-ref{'L0tiled' if args.refine_mode == 'tiled_l0' else 'L1'}" if args.refine_mesh else "")
            if args.mesh_method == "openmvs_graphcut"
            else f"poisson-d{args.mesh_octree_depth}"
        )
        openmvs_mesh_sum: dict[str, Any] = {}
        omvs_sum_path = os.path.join(workspace, "openmvs_mesh_summary.json")
        if os.path.isfile(omvs_sum_path):
            openmvs_mesh_sum = json.load(open(omvs_sum_path))
        datacost_sum: dict[str, Any] = {}
        dc_sum_path = os.path.join(odm_input, "odm_texturing", "custom_datacost.stats.json")
        if os.path.isfile(dc_sum_path):
            datacost_sum = json.load(open(dc_sum_path))
        radnorm_sum: dict[str, Any] = {}
        rn_sum_path = os.path.join(workspace, "radiometric_norm_summary.json")
        if os.path.isfile(rn_sum_path):
            radnorm_sum = json.load(open(rn_sum_path))
        repack_sum: dict[str, Any] = {}
        rp_sum_path = os.path.join(workspace, "atlas_repack_summary.json")
        if os.path.isfile(rp_sum_path):
            repack_sum = json.load(open(rp_sum_path))

        provenance = {
            "site": args.site,
            "source_run": workspace,
            "primary_pass": "repaired_odm_selfcal_brown_sift_vlad",
            "aligned_to": aligned_to,
            "dense_input_points": int(dense_summary.get("filtered_vertices", 0)),
            "mesh_sha256": sha256_file(mesh_path) if os.path.exists(mesh_path) else "",
            "ortho_sha256": sha256_file(ortho_path) if os.path.exists(ortho_path) else "",
            "laz_sha256": sha256_file(laz_path) if os.path.exists(laz_path) else "",
            "cloud_role": (
                f"odm-repaired-openmvs-{args.depthmap_resolution}-nvf{args.number_views_fuse}"
                f"-f{args.openmvs_filter_th}-fpc{args.pc_filter:g}"
                f"-{mesh_tag}"
                + ("-skirttrim" if args.trim_outer_skirt else "")
                + ("-radnorm" if args.radiometric_norm else "")
                + ("-datacostv3" if args.custom_texrecon_datacost else "")
                + ("-nogsl" if args.texturing_skip_global_seam_leveling else "")
                + ("-keepunseen" if args.texturing_keep_unseen_faces else "")
                + (f"-repack{args.atlas_size}" if args.repack_atlases else "")
            ),
            "fast_mode": fast_mode,
            "mesh_to_global_utm_translation": [e0, n0, 0.0],
            "dense_mesh_recipe": {
                "depthmap_resolution": args.depthmap_resolution,
                "number_views_fuse": args.number_views_fuse,
                "openmvs_filter_th": args.openmvs_filter_th,
                "pc_filter": args.pc_filter,
                "mesh_method": args.mesh_method,
                "mesh_target_faces": args.mesh_target_faces,
                "mesh_min_point_distance": args.mesh_min_point_distance,
                "mesh_smooth": args.mesh_smooth,
                "mesh_close_holes": args.mesh_close_holes,
                "mesh_taubin_iters": args.mesh_taubin_iters,
                "refine_mesh": bool(args.refine_mesh),
                "refine_mode": args.refine_mode,
                "refine_scales": args.refine_scales,
                "refine_regularity_weight": float(args.refine_regularity_weight),
                "trim_outer_skirt": bool(args.trim_outer_skirt),
                "mesh_octree_depth": args.mesh_octree_depth,
                "mesh_size": args.mesh_size,
                "radiometric_norm": bool(args.radiometric_norm),
                "custom_texrecon_datacost": bool(args.custom_texrecon_datacost),
                "texrecon_max_angle_deg": float(args.texrecon_max_angle_deg),
                "texrecon_cost_scale": float(args.texrecon_cost_scale),
                "texrecon_cost_gamma": float(args.texrecon_cost_gamma),
                "texrecon_min_ratio": float(args.texrecon_min_ratio),
                "texrecon_min_keep_views": int(args.texrecon_min_keep_views),
                "texrecon_sharpness_weight": float(args.texrecon_sharpness_weight),
                "texrecon_angle_power": float(args.texrecon_angle_power),
                "texturing_skip_global_seam_leveling": bool(args.texturing_skip_global_seam_leveling),
                "texturing_keep_unseen_faces": bool(args.texturing_keep_unseen_faces),
                "repack_atlases": bool(args.repack_atlases),
                "atlas_size": int(args.atlas_size),
            },
            "camera_calibration": {
                "note": note,
                "bundle_use_rotation_prior": False,
                "gps_sd_stage1_m": selfcal_summary.get("gps_sd_stage1_m", args.gps_sd_stage1),
                "gps_sd_stage2_m": selfcal_summary.get("gps_sd_stage2_m", None),
                "depth_cap_px": args.depthmap_resolution,
            },
            "precal_intrinsics": precal_prov,
            "geolock_4dof": geolock_prov,
            "calibrated_camera": cal_prov,
        }
        if openmvs_mesh_sum:
            provenance["openmvs_mesh_summary"] = openmvs_mesh_sum
        if datacost_sum:
            provenance["texrecon_datacost_summary"] = datacost_sum
        if radnorm_sum:
            provenance["radiometric_norm_summary"] = radnorm_sum
        if repack_sum:
            provenance["atlas_repack_summary"] = repack_sum
        prov_path = os.path.join(odm_input, "provenance.json")
        with open(prov_path, "w") as f:
            json.dump(provenance, f, indent=2)
        print(f"[{ts()}] Wrote {prov_path}", flush=True)

        timings["8_provenance"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)
        write_consolidated_benchmark(workspace, odm_input, timings, args.threads)

    # =========================================================================
    # STAGE 11: 3D MESH, CANOPY, TEXTURE & GPU FLYTHROUGH QUALITY AUDIT
    # =========================================================================
    if should_run("quality") and not args.skip_mesh_quality:
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 11: QUALITY AUDIT ====================", flush=True)
        from . import mesh_quality, viewer_publish

        mq_out = Path(workspace) / "mesh_quality"
        dtm_p = Path(args.reference_dtm_gpkg) if args.reference_dtm_gpkg and os.path.isfile(args.reference_dtm_gpkg) else None
        mq_report = mesh_quality.evaluate_workspace(
            Path(workspace), dtm_gpkg=dtm_p, out_dir=mq_out, save_maps=True
        )
        if host_gpu_available() and viewer_publish.docker_image_exists(viewer_publish.DEFAULT_RENDER_IMAGE):
            from .flythrough_quality import run_flythrough_probe

            ft_report = run_flythrough_probe(Path(workspace), out_dir=mq_out)
            mq_report["flythrough"] = ft_report
            mq_report["unified_regression_gates"] = mesh_quality.evaluate_unified_regression_gates(
                mq_report, workspace=Path(workspace)
            )
        (mq_out / "mesh_quality_report.json").write_text(json.dumps(mq_report, indent=2) + "\n", encoding="utf-8")
        (mq_out / "mesh_quality_report.md").write_text(mesh_quality.format_markdown_report(mq_report), encoding="utf-8")
        print(f"[{ts()}] Wrote 3D mesh & flythrough quality report -> {mq_out}", flush=True)
        timings["9_quality"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 12: GPU SYNTHETIC FLIGHTS & REAL-VS-SYNTHETIC COMPARISON VIDEOS
    # =========================================================================
    if should_run("synthetic_flights") and not args.skip_synthetic_flights:
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 12: SYNTHETIC FLIGHTS ====================", flush=True)
        from . import viewer_publish

        sf_res = viewer_publish.render_workspace_synthetic_flights(
            Path(workspace),
            args.site,
            gt_csv=args.synth_gt_csv or None,
            gt_video=args.synth_gt_video or None,
            duration_s=args.synth_duration_s,
        )
        print(f"[{ts()}] Synthetic flights result: {json.dumps(sf_res)}", flush=True)
        timings["10_synthetic_flights"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

    # =========================================================================
    # STAGE 13: DIRECT PUBLISH TO RECON VIEWER V2
    # =========================================================================
    if should_run("publish_viewer") and not args.skip_publish_viewer:
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 13: PUBLISH VIEWER (Recon Viewer v2) ====================", flush=True)
        from . import viewer_publish

        ref_ortho = (
            Path(os.path.abspath(args.reference_ortho_gpkg))
            if args.reference_ortho_gpkg
            else None
        )
        pub_res = viewer_publish.publish_workspace(
            Path(workspace),
            args.site,
            fast_viewer_cache=args.fast_viewer_cache,
            fast_viewer_tmp=args.fast_viewer_tmp,
            variant=args.review_variant,
            label=args.review_label,
            publish_videos=True,
            reference_ortho_gpkg=ref_ortho,
            threads=args.threads,
        )
        print(f"[{ts()}] Viewer publish result: {json.dumps(pub_res)}", flush=True)
        if pub_res.get("viewer_url"):
            print(f"[{ts()}] View directly at: {pub_res['viewer_url']}", flush=True)
        timings["11_publish_viewer"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)
        write_consolidated_benchmark(workspace, odm_input, timings, args.threads)


if __name__ == "__main__":
    main()
