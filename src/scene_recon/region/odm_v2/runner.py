#!/usr/bin/env python3
"""
Reusable, site-agnostic From-Scratch Repaired ODM/OpenSfM v2 Pipeline Runner (`region-odm-v2`).

Designed so Eitan, Bislah, and Ashkelon run the EXACT SAME mathematically verified recipe
(proven on Dvira) with zero code duplication or site-specific hacks.

Stages (individually resumable via --from-stage / --stop-after):
  1. prep        : Hardlink (or copy across filesystems) raw images, copy geo.txt, seed cameras.json
                   in OpenSfM ``(w-1)/2`` principal-point convention (optional legacy
                   ``+0.5/max(w,h)`` upgrade via ``--half-pixel-pp-fix``), strip any
                   rotation_priors.json, run ODM `dataset` stage (dop=3.5m), and init
                   OpenSfM metadata + config.yaml (`bundle_use_rotation_prior: false`).
  2. sparse      : `detect_features` (1920px RootSIFT, 8000 min frames, sift_peak_threshold=0.066) ->
                   deterministic 64-center float32 VLAD codebook -> `match_features` (FLANN + GPS64 +
                   Order10 + VLAD64@350m) -> `create_tracks` -> incremental `reconstruct`
                   (`optimize_camera_parameters: false`, `local_bundle_radius: 3`).
  3. selfcal     : Two-stage full-graph Self-Calibrated Brown BA (Stage 1: 80k tracks ITERATIVE_SCHUR,
                   gps_sd=1.5m; Stage 2: re-triangulate all tracks + full-graph SPARSE_SCHUR matched
                   weight + final <3.0px & >=1.0deg filter) + `export_geocoords` + proper ODM
                   topocentric <-> UTM swap.
  4. gate        : Stage-1 Sparse Gate verification JSON (`stage1_sparse_gate.json`).
  5. undistort   : `opensfm undistort` (1920px TIF) + `export_visualsfm --points` + `export_openmvs`.
  6. dense       : OpenMVS GPU 960px depthmaps + `--sub-scene-area 120000` split + per-tile fusion &
                   `-20` visibility filter + raw & filtered PLY merge.
  7. mesh_ortho  : ODM `--rerun-from odm_filterpoints --end-with odm_meshing` (12 threads) followed by
                   ODM `--rerun-from mvs_texturing` (6 threads, 54g RAM limit) for 3D + 2.5D textured
                   meshes, georeferenced LAZ, and 5 cm GeoTIFF orthophoto.
  8. provenance  : Write `odm_input/provenance.json` and consolidated `benchmark.txt`.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

from . import DEFAULT_DOCKER_IMAGE, STAGES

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
    (mounted as `/datasets/.tmp` = `TMPDIR` inside the container) lets the container load
    both native kernels directly without modifying the stock Docker image.
    """
    from . import fast_create_tracks, fast_triangulate

    os.makedirs(tmp_dir, exist_ok=True)
    built = {}
    for name, mod in (
        ("fast_triangulate", fast_triangulate),
        ("fast_create_tracks", fast_create_tracks),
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
    entrypoint: str = None,
    gpus: bool = False,
    memory: str = "54g",
    extra_mounts: list = None,
    extra_env: dict = None,
    log_path: str = None,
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


def main():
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
    ap.add_argument("--baseline-recon", default="", help="Optional baseline opensfm/reconstruction.json for gate comparison")
    ap.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE,
                    help=f"Docker image (default stock {DEFAULT_DOCKER_IMAGE}; 3.6.0-gpu never published)")
    ap.add_argument("--docker-memory", default="54g")
    ap.add_argument("--gps-accuracy-init", type=float, default=3.5)
    ap.add_argument("--gps-sd-stage1", type=float, default=1.5)
    ap.add_argument("--local-bundle-radius", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mvs-threads", type=int, default=12)
    ap.add_argument("--tex-threads", type=int, default=6)
    ap.add_argument("--depthmap-resolution", type=int, default=960)
    ap.add_argument("--sub-scene-area", type=int, default=120000)
    ap.add_argument("--mesh-octree-depth", type=int, default=12)
    ap.add_argument("--mesh-size", type=int, default=2000000)
    ap.add_argument("--orthophoto-resolution", type=float, default=5.0)
    ap.add_argument("--from-stage", choices=STAGES, default="prep")
    ap.add_argument("--stop-after", choices=STAGES, default="provenance")
    args = ap.parse_args()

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
    # STAGE 2: SPARSE (RootSIFT 1920 -> VLAD64 -> Match -> Tracks -> Reconstruct)
    # =========================================================================
    blas_guard_env = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    fast_mode = not args.no_fast_mode
    if fast_mode and (should_run("sparse") or should_run("selfcal")):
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

        sparse_steps = [
            ("2a_detect_features", f"{osfm_bin} detect_features /datasets/odm_input/opensfm", False),
            ("2b_build_vlad_codebook", "python3 /runner/build_vlad_codebook.py --features-dir /datasets/odm_input/opensfm/features --output /datasets/sift_vlad_64.npz --clusters 64 --seed 42", False),
            ("2c_match_features", match_cmd, use_gpu_match),
            ("2d_create_tracks", tracks_cmd, False),
            ("2e_reconstruct", recon_cmd, False),
        ]
        if not args.skip_roll_repair:
            sparse_steps.append((
                "2f_repair_rolled_shots",
                f"python3 /runner/repair_rolled_shots.py "
                f"--opensfm-dir /datasets/odm_input/opensfm "
                f"--input-recon /datasets/odm_input/opensfm/reconstruction.json "
                f"--gps-sd {args.gps_sd_stage1} "
                f"--threads {args.threads}",
                False,
            ))
        for sub_name, sub_cmd, sub_gpu in sparse_steps:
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
    # STAGE 5: UNDISTORT + EXPORT VISUALSFM + EXPORT OPENMVS
    # =========================================================================
    if should_run("undistort"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 5: UNDISTORT & EXPORTS ====================", flush=True)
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
    # STAGE 6: OPENMVS DENSE (960px GPU depthmaps + sub-scene fusion + -20 filter)
    # =========================================================================
    if should_run("dense"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 6: OPENMVS DENSE ====================", flush=True)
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
                f"--filter-th -20 "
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
    # STAGE 7: ODM FILTERPOINTS -> MESHING (12T) -> TEXTURING/GEOREF/ORTHO (6T)
    # =========================================================================
    if should_run("mesh_ortho"):
        print(f"\n[{ts()}] ==================== STAGE 7: MESHING, TEXTURING & ORTHO ====================", flush=True)
        common_odm_flags = [
            "--project-path", "/datasets",
            "odm_input",
            "--cameras", "/datasets/odm_input/cameras.json",
            "--use-fixed-camera-params",
            "--gps-accuracy", str(args.gps_accuracy_init),
            "--ignore-gsd",
            "--crop", "0.0",
            "--pc-filter", "5.0",
            "--pc-quality", "high",
            "--mesh-octree-depth", str(args.mesh_octree_depth),
            "--mesh-size", str(args.mesh_size),
            "--orthophoto-resolution", str(args.orthophoto_resolution),
            "--skip-report",
        ]

        # 7a: odm_filterpoints -> odm_meshing at 12 threads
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
        timings["7a_filter_and_mesh"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)

        # 7b: mvs_texturing -> odm_georeferencing -> odm_dem -> odm_orthophoto at 6 threads (OOM-safe on 60 GiB RAM)
        t1 = time.time()
        docker_run(
            args.docker_image,
            workspace,
            common_odm_flags + [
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
    # STAGE 8: PROVENANCE & BENCHMARK SUMMARY
    # =========================================================================
    if should_run("provenance"):
        t0 = time.time()
        print(f"\n[{ts()}] ==================== STAGE 8: PROVENANCE ====================", flush=True)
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

        provenance = {
            "site": args.site,
            "source_run": workspace,
            "primary_pass": "repaired_odm_selfcal_brown_sift_vlad",
            "aligned_to": "gps_utm_wgs84_36n",
            "dense_input_points": int(dense_summary.get("filtered_vertices", 0)),
            "mesh_sha256": sha256_file(mesh_path) if os.path.exists(mesh_path) else "",
            "ortho_sha256": sha256_file(ortho_path) if os.path.exists(ortho_path) else "",
            "laz_sha256": sha256_file(laz_path) if os.path.exists(laz_path) else "",
            "cloud_role": "odm-repaired-openmvs-960-m20-filtered",
            "fast_mode": fast_mode,
            "mesh_to_global_utm_translation": [e0, n0, 0.0],
            "camera_calibration": {
                "note": note,
                "bundle_use_rotation_prior": False,
                "gps_sd_stage1_m": selfcal_summary.get("gps_sd_stage1_m", args.gps_sd_stage1),
                "gps_sd_stage2_m": selfcal_summary.get("gps_sd_stage2_m", None),
                "depth_cap_px": args.depthmap_resolution,
            },
        }
        prov_path = os.path.join(odm_input, "provenance.json")
        with open(prov_path, "w") as f:
            json.dump(provenance, f, indent=2)
        print(f"[{ts()}] Wrote {prov_path}", flush=True)

        timings["8_provenance"] = round(time.time() - t0, 2)
        save_timings(workspace, timings)
        write_consolidated_benchmark(workspace, odm_input, timings, args.threads)


if __name__ == "__main__":
    main()
