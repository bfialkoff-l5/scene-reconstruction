#!/usr/bin/env python3
"""
Reusable, site-agnostic OpenMVS Dense Reconstruction (region-odm-v2 recipe):
  Step 1: GPU depth-maps (960 px cap, fusion-mode 1)
  Step 2: Spatial sub-scene split (--sub-scene-area 120000)
  Step 3: Per-tile depthmap fusion (subscene-config.ini) + -20 visibility filter
  Step 4: Fast binary PLY merge into scene_dense.ply (raw) and
          scene_dense_dense_filtered.ply (filtered) with vertex retention stats.

Runs inside `opendronemap/odm:3.6.1-gpu` with `--gpus all`.
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import time

from opendm import context
from opendm.point_cloud import fast_merge_ply, ply_info


def ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_cmd(cmd: list):
    print(f"[{ts()}] RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openmvs-dir", default="/datasets/odm_input/opensfm/undistorted/openmvs")
    ap.add_argument("--max-resolution", type=int, default=1920)
    ap.add_argument("--depthmap-resolution", type=int, default=960)
    ap.add_argument("--min-resolution", type=int, default=640)
    ap.add_argument("--sub-scene-area", type=int, default=120000)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--number-views-fuse", type=int, default=3)
    ap.add_argument("--filter-th", type=int, default=0, help="OpenMVS --filter-point-cloud threshold (0 = skip per-tile visibility filter)")
    ap.add_argument("--cuda-device", type=int, default=-1, help="-1 = best GPU, -2 = CPU")
    ap.add_argument("--summary-json", default="/datasets/openmvs_dense_summary.json")
    args = ap.parse_args()

    t0 = time.time()
    mvs_dir = os.path.abspath(args.openmvs_dir)
    scene_mvs = os.path.join(mvs_dir, "scene.mvs")
    if not os.path.exists(scene_mvs):
        raise FileNotFoundError(f"Missing {scene_mvs}; run opensfm export_openmvs first.")

    depthmaps_dir = os.path.join(mvs_dir, "depthmaps")
    os.makedirs(depthmaps_dir, exist_ok=True)

    densify_bin = context.omvs_densify_path
    if args.depthmap_resolution >= args.max_resolution:
        res_level = 0
        eff_max_res = args.max_resolution
    else:
        ratio = float(args.max_resolution) / float(args.depthmap_resolution)
        log2_r = math.log2(ratio)
        if abs(log2_r - round(log2_r)) < 0.05:
            res_level = int(round(log2_r))
            eff_max_res = args.max_resolution
        else:
            res_level = 0
            eff_max_res = args.depthmap_resolution

    # Step 1: GPU depth-maps (fusion-mode 1 = estimate + save depthmaps only)
    t_dmaps0 = time.time()
    print(f"[{ts()}] Step 1: GPU depth-maps (eff_max_res={eff_max_res}, res_level={res_level} -> ~{args.depthmap_resolution}px, fusion-mode 1)", flush=True)
    run_cmd([
        densify_bin,
        scene_mvs,
        "--resolution-level", str(res_level),
        "--max-resolution", str(eff_max_res),
        "--min-resolution", str(args.min_resolution),
        "--max-threads", str(args.threads),
        "--number-views-fuse", str(args.number_views_fuse),
        "--sub-resolution-levels", "2",
        "--archive-type", "3",
        "-w", depthmaps_dir,
        "-v", "0",
        "--fusion-mode", "1",
        "--cuda-device", str(args.cuda_device),
    ])
    dmap_files = glob.glob(os.path.join(depthmaps_dir, "*.dmap"))
    t_dmaps = time.time() - t_dmaps0
    print(f"[{ts()}] Depthmaps generated: {len(dmap_files)} in {t_dmaps:.1f}s", flush=True)

    # Step 2: Spatial sub-scene split
    t_split0 = time.time()
    # Clean stale sub-scenes if re-running
    for old in glob.glob(os.path.join(mvs_dir, "scene_[0-9][0-9][0-9][0-9]*")):
        os.remove(old)

    print(f"[{ts()}] Step 2: Sub-scene split (--sub-scene-area {args.sub_scene_area})", flush=True)
    subscenes = []
    try:
        run_cmd([
            densify_bin,
            scene_mvs,
            "--sub-scene-area", str(args.sub_scene_area),
            "--max-threads", str(args.threads),
            "-w", depthmaps_dir,
            "-v", "0",
            "--cuda-device", str(args.cuda_device),
        ])
        subscenes = sorted(glob.glob(os.path.join(mvs_dir, "scene_[0-9][0-9][0-9][0-9].mvs")))
    except subprocess.CalledProcessError as e:
        print(f"[{ts()}] WARNING: sub-scene split failed ({e}); falling back to single-scene fusion.", flush=True)
    t_split = time.time() - t_split0

    if not subscenes:
        # Small / unbounded oblique scenes can SEGV or emit zero tiles; fuse scene.mvs directly.
        print(f"[{ts()}] No scene_XXXX.mvs tiles; using single-scene fusion of scene.mvs", flush=True)
        subscenes = [scene_mvs]
    else:
        print(f"[{ts()}] Generated {len(subscenes)} sub-scenes in {t_split:.1f}s", flush=True)

    # Write subscene-config.ini (exact ODM/Dvira settings)
    subscene_ini = os.path.join(mvs_dir, "subscene-config.ini")
    with open(subscene_ini, "w") as f:
        f.write("Optimize = 0\nEstimation Geometric Iters = 0\nMin Views Filter = 1\n")

    # Step 3: Fuse + visibility-filter each sub-scene tile
    t_fuse0 = time.time()
    raw_plys = []
    filt_plys = []
    for sf in subscenes:
        base, _ = os.path.splitext(sf)
        raw_ply = base + "_dense.ply"
        dense_mvs = base + "_dense.mvs"
        filt_ply = base + "_dense_dense_filtered.ply"

        print(f"[{ts()}] Fusing {os.path.basename(sf)}...", flush=True)
        try:
            run_cmd([
                densify_bin,
                sf,
                "--resolution-level", str(res_level),
                "--max-resolution", str(eff_max_res),
                "--sub-resolution-levels", "2",
                "--dense-config-file", subscene_ini,
                "--number-views-fuse", str(args.number_views_fuse),
                "--max-threads", str(args.threads),
                "--archive-type", "3",
                "--postprocess-dmaps", "0",
                "--geometric-iters", "0",
                "-w", depthmaps_dir,
                "-v", "0",
                "--cuda-device", str(args.cuda_device),
            ])
        except subprocess.CalledProcessError as e:
            print(f"[{ts()}] WARNING: Sub-scene {sf} fusion failed ({e}); skipping.", flush=True)
            continue

        if not os.path.exists(raw_ply) or not os.path.exists(dense_mvs):
            print(f"[{ts()}] WARNING: No dense PLY produced for {sf}; skipping.", flush=True)
            continue
        # OpenMVS filter may delete the input PLY; snapshot before filtering.
        raw_ply_keep = base + "_dense_raw_keep.ply"
        if os.path.exists(raw_ply_keep):
            os.remove(raw_ply_keep)
        os.rename(raw_ply, raw_ply_keep)
        raw_plys.append(raw_ply_keep)

        if int(args.filter_th) == 0:
            # Skip per-tile visibility filter (preserves 3-view canopy volume; ODM FPCFilter prunes floaters).
            filt_plys.append(raw_ply_keep)
        else:
            print(f"[{ts()}] Filtering ({args.filter_th}) {os.path.basename(dense_mvs)}...", flush=True)
            run_cmd([
                densify_bin,
                dense_mvs,
                "--filter-point-cloud", str(args.filter_th),
                "--max-threads", str(args.threads),
                "--archive-type", "3",
                "-w", depthmaps_dir,
                "-v", "0",
                "--cuda-device", str(args.cuda_device),
            ])
            if os.path.exists(filt_ply):
                filt_plys.append(filt_ply)
            else:
                print(f"[{ts()}] WARNING: Filtered PLY missing for {sf}; falling back to raw tile.", flush=True)
                filt_plys.append(raw_ply_keep)

    t_fuse = time.time() - t_fuse0

    # Step 4: Fast PLY merge for raw and filtered point clouds
    t_merge0 = time.time()
    out_raw = os.path.join(mvs_dir, "scene_dense.ply")
    out_filt = os.path.join(mvs_dir, "scene_dense_dense_filtered.ply")
    if not raw_plys or not filt_plys:
        raise RuntimeError(f"Empty PLY list: raw={len(raw_plys)}, filt={len(filt_plys)}")

    def _promote_or_merge(inputs, output):
        # Single-scene fallback already wrote canonical names; avoid merge-into-self.
        abs_out = os.path.abspath(output)
        if len(inputs) == 1 and os.path.abspath(inputs[0]) == abs_out:
            return
        if len(inputs) == 1:
            src = inputs[0]
            if os.path.abspath(src) != abs_out:
                if os.path.exists(output):
                    os.remove(output)
                os.rename(src, output)
            return
        fast_merge_ply(inputs, output)

    _promote_or_merge(raw_plys, out_raw)
    if int(args.filter_th) == 0 and filt_plys == raw_plys:
        if os.path.exists(out_filt):
            os.remove(out_filt)
        try:
            os.link(out_raw, out_filt)
        except OSError:
            shutil.copy2(out_raw, out_filt)
    else:
        _promote_or_merge(filt_plys, out_filt)
    t_merge = time.time() - t_merge0

    n_raw = int(ply_info(out_raw)["vertex_count"])
    n_filt = int(ply_info(out_filt)["vertex_count"])
    retention_pct = 100.0 * n_filt / max(1, n_raw)
    raw_gb = os.path.getsize(out_raw) / (1024 ** 3)
    filt_gb = os.path.getsize(out_filt) / (1024 ** 3)

    print(f"[{ts()}] Merged {len(raw_plys)} raw tiles -> {out_raw}: {n_raw:,} vertices ({raw_gb:.2f} GB)", flush=True)
    print(f"[{ts()}] Merged {len(filt_plys)} filtered tiles -> {out_filt}: {n_filt:,} vertices ({filt_gb:.2f} GB) | retention={retention_pct:.2f}%", flush=True)

    # Clean up per-tile intermediate PLYs/MVS to save NVMe space (keep merged raw & filtered).
    # Never delete the primary scene.mvs or the merged scene_dense* outputs.
    for sf in subscenes:
        base, _ = os.path.splitext(sf)
        for suffix in [
            "_dense.ply", "_dense.mvs", "_dense_raw_keep.ply",
            "_dense_dense_filtered.ply", "_dense_dense_filtered.mvs",
        ]:
            p = base + suffix
            if os.path.abspath(p) in (os.path.abspath(out_raw), os.path.abspath(out_filt)):
                continue
            if os.path.abspath(sf) == os.path.abspath(scene_mvs) and suffix in ("_dense.mvs",):
                # Keep scene_dense.mvs for ODM meshing stage.
                continue
            if os.path.exists(p) and os.path.abspath(p) != os.path.abspath(scene_mvs):
                os.remove(p)

    summary = {
        "depthmaps_count": len(dmap_files),
        "subscenes_total": len(subscenes),
        "raw_tiles_merged": len(raw_plys),
        "filtered_tiles_merged": len(filt_plys),
        "raw_vertices": n_raw,
        "filtered_vertices": n_filt,
        "retention_pct": round(retention_pct, 3),
        "raw_ply_gb": round(raw_gb, 3),
        "filtered_ply_gb": round(filt_gb, 3),
        "timings_sec": {
            "depthmaps": round(t_dmaps, 2),
            "subscene_split": round(t_split, 2),
            "fuse_and_filter": round(t_fuse, 2),
            "merge_ply": round(t_merge, 2),
            "total": round(time.time() - t0, 2),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
    with open(args.summary_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{ts()}] Wrote {args.summary_json} (total elapsed {summary['timings_sec']['total']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
