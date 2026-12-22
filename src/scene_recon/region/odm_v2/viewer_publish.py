#!/usr/bin/env python3
"""Unified Stage 11–13 helpers: mesh/flythrough quality, synthetic flights, and Recon Viewer v2 publish.

Keeps `runner.py` concise while enabling a single `scene-recon-odm-v2` invocation to:
  - Stage 11 (`quality`)           : 3D mesh, dense attrition, canopy, texture, and GPU flythrough audit.
  - Stage 12 (`synthetic_flights`) : Render 2-clip GPU video suite (frame-locked Real vs Synthetic
                                     side-by-side `gt_original` using calibrated `gt_<stream>.refined.csv` +
                                     120 s wide multi-angle `novel_crosshatch` with Low-Med-High AGL cycling)
                                     and `<site>-videos.json`.
  - Stage 13 (`publish_viewer`)    : Idempotently pack and publish 2D orthophoto PMTiles (+ optional
                                     reference ortho), OGC 3D Tiles 1.1 + Meshopt + KTX2 mesh, camera
                                     shots, and synthetic flight videos directly into Recon Viewer v2
                                     (`:8080` / `:8000`, cache default `/home/ubuntu/recon-viewer-cache`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


DEFAULT_RENDER_IMAGE = "scene-recon-render:c270950ee59a3ffabeac51a8"
DEFAULT_ODM_IMAGE = "opendronemap/odm:3.6.1-gpu"
DEFAULT_FAST_VIEWER_CACHE = "/home/ubuntu/recon-viewer-cache"
DEFAULT_FAST_VIEWER_TMP = "/opt/dlami/nvme/fast-viewer-tmp"
DEFAULT_FAST_VIEWER_IMAGE = "recon-fast-viewer:latest"
DEFAULT_FAST_VIEWER_URL = "http://localhost:8080"
DEFAULT_LEGACY_MEDIA_DIR = "/home/ubuntu/recon-review/data/media"


def find_repo_synthetic_flights_cli() -> Optional[Path]:
    """Locate `tools/synthetic_flights/synthetic_flights.py` relative to this repo or CWD."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[4] / "tools" / "synthetic_flights" / "synthetic_flights.py",
        Path.cwd() / "tools" / "synthetic_flights" / "synthetic_flights.py",
        Path("/home/ubuntu/scene-reconstruction/tools/synthetic_flights/synthetic_flights.py"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def docker_image_exists(image: str) -> bool:
    try:
        res = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0
    except Exception:
        return False


def select_best_flight_for_synth(
    workspace: Path,
    *,
    explicit_gt_csv: Optional[str] = None,
    explicit_gt_video: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path], str]:
    """Choose `(gt_csv_path, gt_video_path, reason)` for synthetic flight rendering.

    Preference order:
      1. Explicit `--synth-gt-csv` / `--synth-gt-video` CLI overrides.
      2. Best refined flight in `<workspace>/calibrated_camera/camera_calibration_report.json`
         (highest `airborne_visual_localization_pct`, preferring flights whose raw `.mp4` exists).
      3. Any `gt_*.refined.csv` + its sibling `.refinement_report.json` in `calibrated_camera/`.
    """
    if explicit_gt_csv:
        gt_p = Path(explicit_gt_csv).resolve()
        vid_p = Path(explicit_gt_video).resolve() if explicit_gt_video else None
        return (
            gt_p if gt_p.is_file() else None,
            vid_p if (vid_p and vid_p.is_file()) else None,
            "explicit CLI arguments",
        )

    cal_dir = workspace / "calibrated_camera"
    candidates: list[Tuple[float, int, Path, Optional[Path], str]] = []

    def _consider_report(rep: Mapping[str, Any], label: str) -> None:
        art = rep.get("artifacts") or {}
        ref_csv = art.get("refined_csv")
        if not ref_csv:
            stream = rep.get("stream", "")
            if stream:
                ref_csv = str(cal_dir / f"gt_{stream}.refined.csv")
        if not ref_csv:
            return
        csv_p = Path(ref_csv)
        if not csv_p.is_file():
            # Fallback to local cal_dir basename when workspace was moved across disks
            alt = cal_dir / csv_p.name
            if alt.is_file():
                csv_p = alt
            else:
                return
        vid_raw = rep.get("video_path")
        vid_p = Path(vid_raw) if vid_raw else None
        if vid_p is not None and not vid_p.is_file():
            vid_p = None
        lock_pct = float(rep.get("airborne_visual_localization_pct") or 0.0)
        has_vid = 1 if vid_p is not None else 0
        candidates.append((lock_pct, has_vid, csv_p, vid_p, label))

    cal_rep_path = cal_dir / "camera_calibration_report.json"
    if cal_rep_path.is_file():
        try:
            cal_rep = json.loads(cal_rep_path.read_text(encoding="utf-8"))
            for key, fl_rep in (cal_rep.get("per_flight_localization") or {}).items():
                if isinstance(fl_rep, Mapping):
                    _consider_report(fl_rep, f"calibrated:{key}")
        except Exception:
            pass

    if not candidates and cal_dir.is_dir():
        for rp in sorted(cal_dir.glob("gt_*.refinement_report.json")):
            try:
                _consider_report(json.loads(rp.read_text(encoding="utf-8")), f"report:{rp.stem}")
            except Exception:
                pass

    if not candidates:
        return None, None, "no refined flight telemetry found (will render novel_crosshatch only)"

    # Prefer having raw video for side-by-side comparison, then highest airborne visual lock %
    candidates.sort(key=lambda item: (item[1], item[0]), reverse=True)
    lock_pct, _, best_csv, best_vid, label = candidates[0]
    return best_csv, best_vid, f"{label} (airborne lock {lock_pct:.2f}%)"


def render_workspace_synthetic_flights(
    workspace: Path,
    site: str,
    *,
    site_label: Optional[str] = None,
    gt_csv: Optional[str] = None,
    gt_video: Optional[str] = None,
    duration_s: float = 30.0,
    crosshatch_duration_s: float = 120.0,
    alt_deltas: Tuple[float, float] = (-25.0, -42.0),
    render_image: str = DEFAULT_RENDER_IMAGE,
) -> dict[str, Any]:
    """Render 2-clip GPU synthetic flight suite (`gt_original` + `novel_crosshatch`) into `<workspace>/synthetic_flights/`."""
    ws = workspace.resolve()
    odm_dir = ws / "odm_input"
    out_dir = ws / "synthetic_flights"
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_out = out_dir / f"{site}-videos.json"
    contact_sheet = out_dir / f"contact-{site}.png"

    cli = find_repo_synthetic_flights_cli()
    if cli is None:
        return {"status": "skipped", "reason": "tools/synthetic_flights/synthetic_flights.py not found"}
    if not docker_image_exists(render_image):
        return {"status": "skipped", "reason": f"render image {render_image} not available locally"}

    # Clean up legacy retired clip artifacts so only the active 2-clip suite remains on disk.
    for stale_prefix in ("gt_lower_1", "gt_lower_2", "novel_figure8"):
        for stale in out_dir.glob(f"{stale_prefix}.*"):
            if stale.is_file():
                stale.unlink(missing_ok=True)

    chosen_csv, chosen_vid, reason = select_best_flight_for_synth(
        ws, explicit_gt_csv=gt_csv, explicit_gt_video=gt_video
    )

    cmd = [
        sys.executable,
        str(cli),
        "--site", site,
        "--site-label", site_label or site.capitalize(),
        "--odm-dir", str(odm_dir),
        "--output-dir", str(out_dir),
        "--catalog-out", str(catalog_out),
        "--video-url-prefix", f"videos/{site}",
        "--contact-sheet", str(contact_sheet),
        "--duration-s", str(float(duration_s)),
        "--crosshatch-duration-s", str(float(crosshatch_duration_s)),
        "--alt-deltas", str(float(alt_deltas[0])), str(float(alt_deltas[1])),
        "--image", render_image,
    ]
    if chosen_csv is not None:
        cmd += ["--gt-csv", str(chosen_csv)]
    if chosen_vid is not None:
        cmd += ["--gt-video", str(chosen_vid)]

    subprocess.run(cmd, check=True)
    return {
        "status": "completed",
        "output_dir": str(out_dir),
        "catalog_json": str(catalog_out),
        "contact_sheet": str(contact_sheet),
        "gt_csv": str(chosen_csv) if chosen_csv else None,
        "gt_video": str(chosen_vid) if chosen_vid else None,
        "selection_reason": reason,
    }


def _slugify_variant(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", text.strip().lower()).strip("_")
    return s or "odm_v2_main"


_STANDALONE_4K_RE = re.compile(r"(?<![0-9×xX])(?<![×xX] )\b4K\b")


def count_textured_atlases(workspace: Path | str) -> int:
    """Count `odm_textured_model_geo_material*_map_Kd.png` texture atlases under `workspace` or `odm_input`."""
    root = Path(workspace)
    for tex_dir in (root / "odm_input" / "odm_texturing", root / "odm_texturing"):
        if tex_dir.is_dir():
            return sum(
                1
                for p in tex_dir.glob("odm_textured_model_geo_material*_map_Kd.png")
                if p.is_file()
            )
    return 0


def format_review_label_with_atlas_count(label: str, workspace: Path | str) -> str:
    """Format a Recon Viewer v2 variant display label with the exact `N×4K` texture atlas count.

    Counts `odm_input/odm_texturing/odm_textured_model_geo_material*_map_Kd.png` (or
    `odm_texturing/...` if `odm_input` is passed directly).

    When `n_atlases > 0`:
      - Replaces `{n_atlases}` with `str(n_atlases)` if present.
      - Else replaces standalone `4K` (not already preceded by a digit or `×`/`x`) with
        `f"{n_atlases}×4K"`.
    """
    if not label:
        return label
    n_atlases = count_textured_atlases(workspace)
    if n_atlases <= 0:
        return label
    if "{n_atlases}" in label:
        return label.replace("{n_atlases}", str(n_atlases))
    return _STANDALONE_4K_RE.sub(f"{n_atlases}×4K", label)


def _parse_trailing_json(stdout: str, default: Mapping[str, Any]) -> dict[str, Any]:
    for line_idx in range(len(stdout) - 1, -1, -1):
        if stdout[line_idx] == "{":
            try:
                parsed = json.loads(stdout[line_idx:])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return dict(default)


def _publish_synthetic_flight_videos(
    workspace: Path,
    site: str,
    cache_root: Path,
) -> dict[str, Any]:
    """Copy active synthetic flight clips & `<site>-videos.json` into `<cache_root>/videos/<site>/`."""
    synth_dir = workspace / "synthetic_flights"
    if not synth_dir.is_dir():
        return {}

    dst_vid_dir = cache_root / "videos" / site
    dst_vid_dir.mkdir(parents=True, exist_ok=True)
    src_cat = synth_dir / f"{site}-videos.json"
    active_ids: set[str] = set()
    if src_cat.is_file():
        try:
            cat_data = json.loads(src_cat.read_text(encoding="utf-8"))
            for clip in cat_data.get("clips") or []:
                if isinstance(clip, Mapping) and clip.get("id"):
                    active_ids.add(str(clip["id"]))
        except Exception:
            active_ids = set()

    copied_vids: list[str] = []
    for ext in ("*.mp4", "*.jpg", "*.png"):
        for src in sorted(synth_dir.glob(ext)):
            if src.name.startswith("contact-"):
                continue
            if active_ids and src.stem not in active_ids:
                continue
            dst_file = dst_vid_dir / src.name
            if dst_file.exists() or dst_file.is_symlink():
                dst_file.unlink()
            try:
                os.link(src, dst_file)
            except OSError:
                shutil.copy2(src, dst_file)
            copied_vids.append(src.name)

    pruned_vids: list[str] = []
    if active_ids:
        for ext in ("*.mp4", "*.jpg", "*.png"):
            for dst in sorted(dst_vid_dir.glob(ext)):
                if dst.stem not in active_ids:
                    dst.unlink(missing_ok=True)
                    pruned_vids.append(dst.name)

    if src_cat.is_file():
        shutil.copy2(src_cat, dst_vid_dir / f"{site}-videos.json")

    return {
        "videos_published": copied_vids,
        "videos_pruned": pruned_vids,
        "video_catalog": str(dst_vid_dir / f"{site}-videos.json"),
    }


def _publish_copc_pointcloud(
    workspace: Path,
    site: str,
    variant_key: str,
    cache_root: Path,
    *,
    odm_image: str = DEFAULT_ODM_IMAGE,
    threads: int = 12,
    force: bool = False,
) -> dict[str, Any]:
    """Convert workspace LAZ point cloud to streaming COPC (`cloud.copc.laz`) via PDAL inside ODM image."""
    candidates = [
        workspace / "odm_input" / "odm_georeferencing" / "odm_georeferenced_model.laz",
        workspace / "odm_input" / "odm_filterpoints" / "point_cloud.laz",
        workspace / "odm_filterpoints" / "point_cloud.laz",
    ]
    src_laz = next((p for p in candidates if p.is_file()), None)
    if src_laz is None:
        return {}

    var_dir = cache_root / "sites" / site / "variants" / variant_key
    var_dir.mkdir(parents=True, exist_ok=True)
    out_copc = var_dir / "cloud.copc.laz"
    if not force and out_copc.is_file() and out_copc.stat().st_size > 0:
        return {"copc_status": "already_packed", "copc_path": str(out_copc)}

    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "",
        "-v", f"{src_laz.parent.resolve()}:/src-laz:ro",
        "-v", f"{var_dir.resolve()}:/out-var",
        odm_image,
        "/code/SuperBuild/install/bin/pdal", "translate",
        f"/src-laz/{src_laz.name}",
        "/out-var/cloud.copc.laz",
        f"--writers.copc.threads={max(1, int(threads))}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Recon Viewer v2 COPC point cloud conversion failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return {"copc_status": "packed", "copc_path": str(out_copc)}


def publish_workspace_to_fast_viewer(
    workspace: Path,
    site: str,
    *,
    cache_dir: Path | str = DEFAULT_FAST_VIEWER_CACHE,
    tmp_dir: Path | str = DEFAULT_FAST_VIEWER_TMP,
    variant: str = "odm_v2_main",
    label: str = "",
    site_label: Optional[str] = None,
    publish_videos: bool = True,
    reference_ortho_gpkg: Path | str | None = None,
    viewer_image: str = DEFAULT_FAST_VIEWER_IMAGE,
    viewer_url_base: str = DEFAULT_FAST_VIEWER_URL,
    threads: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    """Pack and publish a workspace directly into Recon Viewer v2 (`:8080` / `:8000`) streaming cache.

    Produces PMTiles (2D ortho + optional reference ortho) and OGC 3D Tiles 1.1 HLOD
    (Meshopt + Basis Universal KTX2) under `<cache_dir>/sites/<site>/variants/<variant>/`,
    and publishes synthetic flight videos under `<cache_dir>/videos/<site>/`.
    Uses `mesh_sha256` from `odm_input/provenance.json` for fast idempotent skips, and
    never duplicates raw OBJ/PNG/LAZ/TIF source assets into the cache directory.
    """
    ws = Path(workspace).resolve()
    odm_input = ws / "odm_input"
    cache_root = Path(cache_dir).resolve()
    tmp_root = Path(tmp_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    variant_key = _slugify_variant(variant)
    raw_label = label.strip() or f"ODM v2 Main ({variant_key})"
    display_label = format_review_label_with_atlas_count(raw_label, ws)
    s_label = site_label or site.capitalize()

    viewer_url = f"{viewer_url_base.rstrip('/')}/#site={site}&variant={variant_key}&view=ortho"
    result: dict[str, Any] = {
        "status": "completed",
        "backend": "fast",
        "site": site,
        "variant": variant_key,
        "label": display_label,
        "cache_dir": str(cache_root),
        "viewer_url": viewer_url,
    }

    if publish_videos:
        result.update(_publish_synthetic_flight_videos(ws, site, cache_root))

    prov_path = odm_input / "provenance.json"
    mesh_sha = ""
    if prov_path.is_file():
        try:
            mesh_sha = str(json.loads(prov_path.read_text(encoding="utf-8")).get("mesh_sha256") or "")
        except Exception:
            mesh_sha = ""

    manifest_path = cache_root / "sites" / site / "variants" / variant_key / "manifest.json"
    if not force and mesh_sha and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("mesh_sha256") == mesh_sha:
                # Refresh display label if needed without re-encoding tiles
                if existing.get("label") != display_label:
                    existing["label"] = display_label
                    manifest_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
                copc_res = _publish_copc_pointcloud(
                    ws, site, variant_key, cache_root, threads=threads, force=False
                )
                if copc_res:
                    result.update(copc_res)
                result["status"] = "already_packed"
                result["mesh_sha256"] = mesh_sha
                result["manifest"] = str(manifest_path)
                return result
        except Exception:
            pass

    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "",
        "-v", f"{cache_root}:/cache",
        "-v", f"{tmp_root}:/tmp-work",
        "-v", f"{ws}:/workspace:ro",
    ]
    ref_container_path: Optional[str] = None
    if reference_ortho_gpkg:
        ref_p = Path(reference_ortho_gpkg).resolve()
        if ref_p.is_file():
            cmd += ["-v", f"{ref_p.parent}:/ref-src:ro"]
            ref_container_path = f"/ref-src/{ref_p.name}"

    cmd += [
        viewer_image,
        "python3", "/app/packer/pack.py",
        "--cache-dir", "/cache",
        "--tmp-dir", "/tmp-work",
        "--threads", str(max(1, int(threads))),
        "workspace",
        "--workspace", "/workspace",
        "--site", site,
        "--site-label", s_label,
        "--variant", variant_key,
        "--label", display_label,
    ]
    if ref_container_path:
        cmd += ["--reference-ortho", ref_container_path]
    if force:
        cmd += ["--force"]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and "permission denied" in (proc.stderr or "").lower():
        proc = subprocess.run(["sudo", *cmd], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Recon Viewer v2 pack failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    pack_res = _parse_trailing_json(proc.stdout, {"status": "packed"})
    result["pack"] = pack_res
    copc_res = _publish_copc_pointcloud(
        ws, site, variant_key, cache_root, threads=threads, force=force
    )
    if copc_res:
        result.update(copc_res)
    result["mesh_sha256"] = mesh_sha
    result["manifest"] = str(manifest_path)
    return result


def publish_workspace(
    workspace: Path,
    site: str,
    *,
    fast_viewer_cache: Path | str = DEFAULT_FAST_VIEWER_CACHE,
    fast_viewer_tmp: Path | str = DEFAULT_FAST_VIEWER_TMP,
    variant: str = "odm_v2_main",
    label: str = "",
    site_label: Optional[str] = None,
    publish_videos: bool = True,
    reference_ortho_gpkg: Path | str | None = None,
    threads: int = 8,
    force_fast: bool = False,
) -> dict[str, Any]:
    """Publish Stage 13 outputs directly to Recon Viewer v2 (sole supported viewer)."""
    return publish_workspace_to_fast_viewer(
        workspace,
        site,
        cache_dir=fast_viewer_cache,
        tmp_dir=fast_viewer_tmp,
        variant=variant,
        label=label,
        site_label=site_label,
        publish_videos=publish_videos,
        reference_ortho_gpkg=reference_ortho_gpkg,
        threads=threads,
        force=force_fast,
    )
