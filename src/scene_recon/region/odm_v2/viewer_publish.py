#!/usr/bin/env python3
"""Unified Stage 11–13 helpers: mesh/flythrough quality, synthetic flights, and WebODM viewer publish.

Keeps `runner.py` concise while enabling a single `scene-recon-odm-v2` invocation to:
  - Stage 11 (`quality`)           : 3D mesh, dense attrition, canopy, texture, and GPU flythrough audit.
  - Stage 12 (`synthetic_flights`) : Render 2-clip GPU video suite (frame-locked Real vs Synthetic
                                     side-by-side `gt_original` using calibrated `gt_<stream>.refined.csv` +
                                     120 s wide multi-angle `novel_crosshatch` with Low-Med-High AGL cycling)
                                     and `<site>-videos.json`.
  - Stage 13 (`publish_viewer`)    : Idempotently publish point cloud, 3D mesh, 5 cm ortho, and
                                     flight videos directly into a running WebODM review wrapper
                                     (default `/home/ubuntu/recon-review`) without editing `compose.yml`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple


DEFAULT_REVIEW_DIR = "/home/ubuntu/recon-review"
DEFAULT_RENDER_IMAGE = "scene-recon-render:c270950ee59a3ffabeac51a8"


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
        return None, None, "no refined flight telemetry found (will render novel_figure8 only)"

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


def publish_workspace_to_review_viewer(
    workspace: Path,
    site: str,
    *,
    review_dir: Path | str = DEFAULT_REVIEW_DIR,
    variant: str = "odm_v2_main",
    label: str = "",
    site_label: Optional[str] = None,
    publish_videos: bool = True,
) -> dict[str, Any]:
    """Publish 3D mesh, point cloud, 5 cm ortho, and flight videos into WebODM review stack.

    Stages assets inside `<review_dir>/data/media/_staging_import/` (already mounted at
    `/webodm/app/media/_staging_import/` inside `recon-review-webapp-1`) so NO changes to
    `compose.yml` and NO container restarts are required.
    """
    ws = workspace.resolve()
    odm_input = ws / "odm_input"
    rev_dir = Path(review_dir).resolve()
    if not rev_dir.is_dir() or not (rev_dir / "compose.yml").is_file():
        return {"status": "skipped", "reason": f"WebODM review dir not found: {rev_dir}"}

    media_root = rev_dir / "data" / "media"
    catalog_dir = media_root / "review-sites"
    videos_root = media_root / "review-videos"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    videos_root.mkdir(parents=True, exist_ok=True)

    variant_key = _slugify_variant(variant)
    display_label = label.strip() or f"ODM v2 Main ({variant_key})"
    s_label = site_label or site.capitalize()

    result: dict[str, Any] = {
        "status": "completed",
        "site": site,
        "variant": variant_key,
        "label": display_label,
        "review_dir": str(rev_dir),
    }

    # 1. Publish synthetic flight videos & <site>-videos.json catalog (instant, no Docker exec)
    synth_dir = ws / "synthetic_flights"
    if publish_videos and synth_dir.is_dir():
        dst_vid_dir = videos_root / site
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
                shutil.copy2(src, dst_vid_dir / src.name)
                copied_vids.append(src.name)

        pruned_vids: list[str] = []
        if active_ids:
            for ext in ("*.mp4", "*.jpg", "*.png"):
                for dst in sorted(dst_vid_dir.glob(ext)):
                    if dst.stem not in active_ids:
                        dst.unlink(missing_ok=True)
                        pruned_vids.append(dst.name)

        if src_cat.is_file():
            shutil.copy2(src_cat, catalog_dir / f"{site}-videos.json")
        result["videos_published"] = copied_vids
        result["videos_pruned"] = pruned_vids
        result["video_catalog"] = str(catalog_dir / f"{site}-videos.json")

    # 2. Check if mesh/ortho/laz exist and publish into WebODM via staging dir
    prov_path = odm_input / "provenance.json"
    if not prov_path.is_file():
        result["viewer_import"] = {"status": "skipped", "reason": "missing provenance.json"}
        return result

    provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    mesh_sha = provenance.get("mesh_sha256", "")

    # Check if this exact surface is already imported under `variant_key` (fast idempotent skip)
    site_rec_path = catalog_dir / f"{site}.json"
    project_pk: Optional[int] = None
    if site_rec_path.is_file():
        site_rec = json.loads(site_rec_path.read_text(encoding="utf-8"))
        project_pk = int(site_rec["project"])
        existing_task = (site_rec.get("tasks") or {}).get(variant_key)
        if existing_task:
            existing_id = existing_task.get("id")
            rev_import_meta = media_root / "project" / str(project_pk) / "task" / str(existing_id) / "assets" / "review-import.json"
            if rev_import_meta.is_file():
                try:
                    old_prov = json.loads(rev_import_meta.read_text(encoding="utf-8"))
                    if mesh_sha and old_prov.get("mesh_sha256") == mesh_sha:
                        result["viewer_import"] = {
                            "status": "already_imported",
                            "project": project_pk,
                            "task": existing_id,
                            "variant": variant_key,
                        }
                        result["viewer_url"] = f"http://localhost:8000/static/review/index.html#site={site}&variant={variant_key}&view=ortho"
                        return result
                except Exception:
                    pass

    # Stage required ODM assets into `<review_dir>/data/media/_staging_import/<site>_<variant>/`
    stage_name = f"{site}_{variant_key}"
    stage_dir = media_root / "_staging_import" / stage_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    spec_path = media_root / "_staging_import" / f"spec_{stage_name}.json"

    try:
        for folder in ("odm_orthophoto", "odm_georeferencing", "odm_texturing", "odm_report"):
            src_sub = odm_input / folder
            if not src_sub.is_dir():
                continue
            dst_sub = stage_dir / folder
            dst_sub.mkdir(parents=True, exist_ok=True)
            for f in src_sub.iterdir():
                if f.is_file():
                    try:
                        os.link(f, dst_sub / f.name)
                    except OSError:
                        shutil.copy2(f, dst_sub / f.name)
        for fname in ("images.json", "cameras.json", "provenance.json"):
            src_f = odm_input / fname
            if src_f.is_file():
                try:
                    os.link(src_f, stage_dir / fname)
                except OSError:
                    shutil.copy2(src_f, stage_dir / fname)
        # Lightweight empty images dir (import_experiment iterates `native/images`)
        (stage_dir / "images").mkdir(exist_ok=True)

        spec = {
            "site": site,
            "site_label": s_label,
            "project": project_pk,
            "variant": variant_key,
            "name": display_label,
            "label": display_label,
            "source": f"/webodm/app/media/_staging_import/{stage_name}",
        }
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

        # Run inside recon-review webapp container (creates project if new site, else imports into existing)
        inline_script = "\n".join([
            "import json, os",
            "from pathlib import Path",
            "from django.conf import settings",
            "from django.contrib.auth.models import User",
            "from app.models import Project",
            "sp = Path(os.environ['REVIEW_IMPORT_SPEC'])",
            "spec = json.loads(sp.read_text())",
            "cat = Path(settings.MEDIA_ROOT) / 'review-sites'",
            "cat.mkdir(parents=True, exist_ok=True)",
            "rec = cat / (spec['site'] + '.json')",
            "if not spec.get('project'):",
            "    owner = User.objects.filter(username='admin').first() or User.objects.filter(is_superuser=True).first() or User.objects.first()",
            "    p, _ = Project.objects.get_or_create(name=spec['site_label'], defaults={'owner': owner})",
            "    spec['project'] = p.pk",
            "    sp.write_text(json.dumps(spec))",
            "    if not rec.exists():",
            "        rec.write_text(json.dumps({'site': spec['site'], 'label': spec['site_label'], 'project': p.pk, 'tasks': {}}))",
            "exec(open('/review-scripts/import_experiment.py').read())",
            "base = ['eitan', 'bislah', 'dvira']",
            "extra = sorted(p.stem for p in cat.glob('*.json') if p.stem not in base and p.stem != 'sites' and not p.stem.endswith('-videos'))",
            "recs = [json.loads((cat / (n + '.json')).read_text()) for n in base + extra if (cat / (n + '.json')).exists()]",
            "(cat / 'sites.json.tmp').write_text(json.dumps({'sites': recs}, indent=2))",
            "(cat / 'sites.json.tmp').replace(cat / 'sites.json')",
        ])
        cmd = [
            "docker", "compose", "-f", str(rev_dir / "compose.yml"),
            "exec", "-T",
            "-e", f"REVIEW_IMPORT_SPEC=/webodm/app/media/_staging_import/spec_{stage_name}.json",
            "webapp", "python", "manage.py", "shell", "-c", inline_script,
        ]
        # Try without sudo first, fall back to sudo if needed
        proc = subprocess.run(cmd, cwd=str(rev_dir), capture_output=True, text=True)
        if proc.returncode != 0 and "permission denied" in (proc.stderr or "").lower():
            proc = subprocess.run(["sudo", *cmd], cwd=str(rev_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"WebODM import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        # Parse JSON result emitted by import_experiment.py
        import_res = {"status": "imported", "stdout_tail": proc.stdout[-500:]}
        for line_idx in range(len(proc.stdout) - 1, -1, -1):
            if proc.stdout[line_idx] == "{":
                try:
                    import_res = json.loads(proc.stdout[line_idx:])
                    break
                except Exception:
                    continue
        result["viewer_import"] = import_res
        result["viewer_url"] = f"http://localhost:8000/static/review/index.html#site={site}&variant={variant_key}&view=ortho"
        return result
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            spec_path.unlink(missing_ok=True)
        except OSError:
            pass
