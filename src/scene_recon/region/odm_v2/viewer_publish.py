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
DEFAULT_FAST_VIEWER_CACHE = "/home/ubuntu/recon-viewer-cache"
DEFAULT_FAST_VIEWER_TMP = "/opt/dlami/nvme/fast-viewer-tmp"
DEFAULT_FAST_VIEWER_IMAGE = "recon-fast-viewer:latest"
DEFAULT_FAST_VIEWER_URL = "http://localhost:8080"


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
    """Format a WebODM task display label with the exact `N×4K` texture atlas count.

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


def _run_webapp_django_shell(
    rev_dir: Path,
    inline_script: str,
    *,
    env_vars: Mapping[str, str],
) -> subprocess.CompletedProcess[str]:
    cmd = [
        "docker", "compose", "-f", str(rev_dir / "compose.yml"),
        "exec", "-T",
    ]
    for k, v in env_vars.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += ["webapp", "python", "manage.py", "shell", "-c", inline_script]
    proc = subprocess.run(cmd, cwd=str(rev_dir), capture_output=True, text=True)
    if proc.returncode != 0 and "permission denied" in (proc.stderr or "").lower():
        proc = subprocess.run(["sudo", *cmd], cwd=str(rev_dir), capture_output=True, text=True)
    return proc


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


def ensure_reference_ortho_task(
    site: str,
    reference_ortho_gpkg: Path | str | None,
    *,
    review_dir: Path | str = DEFAULT_REVIEW_DIR,
    site_label: Optional[str] = None,
    project_pk: Optional[int] = None,
) -> dict[str, Any]:
    """Idempotently import a site's reference orthophoto as a WebODM COG task (`tasks.reference`).

    Does nothing (preserving any existing reference task untouched) if:
      - `reference_ortho_gpkg` is omitted or does not exist on disk,
      - `review_dir` does not exist or has no `compose.yml`,
      - `<site>.json` or `sites.json` already contains a `tasks.reference` entry, or
      - the WebODM Project already contains a `01 · Reference ortho` task in Django DB.
    """
    if not reference_ortho_gpkg:
        return {"status": "skipped", "reason": "no reference_ortho_gpkg provided"}

    ref_path = Path(reference_ortho_gpkg).resolve()
    if not ref_path.is_file():
        return {"status": "skipped", "reason": f"reference ortho not found: {ref_path}"}

    rev_dir = Path(review_dir).resolve()
    if not rev_dir.is_dir() or not (rev_dir / "compose.yml").is_file():
        return {"status": "skipped", "reason": f"WebODM review dir not found: {rev_dir}"}

    media_root = rev_dir / "data" / "media"
    catalog_dir = media_root / "review-sites"
    catalog_dir.mkdir(parents=True, exist_ok=True)

    # Fast host-side idempotency check against <site>.json and sites.json
    site_rec_path = catalog_dir / f"{site}.json"
    if site_rec_path.is_file():
        try:
            site_rec = json.loads(site_rec_path.read_text(encoding="utf-8"))
            if project_pk is None and site_rec.get("project") is not None:
                project_pk = int(site_rec["project"])
            existing_ref = (site_rec.get("tasks") or {}).get("reference")
            if isinstance(existing_ref, Mapping) and existing_ref.get("id"):
                return {
                    "status": "already_exists",
                    "reason": "site manifest already has tasks.reference",
                    "site": site,
                    "project": project_pk,
                    "task": str(existing_ref["id"]),
                    "name": existing_ref.get("name"),
                }
        except Exception:
            pass

    sites_json_path = catalog_dir / "sites.json"
    if sites_json_path.is_file():
        try:
            sites_data = json.loads(sites_json_path.read_text(encoding="utf-8"))
            for rec in sites_data.get("sites") or []:
                if isinstance(rec, Mapping) and rec.get("site") == site:
                    if project_pk is None and rec.get("project") is not None:
                        project_pk = int(rec["project"])
                    existing_ref = (rec.get("tasks") or {}).get("reference")
                    if isinstance(existing_ref, Mapping) and existing_ref.get("id"):
                        return {
                            "status": "already_exists",
                            "reason": "sites.json already has tasks.reference",
                            "site": site,
                            "project": project_pk,
                            "task": str(existing_ref["id"]),
                            "name": existing_ref.get("name"),
                        }
        except Exception:
            pass

    s_label = site_label or site.capitalize()
    ref_name = f"01 · Reference ortho — {ref_path.name}"

    staging_root = media_root / "_staging_import"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_name = f"{_slugify_variant(site)}_reference"
    stage_dir = staging_root / stage_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    spec_path = staging_root / f"spec_{stage_name}.json"

    try:
        staged_ref = stage_dir / ref_path.name
        try:
            os.link(ref_path, staged_ref)
        except OSError:
            shutil.copy2(ref_path, staged_ref)

        spec = {
            "site": site,
            "site_label": s_label,
            "project": project_pk,
            "name": ref_name,
            "staged_source": f"/webodm/app/media/_staging_import/{stage_name}/{ref_path.name}",
            "original_source": str(ref_path),
        }
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

        inline_script = "\n".join([
            "import json, os, subprocess, time",
            "from pathlib import Path",
            "from django.conf import settings",
            "from django.contrib.auth.models import User",
            "from app.models import Project, Task",
            "from app import pending_actions",
            "from nodeodm import status_codes",
            "from worker.tasks import process_task",
            "sp = Path(os.environ['REVIEW_REF_IMPORT_SPEC'])",
            "spec = json.loads(sp.read_text())",
            "cat = Path(settings.MEDIA_ROOT) / 'review-sites'",
            "cat.mkdir(parents=True, exist_ok=True)",
            "rec_path = cat / (spec['site'] + '.json')",
            "if spec.get('project'):",
            "    project = Project.objects.get(pk=spec['project'])",
            "elif rec_path.exists():",
            "    project = Project.objects.get(pk=json.loads(rec_path.read_text())['project'])",
            "else:",
            "    owner = User.objects.filter(username='admin').first() or User.objects.filter(is_superuser=True).first() or User.objects.first()",
            "    project, _ = Project.objects.get_or_create(name=spec['site_label'], defaults={'owner': owner})",
            "existing = Task.objects.filter(project=project, name__startswith='01 \\u00b7 Reference ortho', partial=False).first()",
            "if existing is not None:",
            "    print(json.dumps({'status': 'already_exists', 'project': project.pk, 'task': str(existing.pk), 'name': existing.name}), flush=True)",
            "else:",
            "    task = Task.objects.create(project=project, name=spec['name'], auto_processing_node=False, partial=True, import_url='file://external')",
            "    try:",
            "        task.create_task_directories()",
            "        ortho = Path(task.assets_path('odm_orthophoto', 'odm_orthophoto.tif'))",
            "        ortho.parent.mkdir(parents=True, exist_ok=True)",
            "        subprocess.run(['gdal_translate', '-of', 'COG', '-co', 'COMPRESS=DEFLATE', '-co', 'NUM_THREADS=2', '-co', 'BIGTIFF=IF_SAFER', spec['staged_source'], str(ortho)], check=True)",
            "        provenance = {'source': spec['original_source'], 'viewer_only': True, 'notes': 'Reference orthophoto imported cleanly as COG; coordinates preserved.'}",
            "        Path(task.assets_path('review-import.json')).write_text(json.dumps(provenance, indent=2))",
            "        task.partial = False",
            "        task.status = status_codes.RUNNING",
            "        task.pending_action = pending_actions.IMPORT",
            "        task.save()",
            "    except Exception:",
            "        task.delete()",
            "        raise",
            "    process_task.delay(str(task.pk))",
            "    deadline = time.monotonic() + 1800",
            "    while task.status != status_codes.COMPLETED:",
            "        if task.last_error:",
            "            raise RuntimeError(task.last_error)",
            "        if time.monotonic() > deadline:",
            "            raise TimeoutError('Reference ortho viewer import timed out')",
            "        time.sleep(2)",
            "        task.refresh_from_db()",
            "    site_rec = json.loads(rec_path.read_text()) if rec_path.exists() else {'site': spec['site'], 'label': spec['site_label'], 'project': project.pk, 'tasks': {}}",
            "    site_rec.setdefault('site', spec['site'])",
            "    site_rec.setdefault('label', spec['site_label'])",
            "    site_rec.setdefault('project', project.pk)",
            "    ref_entry = {'id': str(task.pk), 'name': task.name, 'map': f'/map/project/{project.pk}/task/{task.pk}/', 'model': f'/3d/project/{project.pk}/task/{task.pk}/'}",
            "    old_tasks = site_rec.get('tasks') or {}",
            "    new_tasks = {'reference': ref_entry}",
            "    for k, v in old_tasks.items():",
            "        if k != 'reference':",
            "            new_tasks[k] = v",
            "    site_rec['tasks'] = new_tasks",
            "    tmp_rec = rec_path.with_suffix('.json.tmp')",
            "    tmp_rec.write_text(json.dumps(site_rec, indent=2))",
            "    tmp_rec.replace(rec_path)",
            "    base = ['eitan', 'bislah', 'dvira']",
            "    extra = sorted(p.stem for p in cat.glob('*.json') if p.stem not in base and p.stem != 'sites' and not p.stem.endswith('-videos'))",
            "    recs = [json.loads((cat / (n + '.json')).read_text()) for n in base + extra if (cat / (n + '.json')).exists()]",
            "    tmp_sites = cat / 'sites.json.tmp'",
            "    tmp_sites.write_text(json.dumps({'sites': recs}, indent=2))",
            "    tmp_sites.replace(cat / 'sites.json')",
            "    print(json.dumps({'status': 'imported', 'project': project.pk, 'task': str(task.pk), 'name': task.name, 'entry': ref_entry}), flush=True)",
        ])

        proc = _run_webapp_django_shell(
            rev_dir,
            inline_script,
            env_vars={
                "REVIEW_REF_IMPORT_SPEC": f"/webodm/app/media/_staging_import/spec_{stage_name}.json"
            },
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"WebODM reference ortho import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        return _parse_trailing_json(
            proc.stdout,
            {"status": "imported", "stdout_tail": proc.stdout[-500:]},
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            spec_path.unlink(missing_ok=True)
        except OSError:
            pass


def publish_workspace_to_review_viewer(
    workspace: Path,
    site: str,
    *,
    review_dir: Path | str = DEFAULT_REVIEW_DIR,
    variant: str = "odm_v2_main",
    label: str = "",
    site_label: Optional[str] = None,
    publish_videos: bool = True,
    reference_ortho_gpkg: Path | str | None = None,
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
    raw_label = label.strip() or f"ODM v2 Main ({variant_key})"
    display_label = format_review_label_with_atlas_count(raw_label, ws)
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
                        if reference_ortho_gpkg is not None:
                            result["reference_import"] = ensure_reference_ortho_task(
                                site,
                                reference_ortho_gpkg,
                                review_dir=rev_dir,
                                site_label=s_label,
                                project_pk=project_pk,
                            )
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
        proc = _run_webapp_django_shell(
            rev_dir,
            inline_script,
            env_vars={
                "REVIEW_IMPORT_SPEC": f"/webodm/app/media/_staging_import/spec_{stage_name}.json"
            },
        )
        if proc.returncode != 0:
            raise RuntimeError(f"WebODM import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        # Parse JSON result emitted by import_experiment.py
        import_res = _parse_trailing_json(
            proc.stdout,
            {"status": "imported", "stdout_tail": proc.stdout[-500:]},
        )
        result["viewer_import"] = import_res
        if reference_ortho_gpkg is not None:
            resolved_pk = (
                int(import_res["project"])
                if isinstance(import_res.get("project"), int)
                else project_pk
            )
            result["reference_import"] = ensure_reference_ortho_task(
                site,
                reference_ortho_gpkg,
                review_dir=rev_dir,
                site_label=s_label,
                project_pk=resolved_pk,
            )
        result["viewer_url"] = f"http://localhost:8000/static/review/index.html#site={site}&variant={variant_key}&view=ortho"
        return result
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            spec_path.unlink(missing_ok=True)
        except OSError:
            pass


def publish_workspace_to_fast_viewer(
    workspace: Path,
    site: str,
    *,
    cache_dir: Path | str = DEFAULT_FAST_VIEWER_CACHE,
    tmp_dir: Path | str = DEFAULT_FAST_VIEWER_TMP,
    variant: str = "odm_v2_main",
    label: str = "",
    site_label: Optional[str] = None,
    reference_ortho_gpkg: Path | str | None = None,
    viewer_image: str = DEFAULT_FAST_VIEWER_IMAGE,
    viewer_url_base: str = DEFAULT_FAST_VIEWER_URL,
    threads: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    """Pack and publish a workspace directly into Recon Viewer v2 (`:8080`) streaming cache.

    Produces PMTiles (2D ortho + optional reference ortho) and OGC 3D Tiles 1.1 HLOD
    (Meshopt + Basis Universal KTX2) under `<cache_dir>/sites/<site>/variants/<variant>/`.
    Uses `mesh_sha256` from `odm_input/provenance.json` for fast idempotent skips, and
    never copies raw OBJ/PNG/LAZ/TIF/MP4 source assets into the cache directory.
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
                result["status"] = "already_packed"
                result["mesh_sha256"] = mesh_sha
                result["manifest"] = str(manifest_path)
                return result
        except Exception:
            pass

    cmd = [
        "docker", "run", "--rm",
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
            f"Fast viewer pack failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    pack_res = _parse_trailing_json(proc.stdout, {"status": "packed"})
    result["pack"] = pack_res
    result["mesh_sha256"] = mesh_sha
    result["manifest"] = str(manifest_path)
    return result


def publish_workspace(
    workspace: Path,
    site: str,
    *,
    viewer_backend: str = "webodm",
    review_dir: Path | str = DEFAULT_REVIEW_DIR,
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
    """Dispatch Stage 13 publishing to `webodm`, `fast`, or `both` viewer backends."""
    backend = (viewer_backend or "webodm").strip().lower()
    if backend not in ("webodm", "fast", "both"):
        raise ValueError(f"Unsupported viewer_backend: {viewer_backend!r} (expected 'webodm', 'fast', or 'both')")

    if backend == "webodm":
        return publish_workspace_to_review_viewer(
            workspace,
            site,
            review_dir=review_dir,
            variant=variant,
            label=label,
            site_label=site_label,
            publish_videos=publish_videos,
            reference_ortho_gpkg=reference_ortho_gpkg,
        )

    if backend == "fast":
        return publish_workspace_to_fast_viewer(
            workspace,
            site,
            cache_dir=fast_viewer_cache,
            tmp_dir=fast_viewer_tmp,
            variant=variant,
            label=label,
            site_label=site_label,
            reference_ortho_gpkg=reference_ortho_gpkg,
            threads=threads,
            force=force_fast,
        )

    webodm_res = publish_workspace_to_review_viewer(
        workspace,
        site,
        review_dir=review_dir,
        variant=variant,
        label=label,
        site_label=site_label,
        publish_videos=publish_videos,
        reference_ortho_gpkg=reference_ortho_gpkg,
    )
    fast_res = publish_workspace_to_fast_viewer(
        workspace,
        site,
        cache_dir=fast_viewer_cache,
        tmp_dir=fast_viewer_tmp,
        variant=variant,
        label=label,
        site_label=site_label,
        reference_ortho_gpkg=reference_ortho_gpkg,
        threads=threads,
        force=force_fast,
    )
    return {
        "status": "completed",
        "backend": "both",
        "site": site,
        "variant": fast_res.get("variant") or webodm_res.get("variant"),
        "label": fast_res.get("label") or webodm_res.get("label"),
        "webodm": webodm_res,
        "fast": fast_res,
        "viewer_url": fast_res.get("viewer_url"),
        "webodm_url": webodm_res.get("viewer_url"),
    }
