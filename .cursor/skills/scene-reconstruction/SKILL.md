---
name: scene-reconstruction
description: >-
  Run multi-flight aerial photogrammetry reconstructions using the Single Unified Recipe
  (Stages 0-13), evaluate 3D mesh/flythrough/regression QA metrics, render GPU synthetic
  flight videos, and operate or pack sites into Recon Viewer v2 (PMTiles, 3D Tiles 1.1 +
  KTX2, COPC point clouds). Use when running ODM v2 reconstructions, inspecting quality
  reports, publishing or debugging sites in Recon Viewer v2, or managing workspace hygiene.
---

# Scene Reconstruction Workflow

## Environment, Bootstrap & Storage Layout

- **Python:** Always run with `PYTHONPATH=/home/ubuntu/scene-reconstruction/src /home/ubuntu/scene-reconstruction/.venv/bin/python3`.
- **Fresh EC2 Docker bootstrap (3 active images only):**
  ```bash
  docker pull opendronemap/odm:3.6.1-gpu
  docker build -f scripts/Dockerfile.region-render -t scene-recon-render:c270950ee59a3ffabeac51a8 scripts/
  docker compose -f tools/fast_viewer/compose.yml up -d --build
  ```
- **Persistent EBS (`/`):**
  - `/home/ubuntu/recon-data/odm-v2-unified/<site>/` — canonical compact deliverables (real files only, **zero symlinks**, `~1.5–2.6 GB/site`, no `.dmap`/`undistorted/` intermediates)
  - `/home/ubuntu/recon-viewer-cache/` — self-contained Recon Viewer v2 cache (`sites/<site>/` + `videos/<site>/`)
  - `/data/geo-resources/` — `DSM/israelDTM.gpkg` and `orthophoto/<Site>.gpkg`
- **Ephemeral NVMe (`/opt/dlami/nvme/`):** Active scratch workspaces (`~35–60 GB/site` peak); prune after promoting passing deliverables to EBS.
- **Resource rules:** Run **at most one** ODM/OpenMVS GPU container at a time (`--docker-memory 110g`). Run long jobs inside `tmux`. Never modify accepted Oct 2026 baselines, LoopMap dirs, `/home/ubuntu/line5`, or `/data/`.

---

## 1. End-to-End From-Scratch Reconstruction (Single Unified Recipe)

One identical code path with **zero site-specific flags** (verified 7-for-7 across Kfar Saba, Psagot, Raba, Kokav, Dvira, Bislah, and Eitan). Typical wall-clock on `g6.4xlarge` (16 vCPU, 1× L4, 121 GB RAM): **`45–75 min`** total.

### Step A — Fetch Raw Flights & Reference Maps from S3

Raw flights live at `s3://line5-localization-evaluation-data-939103584914-eu-north-1-an/Flight logs/Flight 000/<slug>/` (each containing `AvatarS*.mp4`, `gt_*.csv`, `intrinsicK.csv`), reference orthos at `Maps/<Site>.gpkg`, and DTM at `israelDTM.gpkg`:

```bash
BUCKET="s3://line5-localization-evaluation-data-939103584914-eu-north-1-an"
mkdir -p /opt/dlami/nvme/raw/<site> /data/geo-resources/{DSM,orthophoto}
for slug in <flight_slug_1> <flight_slug_2> ...; do
  aws s3 sync "$BUCKET/Flight logs/Flight 000/$slug/" "/opt/dlami/nvme/raw/<site>/$slug/" --exclude "AvatarG*.mp4"
done
aws s3 cp "$BUCKET/israelDTM.gpkg" /data/geo-resources/DSM/israelDTM.gpkg
aws s3 cp "$BUCKET/Maps/<Site>.gpkg" /data/geo-resources/orthophoto/<Site>.gpkg
```

### Step B — Write `mission.json` & Run Stage 0 (Adaptive Selection + `odm_input` Prep)

Copy `docs/profiles/eitan-odm-v1.json` as the template and set `region_id`, `raw_root` (`/opt/dlami/nvme/raw/<site>`), `flight_ids`, `physical_camera_group`, and `runtime_reference.bulk_output_root`. Then run `--stop-after prepare` to execute closed-loop `ORB(1000)+Lowe(0.80)+FMat @ 640px` selection, tracking-verified consolidation, **and** write `<sel_dir>/sparse/odm_input/{images,geo.txt,cameras.json}`:

```bash
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.cli run \
  --mission /opt/dlami/nvme/<site>/mission.json \
  --run /opt/dlami/nvme/<site>/selection_run \
  --stop-after prepare
```

### Step C — Run Stages 1–13 (`scene-recon-odm-v2`)

```bash
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.runner \
  --site <site> \
  --workspace /opt/dlami/nvme/<site> \
  --images-dir /opt/dlami/nvme/<site>/selection_run/sparse/odm_input/images \
  --geo-txt /opt/dlami/nvme/<site>/selection_run/sparse/odm_input/geo.txt \
  --cameras-json /opt/dlami/nvme/<site>/selection_run/sparse/odm_input/cameras.json \
  --raw-flights-dir /opt/dlami/nvme/raw/<site> \
  --reference-ortho-gpkg /data/geo-resources/orthophoto/<Site>.gpkg \
  --reference-dtm-gpkg /data/geo-resources/DSM/israelDTM.gpkg \
  --review-variant odm_v2_unified \
  --review-label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)"
```

- **Resume / partial runs:** Pass `--from-stage <stage> --stop-after <stage>` using:
  `prep`, `sparse`, `selfcal`, `gate`, `geolock`, `undistort`, `dense`, `mesh_ortho`, `calibrate_outputs`, `provenance`, `quality`, `synthetic_flights`, `publish_viewer`.

---

## 2. How to Evaluate a Reconstruction (Quantitative + Visual Rubric)

Run standalone Stage 11 QA anytime:

```bash
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.runner \
  --site <site> --workspace /path/to/ws \
  --images-dir ... --geo-txt ... --cameras-json ... \
  --reference-dtm-gpkg /data/geo-resources/DSM/israelDTM.gpkg \
  --from-stage quality --stop-after quality
```

### Mandatory Automated Gates (`mesh_quality/mesh_quality_report.json` → `unified_regression_gates.passed == true`)

| Gate | Threshold | Catches |
|---|---|---|
| `undistort_border_leak_px` | `== 0` | Unmasked undistortion black bars causing texture shingles |
| `intrinsics_pp_drift_px` | `<= 30.0 px` | Oblique principal-point (`cx`/`cy`) BA gauge drift |
| `max_abs_tangential` | `<= 0.003` | Runaway `p1`/`p2` tangential distortion |
| `per_flight_dtm_z_spread_m` | `< 1.5 m` | Multi-flight vertical split / floating ghost sheets |
| `dense_z_bimodality_frac` | `< 0.01` (`< 1%`) | Double-sheet dense fusion carving flat-field cliffs |
| `fake_edge_shingle_ratio` | Uncorrelated alarm false | Texture strip ringing / shingle artifacts |

### Full Evaluation Artifacts & Healthy Ranges

| Artifact | Healthy Range (7-Site Verified) |
|---|---|
| `stage1_sparse_gate.json` | Registration `>= 98%` (`98.7–100%`), `1` component, `0` sky shots, `0` neg-depth |
| `geolock_4dof_report.json` | `gates.passed == true` (or graceful GPS fallback logged), `max_reproj_delta < 1e-9 px` |
| `mesh_quality/mesh_quality_report.json` | `psnr_db_median` `17–25 dB`, `ground_ncc` `0.44–0.84`, `low_alt_oblique.visible_unseen_pixel_pct_max < 1.5%`, `total_hole_pct` low |
| `calibrated_camera/camera_calibration_report.json` | GT visual lock `87–100%`, median reproj `0.6–0.9 px` |
| Visual checks | Inspect `synthetic_flights/contact-<site>.png`, `mesh_quality/` diagnostic PNGs, and all 4 Recon Viewer v2 tabs (**Ortho** Swipe vs Reference, **Mesh** low-alt oblique & roof edges, **Point cloud** COPC continuity, **Flights** Real-vs-Synthetic sync) |

---

## 3. Recon Viewer v2 (`tools/fast_viewer/`)

Sole supported viewer (legacy `tools/webodm_review/` is retired). Serves `http://localhost:8080/` and `http://localhost:8000/`.

```bash
docker compose -f tools/fast_viewer/compose.yml up -d --build
curl -sf http://127.0.0.1:8080/api/health

# Pack a workspace directly (PMTiles + 3D Tiles 1.1/KTX2 + COPC + shots.geojson + videos)
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.fast_viewer_cli \
  --threads 12 workspace \
  --site <site> --site-label "<Site Name>" \
  --workspace /path/to/ws \
  --variant odm_v2_unified \
  --label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)" \
  --reference-ortho /data/geo-resources/orthophoto/<Site>.gpkg

# Headless Chromium E2E across all packed sites
PLAYWRIGHT_BROWSERS_PATH=/opt/dlami/nvme/fast-viewer-tmp/pw-browsers \
  /opt/dlami/nvme/fast-viewer-tmp/pw-venv/bin/python tools/fast_viewer/verify_e2e.py
```

- Deep links: `http://localhost:8080/#site=<site>&variant=<variant>&view=<ortho|pointcloud|mesh|flights>`.
- Always pass `--entrypoint ""` when running one-off commands inside `recon-fast-viewer:latest`.

---

## 4. Synthetic Flights, Verification & Promotion Checklist

- Standalone video re-render: `tools/synthetic_flights/synthetic_flights.py` (see `tools/synthetic_flights/README.md`).
- [ ] Run unit tests before every commit: `PYTHONPATH=src .venv/bin/python3 -m pytest tests/region/ -q`
- [ ] Confirm `unified_regression_gates.passed == true` (`failed_checks == []`) + visual pass across all 4 viewer tabs
- [ ] Copy compact deliverables (`odm_texturing`, `odm_orthophoto`, `odm_filterpoints/point_cloud.laz`, `synthetic_flights`, `qa`, `mesh_quality_report.json`, `opensfm/{reconstruction,cameras}.json`, `geo.txt`, `logs`) to `/home/ubuntu/recon-data/odm-v2-unified/<site>/` with **zero symlinks**
- [ ] Remove NVMe scratch once promoted to EBS and confirmed live in Recon Viewer v2

## Additional Resources

- Stage 0–13 architecture, E2E timing/RAM profile, 7-site scoreboard, **learned lessons / dead ends not to repeat**, and troubleshooting: [reference.md](reference.md)
- Detailed pipeline engineering reference: `docs/REGION_ODM_V2.md`
- Viewer architecture & cache layout: `tools/fast_viewer/README.md`
