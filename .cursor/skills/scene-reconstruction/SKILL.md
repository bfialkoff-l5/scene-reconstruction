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

## Environment & Storage Layout

- **Python:** Always run with `PYTHONPATH=/home/ubuntu/scene-reconstruction/src /home/ubuntu/scene-reconstruction/.venv/bin/python3`.
- **Active Docker images (3 only):**
  - `opendronemap/odm:3.6.1-gpu` — SfM, OpenMVS dense/mesh/texture, PDAL 2.9 (`writers.copc`)
  - `scene-recon-render:c270950ee59a3ffabeac51a8` — ModernGL/EGL GPU flythrough QA & synthetic flight videos
  - `recon-fast-viewer:latest` — Recon Viewer v2 (`tools/fast_viewer/`, ports `127.0.0.1:8080` & `127.0.0.1:8000`)
- **Persistent storage (EBS `/`):**
  - `/home/ubuntu/recon-data/odm-v2-unified/<site>/` — canonical compact deliverables (real files only, **zero symlinks**, no `.dmap`/`undistorted/` intermediates)
  - `/home/ubuntu/recon-viewer-cache/` — self-contained Recon Viewer v2 streaming cache (`sites/<site>/` + `videos/<site>/`)
  - `/data/geo-resources/` — `DSM/israelDTM.gpkg` and `orthophoto/<Site>.gpkg` reference maps
- **Temporary scratch (ephemeral NVMe):** `/opt/dlami/nvme/` — use for active reconstruction workspaces; prune after promoting passing deliverables to EBS.
- **Resource rules:** Run **at most one** ODM/OpenMVS GPU container at a time (`--docker-memory 110g`). Preserve accepted baselines untouched.

---

## 1. Full From-Scratch Reconstruction (Single Unified Recipe)

One identical code path with zero site-specific flags (verified 7-for-7 across Kfar Saba, Psagot, Raba, Kokav, Dvira, Bislah, and Eitan).

### Step A — Stage 0: Adaptive Keyframe Selection & Tracking-Verified Consolidation

Produces `<sel_dir>/sparse/odm_input/{images,geo.txt,cameras.json}` using closed-loop `ORB(1000)+Lowe(0.80)+FMat @ 640px` lookahead (`d_min = max(1.8, 0.025*AGL)`, `d_max = min(6.5, 0.085*AGL)`, `Δθ_max = 8°`, `max_images = 2400`):

```bash
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.cli run \
  --mission /path/to/mission.json \
  --run /opt/dlami/nvme/<site>/selection_run \
  --stop-after selection
```

### Step B — Stages 1–13: Unified ODM v2 Pipeline (`scene-recon-odm-v2`)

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

- All unified defaults are baked into `runner.py`: `sift_peak_threshold=0.035`, `feature_min_frames=12000`, post-detect propeller/top-12% feature filter, regularized BA priors, per-flight DTM Z-coherence check, `--depthmap-resolution 1280`, `--sub-scene-area 0`, `--pc-filter 15.0`, `--mesh-method openmvs_graphcut`, `--refine-mode l1`, 2D curved undistort border mask + Pass-4 unseen fill, Stage 8d border-masked ortho, Stage 11 QA, Stage 12 synthetic flights, Stage 13 Recon Viewer v2 publish.
- **Resume / partial runs:** Pass `--from-stage <stage> --stop-after <stage>` using:
  `prep`, `sparse`, `selfcal`, `gate`, `geolock`, `undistort`, `dense`, `mesh_ortho`, `calibrate_outputs`, `provenance`, `quality`, `synthetic_flights`, `publish_viewer`.

---

## 2. Quality Metrics & Automated Regression Gates (Stage 11)

Run standalone QA on any workspace:

```bash
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.runner \
  --site <site> --workspace /path/to/ws \
  --images-dir ... --geo-txt ... --cameras-json ... \
  --reference-dtm-gpkg /data/geo-resources/DSM/israelDTM.gpkg \
  --from-stage quality --stop-after quality
```

Primary output: `<workspace>/mesh_quality/mesh_quality_report.json` (plus diagnostic map PNG and GPU flythrough contact sheet).

### Mandatory Automated Gates (`unified_regression_gates.passed == true`)

| Gate | Threshold | Catches |
|---|---|---|
| `undistort_border_leak_px` | `== 0` | Unmasked undistortion black bars causing texture shingles |
| `intrinsics_pp_drift_px` | `<= 30.0 px` | Oblique principal-point (`cx`/`cy`) BA gauge drift |
| `max_abs_tangential` | `<= 0.003` | Runaway `p1`/`p2` tangential distortion |
| `per_flight_dtm_z_spread_m` | `< 1.5 m` | Multi-flight vertical split / floating ghost sheets |
| `dense_z_bimodality_frac` | `< 0.01` (`< 1%`) | Double-sheet dense fusion carving flat-field cliffs |
| `fake_edge_shingle_ratio` | Uncorrelated alarm false | Texture strip ringing / shingle artifacts |

Also inspect:
- `flythrough.keyframes_real_vs_rendered`: `psnr_db_median`, `ground_ncc`, `ground_tenengrad_retention_pct`
- `flythrough.low_alt_oblique`: `interior_hole_pct_max`, `visible_unseen_pixel_pct_max`
- `meshes.textured_3d.holes`: `total_hole_pct`, `physical_largest_hole_m2`
- `stage1_sparse_gate.json`: registration %, component count (`1`), `n_sky_pointing_shots` (`0`)

---

## 3. Recon Viewer v2 (`tools/fast_viewer/`)

Recon Viewer v2 is the **sole supported viewer** (legacy `tools/webodm_review/` is retired). It runs as one self-contained Nginx + FastAPI container serving `http://localhost:8080/` and `http://localhost:8000/`.

```bash
# Start or rebuild container
docker compose -f tools/fast_viewer/compose.yml up -d --build

# Health & live catalog check
curl -sf http://127.0.0.1:8080/api/health
curl -sf http://127.0.0.1:8080/api/catalog | python3 -m json.tool | head -n 40

# Pack a workspace directly (PMTiles + 3D Tiles 1.1/KTX2 + COPC + shots + videos)
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.fast_viewer_cli \
  --threads 12 workspace \
  --site <site> --site-label "<Site Name>" \
  --workspace /path/to/ws \
  --variant odm_v2_unified \
  --label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)" \
  --reference-ortho /data/geo-resources/orthophoto/<Site>.gpkg

# Run headless Chromium E2E check across all packed sites
PLAYWRIGHT_BROWSERS_PATH=/opt/dlami/nvme/fast-viewer-tmp/pw-browsers \
  /opt/dlami/nvme/fast-viewer-tmp/pw-venv/bin/python tools/fast_viewer/verify_e2e.py
```

- Viewer deep links: `http://localhost:8080/#site=<site>&variant=<variant>&view=<ortho|pointcloud|mesh|flights>`.
- Display labels containing standalone `4K` automatically expand to `<N>×4K` from `odm_texturing/`.
- When calling `docker run ... recon-fast-viewer:latest` manually, always pass `--entrypoint ""` (default entrypoint starts Nginx+Uvicorn).

---

## 4. Synthetic Flight Videos (`tools/synthetic_flights/`)

Stage 12 renders automatically (`gt_original` 30 s frame-locked Real-vs-Synthetic side-by-side + `novel_crosshatch` 120 s Low–Med–High AGL crosshatch). For standalone re-renders:

```bash
PYTHONPATH=src .venv/bin/python3 tools/synthetic_flights/synthetic_flights.py \
  --site <site> --site-label "<Site Name>" \
  --odm-dir /path/to/ws/odm_input \
  --gt-csv /path/to/calibrated_camera/gt_<stream>.refined.csv \
  --gt-video /path/to/<stream>.mp4 \
  --output-dir /home/ubuntu/recon-viewer-cache/videos/<site> \
  --catalog-out /home/ubuntu/recon-viewer-cache/videos/<site>/<site>-videos.json \
  --contact-sheet /path/to/contact-<site>.png
```

---

## 5. Verification, Compact Promotion & Cleanup Checklist

- [ ] Run unit tests before every commit: `PYTHONPATH=src .venv/bin/python3 -m pytest tests/region/ -q`
- [ ] Confirm `mesh_quality_report.json` passes all `unified_regression_gates` (`failed_checks == []`)
- [ ] Visually inspect 1:1 orthophoto, low-alt renders, and synthetic flight contact sheet
- [ ] Copy only compact deliverables (`odm_texturing`, `odm_orthophoto`, `odm_filterpoints/point_cloud.laz`, `synthetic_flights`, `qa`, `mesh_quality_report.json`, `opensfm/{reconstruction,cameras}.json`, `geo.txt`, `logs`) to `/home/ubuntu/recon-data/odm-v2-unified/<site>/` with **zero symlinks**
- [ ] Verify site loads cleanly in Recon Viewer v2 (`Ortho`, `Point cloud`, `Mesh`, `Flights`) and remove NVMe scratch once promoted

## Additional Resources

- Full Stage 0–13 architecture, 7-site verified scoreboard, and troubleshooting: [reference.md](reference.md)
- Detailed pipeline engineering doc: `docs/REGION_ODM_V2.md`
- Viewer architecture & packing details: `tools/fast_viewer/README.md`
