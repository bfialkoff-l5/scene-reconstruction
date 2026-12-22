# scene-reconstruction

End-to-end multi-flight aerial photogrammetry pipeline (**Single Unified Recipe / `region-odm-v2`**), automated 3D quality & flythrough QA, GPU synthetic flight rendering, and **Recon Viewer v2** (built into this repository at `tools/fast_viewer/`).

Verified **7-for-7 from scratch** with one identical code path and **zero site-specific flags** across **Kfar Saba**, **Psagot**, **Raba**, **Kokav**, **Dvira**, **Bislah**, and **Eitan**.

## What Is Included

| Component | Location | Role |
|---|---|---|
| **Stage 0 — Adaptive Keyframe Selection** | `src/scene_recon/region/selection.py`, `consolidation.py` | Closed-loop `ORB + Lowe + FMat @ 640px` lookahead selection & tracking-verified consolidation (`scene-recon-region`) |
| **Stages 1–13 — Unified ODM v2 Pipeline** | `src/scene_recon/region/odm_v2/` | Stock `opendronemap/odm:3.6.1-gpu` + lossless GPU/C++ SfM, regularized self-cal BA, 4-DOF Geo-Lock, monolithic `1280 px` OpenMVS + Graph-Cut `ReconstructMesh` + GPU `RefineMesh L1`, 2D undistort border-masked `4K` texturing, GPU LK GT pose refinement (`scene-recon-odm-v2`) |
| **Quality & Regression QA (Stage 11)** | `src/scene_recon/region/odm_v2/mesh_quality.py`, `flythrough_quality.py` | 3D hole/canopy/DTM QA, GPU flythrough PSNR/NCC/Tenengrad/unseen metrics, and **5 automated regression gates** |
| **GPU Synthetic Flights (Stage 12)** | `tools/synthetic_flights/` | ModernGL/EGL renderer for frame-locked Real-vs-Synthetic side-by-side video + novel Low–Med–High AGL crosshatch video |
| **Recon Viewer v2 (Stage 13)** | `tools/fast_viewer/` | Self-contained Nginx + FastAPI viewer (`:8080` & `:8000`) streaming WebP PMTiles orthos, OGC 3D Tiles 1.1 (`Meshopt + KTX2`), native COPC point clouds, and synchronized synthetic flights (`scene-recon-viewer-pack`) |
| **Agent Project Skill** | `.cursor/skills/scene-reconstruction/SKILL.md` | Concise operational runbook for reconstructions, metrics, and Recon Viewer v2 |

---

## Quick Start

### 1. Start Recon Viewer v2 (`tools/fast_viewer/`)

```bash
docker compose -f tools/fast_viewer/compose.yml up -d --build
# Open http://localhost:8080/  (also bound on http://localhost:8000/)
curl -sf http://127.0.0.1:8080/api/health
```

Pack any workspace directly into the viewer (PMTiles + 3D Tiles 1.1/KTX2 + COPC point cloud + camera shots + videos):

```bash
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.fast_viewer_cli \
  --threads 12 workspace \
  --site <site> --site-label "<Site Name>" \
  --workspace /path/to/ws \
  --variant odm_v2_unified \
  --label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)" \
  --reference-ortho /data/geo-resources/orthophoto/<Site>.gpkg
```

### 2. Run a Full From-Scratch Reconstruction (Stages 0 → 13)

```bash
# Stage 0 — Adaptive keyframe selection + tracking-verified consolidation
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.cli run \
  --mission /path/to/mission.json \
  --run /opt/dlami/nvme/<site>/selection_run \
  --stop-after selection

# Stages 1–13 — Unified ODM v2 reconstruction, QA, synthetic flights & viewer publish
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

Resume or run any subset of stages with `--from-stage <stage> --stop-after <stage>`:
`prep`, `sparse`, `selfcal`, `gate`, `geolock`, `undistort`, `dense`, `mesh_ortho`, `calibrate_outputs`, `provenance`, `quality`, `synthetic_flights`, `publish_viewer`.

### 3. Run Quality Metrics & Unit Tests

```bash
# Standalone Stage 11 quality & 5-gate regression check
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.runner \
  --site <site> --workspace /path/to/ws \
  --images-dir ... --geo-txt ... --cameras-json ... \
  --reference-dtm-gpkg /data/geo-resources/DSM/israelDTM.gpkg \
  --from-stage quality --stop-after quality

# Unit test suite
PYTHONPATH=src .venv/bin/python3 -m pytest tests/region/ -q
```

---

## Verified 7-Site Unified Scoreboard (`odm-v2-unified`)

All 7 sites pass **5/5 automated regression QA gates** (`0 px` undistort border leak, PP drift `<= 30 px`, per-flight DTM Z-spread `< 1.5 m`, dense Z-bimodality `< 1%`, zero shingle artifacts):

| Site | Registration | PSNR (dB) | Ground NCC | PP Drift (px) | Z-Spread (m) | Bimodality | Low-Alt Unseen Max | Atlases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kfar Saba** | `1790/1794` (99.8%) | 20.25 | 0.443 | 21.7 | 0.081 | 0.027% | 0.007% | 20×4K |
| **Psagot** | `1771/1786` (99.2%) | 18.04 | 0.545 | 3.2 | 0.355 | 0.707% | 0.006% | 32×4K |
| **Raba** | `1112/1127` (98.7%) | 19.57 | 0.736 | 5.5 | 0.174 | 0.102% | 0.173% | 30×4K |
| **Kokav** | `1417/1433` (98.9%) | 22.62 | 0.807 | 2.8 | 0.167 | 0.399% | 0.064% | 27×4K |
| **Dvira** | `1567/1567` (100.0%) | 19.32 | 0.651 | 6.8 | 0.463 | 0.413% | 1.364% | 14×4K |
| **Bislah** | `1727/1748` (98.8%) | 24.92 | 0.719 | 4.7 | 0.127 | 0.010% | 0.001% | 29×4K |
| **Eitan** | `1533/1538` (99.7%) | 17.35 | 0.837 | 4.4 | 0.620 | 0.191% | 0.965% | 23×4K |

---

## Documentation Index

### Active Documentation
- [`AGENTS.md`](AGENTS.md) — Orientation, EC2 environment, disk layout, and agent guardrails
- [`.cursor/skills/scene-reconstruction/SKILL.md`](.cursor/skills/scene-reconstruction/SKILL.md) — Operational runbook skill (workflows, metrics, viewer, cleanup)
- [`docs/REGION_ODM_V2.md`](docs/REGION_ODM_V2.md) — Full Single Unified Recipe engineering reference, CLI flags, and cross-site benchmarks
- [`tools/fast_viewer/README.md`](tools/fast_viewer/README.md) — Recon Viewer v2 architecture, packing, and headless E2E verification
- [`tools/synthetic_flights/README.md`](tools/synthetic_flights/README.md) — GPU synthetic flight & Real-vs-Synthetic video renderer
- [`tools/odm_v2/README.md`](tools/odm_v2/README.md) — Thin host CLI wrapper overview

### Historical / Legacy References
- Legacy single-flight Docker workflow (`scripts/build.sh` + `scripts/run_odm.sh`): [`docs/BUILDER.md`](docs/BUILDER.md), [`docs/PLAN.md`](docs/PLAN.md)
- Legacy Oct 2026 `region-odm-v1` baseline & consolidation receipts: [`docs/MAIN_WORKFLOW.md`](docs/MAIN_WORKFLOW.md), [`docs/PROVEN_REGION_PIPELINE.md`](docs/PROVEN_REGION_PIPELINE.md), [`docs/ACCEPTED_EITAN_BASELINE.md`](docs/ACCEPTED_EITAN_BASELINE.md)
