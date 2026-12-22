# AGENTS.md

Orientation for an agent waking up in this repo — especially on a fresh EC2 box.
For step-by-step operational commands, see `.cursor/skills/scene-reconstruction/SKILL.md`
and `docs/REGION_ODM_V2.md`.

## Current Supported Workflow — Single Unified Recipe (`region-odm-v2`)

The **Single Unified Recipe (`region-odm-v2`)** is verified **7-for-7 from scratch** with
zero site-specific flags across **Kfar Saba, Psagot, Raba, Kokav, Dvira, Bislah, and Eitan**
(no rotation priors, no SCAN constraints, no depth-cap hacks).

- **Stage 0 (Adaptive Keyframe Selection + `odm_input` Preparation):**
  `src/scene_recon/region/{selection,consolidation,odm}.py` (`scene-recon-region run ... --stop-after prepare`; copy `docs/profiles/eitan-odm-v1.json` as the `mission.json` template).
- **Stages 1–13 (Hardened SfM/BA, Geo-Lock, `1280 px` Monolithic Dense + Graph-Cut `ReconstructMesh` + GPU `RefineMesh L1`, 2D Border-Masked `4K` Texturing, GPU LK GT Refinement, QA, Synthetic Flights, Recon Viewer v2 Publish):**
  `src/scene_recon/region/odm_v2/` (`scene-recon-odm-v2` / `python -m scene_recon.region.odm_v2.runner`).
- **Recon Viewer v2 (sole supported viewer — part of this repo):**
  `tools/fast_viewer/` (`docker compose -f tools/fast_viewer/compose.yml up -d --build`,
  serving `http://localhost:8080/` and `http://localhost:8000/`). Legacy `tools/webodm_review/`
  and WebODM Django publishing are **retired**.
- **GPU Synthetic Flights:** `tools/synthetic_flights/synthetic_flights.py`.
- **Unit tests:** `PYTHONPATH=src .venv/bin/python3 -m pytest tests/region/ -q`.

### Active Docker Images (3 Only — Fresh EC2 Bootstrap)
```bash
docker pull opendronemap/odm:3.6.1-gpu
docker build -f scripts/Dockerfile.region-render -t scene-recon-render:c270950ee59a3ffabeac51a8 scripts/
docker compose -f tools/fast_viewer/compose.yml up -d --build
```
1. `opendronemap/odm:3.6.1-gpu` — stock ODM/OpenSfM/OpenMVS + PDAL 2.9 (`/code/SuperBuild/install/bin/pdal`).
2. `scene-recon-render:c270950ee59a3ffabeac51a8` — ModernGL/EGL GPU datacost, radiometric norm, flythrough QA & synthetic flight videos (`scripts/Dockerfile.region-render`).
3. `recon-fast-viewer:latest` — Recon Viewer v2 (Nginx + FastAPI + PMTiles + 3D Tiles 1.1/KTX2 packer).

---

## Where Data Lives (EC2 Disk Layout)

| What | Path | Notes |
|---|---|---|
| Canonical 7-site compact deliverables | `/home/ubuntu/recon-data/odm-v2-unified/<site>/` | Persistent EBS, real files only (**zero symlinks**), no `.dmap`/`undistorted/` intermediates |
| Recon Viewer v2 streaming cache | `/home/ubuntu/recon-viewer-cache/` | Self-contained (`sites/<site>/` PMTiles + 3D Tiles + COPC + `shots.geojson`, `videos/<site>/`) |
| DTM & Reference Orthophotos | `/data/geo-resources/{DSM/israelDTM.gpkg,orthophoto/*.gpkg}` | Required for Stage 5 Geo-Lock, Stage 3/11 DTM Z-checks, and Viewer Reference overlay |
| Ephemeral scratch workspaces | `/opt/dlami/nvme/` | Fast NVMe scratch during active runs; prune once passing deliverables are promoted to EBS |

**Protected directories (do not modify or delete):**
- Accepted Oct 2026 baselines (`/home/ubuntu/eitan-results`, `/home/ubuntu/recon-data/*-e2e-20261019`)
- LoopMap artifacts (`/home/ubuntu/loopmap*`, `/home/ubuntu/recon-data/loopmap-*`)
- `/home/ubuntu/line5` and `/data/`

---

## Quick Commands

```bash
# 1. Start / rebuild Recon Viewer v2 (:8080 & :8000)
docker compose -f tools/fast_viewer/compose.yml up -d --build
curl -sf http://127.0.0.1:8080/api/health

# 2. Stage 0 — Adaptive keyframe selection + tracking-verified consolidation + odm_input prep
#    (copy docs/profiles/eitan-odm-v1.json as the mission.json template)
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.cli run \
  --mission /opt/dlami/nvme/<site>/mission.json \
  --run /opt/dlami/nvme/<site>/selection_run \
  --stop-after prepare

# 3. Stages 1–13 — Unified ODM v2 reconstruction + QA + flights + viewer publish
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

# 4. Pack any workspace directly into Recon Viewer v2 (PMTiles + 3D Tiles + COPC + shots + videos)
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.fast_viewer_cli \
  --threads 12 workspace \
  --site <site> --site-label "<Site Name>" \
  --workspace /path/to/ws \
  --variant odm_v2_unified \
  --label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)" \
  --reference-ortho /data/geo-resources/orthophoto/<Site>.gpkg

# 5. Run unit tests
PYTHONPATH=src .venv/bin/python3 -m pytest tests/region/ -q
```

---

## Hard-Won Pipeline Invariants (Do Not Regress)

1. **One GPU ODM container at a time (`--docker-memory 110g`)**: monolithic `1280 px` OpenMVS fusion peaks at `46–97 GB` RAM for `1,100–1,865` shots.
2. **Stock ODM OpenSfM masking bug**: `opensfm/masking.py:63` inside `opendronemap/odm:3.6.1-gpu` returns `True` unconditionally. Feature filtering must happen via the parallel post-detection `.features.npz` filter (TL/TR propeller corners + top 12% horizon).
3. **5 Automated Stage 11 Regression QA Gates (`mesh_quality_report.json`)**:
   - `undistort_border_leak_px == 0` (exact 2D curved undistort mask with `10 px` erosion + 4-edge feather ramp in both `texrecon_datacost.py` and `radiometric_norm.py`)
   - `intrinsics_pp_drift_px <= 30.0 px` and `max_abs_tangential <= 0.003` (regularized BA priors + sensor-center anchor + `precal` fallback)
   - `per_flight_dtm_z_spread_m < 1.5 m` (with auto Stage 2 vertical-GPS rescue re-BA)
   - `dense_z_bimodality_frac < 0.01` (`< 1%`)
   - `fake_edge_shingle_ratio` uncorrelated alarm false
4. **Locked Phase 3 refinement**: monolithic GPU `RefineMesh L1` (`--refine-mode l1`) is the verified optimum; tiled L0 creates visible seam creases and hurts ground NCC/PSNR.
5. **Docker entrypoint gotcha**: `recon-fast-viewer:latest` starts Nginx+Uvicorn by default; always pass `--entrypoint ""` when running one-off tools inside it.

---

## AWS / EC2 Specifics

- **S3 bucket:** `s3://line5-localization-evaluation-data-939103584914-eu-north-1-an` (raw flights under `Flight logs/`, reference orthos under `Maps/`, DTM at `israelDTM.gpkg`).
- **IAM role:** `scripts/launch-ec2.sh` attaches `l5-localization-evaluation-data-rw`, so `aws s3 ...` works via IMDS without SSO login. Fallback SSO uses `sso_region = us-east-1` with profile `region = eu-north-1` (`aws sso login --profile bfialkoff --no-browser`).
- **Instance tagging:** An account-wide `ec2-vcpu-limiter` Lambda **auto-stops any instance without an `owner` tag** or exceeding budget (`owner=betzalel`: 24 vCPU / 1 GPU; `g6.4xlarge` = 16 vCPU). `scripts/launch-ec2.sh` sets `owner=betzalel` automatically.
- **Helper scripts:** `scripts/launch-ec2.sh`, `scripts/terminate-ec2.sh`, `scripts/allow-my-ip.sh`, `scripts/fetch-data.sh`.
- **Long runs:** Run inside `tmux` so jobs survive SSH disconnects. Terminate the GPU box when idle.

---

## Legacy Workflows (Git History Only)

Historical Oct 2026 `region-odm-v1` and June 2026 single-flight docs were pruned from `docs/` and remain available in git tags `accepted-eitan-20261018-v1` and `eitan-region-odm-v1-20261018`. Use `region-odm-v2` for all new work.
