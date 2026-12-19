# Scene Reconstruction

## Latest verified pipeline & tooling (`region-odm-v2`, 2026-12-13)

- **Repaired ODM v2 (`src/scene_recon/region/odm_v2/`, `scene-recon-odm-v2`)** — site-agnostic, from-scratch multi-flight pipeline on stock `opendronemap/odm:3.6.1-gpu` (`1920 px` RootSIFT + 64-center SIFT-VLAD + roll-flip repair guard + two-stage self-calibrated Brown BA + `960 px` GPU OpenMVS dense + `5 cm` ortho), verified 3-for-3 across Dvira, Eitan, and Bislah. See [docs/REGION_ODM_V2.md](docs/REGION_ODM_V2.md) and [tools/odm_v2/README.md](tools/odm_v2/README.md).
- **Synthetic Flights CLI (`tools/synthetic_flights/`)** — reusable GPU ModernGL/EGL flight video generator supporting frame-locked Real vs. Synthetic side-by-side (`--gt-video`), lowered-altitude terrain-safe GT tracks, and novel trajectories. See [tools/synthetic_flights/README.md](tools/synthetic_flights/README.md).
- **Recon Viewer v2 (`tools/fast_viewer/`, `scene-recon-viewer-pack`)** — sole supported high-performance review viewer on `:8080` & `:8000` (PMTiles 2D Ortho + Swipe, OGC 3D Tiles 1.1 + KTX2 Textured Mesh, Native EPT/COPC Point Cloud with EDL, and `Flights` tab with synced 2D minimap). The legacy WebODM review wrapper (`tools/webodm_review/`) is retired. See [tools/fast_viewer/README.md](tools/fast_viewer/README.md).

---

Start with [the supported main workflow](docs/MAIN_WORKFLOW.md) for fresh-machine
setup, one/N-flight reconstruction, optional real-versus-rendered video, and
verified durable checkpoints. The [main consolidation receipt](docs/MAIN_CONSOLIDATION_20261018.md)
records validation and the preserved release.

The accepted recipe is now available through the normal regional runner using
`docs/profiles/eitan-odm-v1.json` (one or N flights). See
[the consolidated procedure](docs/PROVEN_REGION_PIPELINE.md) for commands,
checkpoint/resume behavior and validation status, and
[the preserved accepted baseline](docs/ACCEPTED_EITAN_BASELINE.md) for the frozen
result. The older `eitan-region-v1.json` selects a different experimental engine.

Legacy manual two-step pipeline: **build** (score all frames → select keyframes → ODM layout) then **odm** (stock OpenDroneMap).

See [docs/PLAN.md](docs/PLAN.md) and [docs/BUILDER.md](docs/BUILDER.md).

## Legacy quick start

```bash
cp .env.example .env   # set DATA_ROOT
# datum at $DATA_ROOT/raw/{slug}/

docker compose build
./scripts/build.sh /home/you/s3/raw/0088_20260122_eitan_1
# or slug shorthand:
./scripts/build.sh 0088_20260122_eitan_1

./scripts/run_odm.sh 0088_20260122_eitan_1 -- --fast-orthophoto
```

Builder scores **every** pose frame once per slug (cached at `odm-results/{slug}/candidates_scored.csv`), then writes timestamped runs under `odm-results/{slug}/runs/{ts}/`. Selection uses path-walk connectivity and fails the build if health checks do not pass. Re-select without re-scoring:

```bash
./scripts/build.sh 0088_20260122_eitan_1 --select-only
./scripts/run_odm.sh 0088_20260122_eitan_1 -- --fast-orthophoto
```

Output images are `{FrameNumber:06d}.png`.

## File ownership

Containers run as your host user (`HOST_UID`/`HOST_GID`). Always use `./scripts/build.sh` and `./scripts/run_odm.sh`.

```bash
./scripts/clean-root-artifacts.sh   # if old root-owned .venv in repo
sudo chown -R "$(id -u):$(id -g)" "$DATA_ROOT/odm-results"  # if needed once
```
