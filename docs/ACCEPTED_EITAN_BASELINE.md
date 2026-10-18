# Accepted Eitan baseline — 2026-10-18

The user accepted the five-flight orthophoto, dense reconstruction and comparison
video as a solid point worth preserving. This is the reference for subsequent
improvements. Its quality acceptance does not certify the older regional
orchestrator: the successful reconstruction used the proven stock ODM recipe
through the recorded audit launchers.

## What is consolidated

- One deterministic regional selector for one or N flights: per-flight quality
  and distance proposals, then pooled geometric redundancy removal to a fixed
  point. The real five-flight run kept 1,588 of 2,149 proposals.
- One physical camera across all five flights. Seeded self-calibration throughout
  sparse reconstruction, rather than fixed lab calibration followed by staged
  repairs. 1,586 cameras registered; 1,578 form the main native component.
- The accepted recipe, commands, source, metrics, coordinate conventions and
  product checksums are recorded. Dense generation preserves the solved cameras.
- The camera-view renderer provides same-frame GT/solved-pose comparisons and a
  synchronized original-versus-mesh MP4.

## Pipeline integration

The public regional runner now dispatches the explicit `region-odm-v1` profile
to supported preparation, sparse, fast, bounded dense and delivery modules.
See [the consolidated procedure](PROVEN_REGION_PIPELINE.md) for commands.
The old `region-mission-v1` profile remains the separate experimental adapter.
The accepted artifact identities below continue to refer to the original run;
new integration certification runs do not replace it automatically.

Cold one-flight and five-flight runs plus interruption/checkpoint/completed-run
resume validation have completed under `eitan-integrated-*` on NVMe. See the
consolidated procedure for measured camera agreement and automatic crop-outline
differences. Full-map visual acceptance of the new rerun remains pending. Do not reintroduce automatic growth or
calibration experiments into this accepted recipe version.

## Frozen recipe

- Native image: `sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121`.
- Historical lab seed SHA256:
  `54e6bafcc5491304d1cabeff5db71c2a499e6c7c35221564f22a45d3363b2347`.
  The dataset's final `cameras.json` is refined; preserve the original seed
  separately for a new sparse run.
- DSPSIFT high quality at 960 pixels; FLANN; 64 GPS neighbors; incremental SfM;
  shared seeded camera optimization enabled throughout; GPS accuracy 0.5 m and
  the recorded rotation-prior file. Do not enable fixed-camera parameters.
- Fast ortho: auto boundary, 5 cm output grid, 16 workers.
- Dense: exact frozen sparse solution, explicit 640×360 depth maps, original
  1920×1080 rectified textures, 40 GiB container cap, 12 workers, Poisson depth 11,
  one-million-vertex mesh budget; no `RefineMesh`. Observed peak cgroup memory
  was 28.3 GiB.
- UTM 36N, local origin `[664598,3492718,0]`. Native topocentric and exported
  UTM-local reconstruction files have different conventions; keep both and
  apply the declared conversion exactly once.

## Accepted artifacts

All paths below are under `/opt/dlami/nvme/eitan_recon/`:

| Artifact | Run/path | Identity |
|---|---|---|
| Selection | `region-runs/eitan-consolidated-five-selection-20261018` | 1,588 frames; exact identities in `rows.json` |
| Accepted fast ortho and solved sparse checkpoint | `region-runs/eitan-consolidated-five-proven-20261018` | Ortho MD5 `9f6de55be15a2046fef3e4735d5d22d5` |
| Dense deliverables | `region-runs/eitan-consolidated-five-proven-dense-20261018/deliverables` | 31,519,911 colored points; 1,708,095 textured mesh faces |
| Dense ortho | Same dense delivery directory | MD5 `301576b2f261de4aca168bae1fee2f12` |
| Real-flight stills/video | `flight-render-20261018/deliverables` | Eitan 4, 109–121 s, 12 s H264 MP4 and same-frame comparisons |

The user likes both reconstruction products. Bounded comparisons do not establish
a clear dense-ortho win; retain the fast ortho as the preferred map rather than
silently replacing it. The dense mesh/cloud and perspective video are additional
accepted inspection products. The visible canopy smoothing/warps remain useful
targets for later improvement.

## Preservation

The operational runs are on ephemeral NVMe. A verified checkpoint is saved on
the persistent disk at:

`/home/ubuntu/eitan-results/20261018-accepted-baseline-v1`

`scripts/preserve-eitan-baseline.py` creates it transactionally, retaining the
complete accepted fast/sparse run (including selected and rectified images),
selection metadata, telemetry/calibration files, original lab seed, dense and
video deliveries, source archive, and the pinned native Docker image. Delivery
symlinks are dereferenced, so copied downloads do not depend on NVMe paths.
Every copied file is SHA256-verified against its source; the Docker image archive
and source archive are hashed and checked. Completion is only asserted by
`PRESERVATION.json` and the final directory rename. Raw full-length videos and
regenerable dense depth caches are not included; raw originals remain on the
geoloc server. This is a persistent-disk checkpoint, not a backup on another
server.

Evidence: `diagnostics/20261018-five-flight-proven-recipe.json`,
`diagnostics/20261018-five-flight-dense.json`, and
`diagnostics/20261018-flight-render.json`.
