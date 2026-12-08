# Georeferencing flip / CE90 non-determinism — investigation & next steps

Status: **EC2 reproduction done (2026-06-28).** Lottery confirmed on controlled harness.
Bruteforce is stable here (3/3 good); full-pipeline validation run in progress. FLANN
reliability levers still open.

## TL;DR

The pipeline at `main@02b95e8` is **non-deterministic**: byte-identical input produces CE90
anywhere from ~9 m (good) to ~200 m (catastrophic "global rotation flip"). The "stable
single-digit baseline" was real but was a *lucky draw* of a ~50/50 process, not a stable
state. Reverting `main` did **not** buy stability (it can't — `02b95e8` flips too). The flip
is the same problem the (now parked) rotation-prior experiment was attacking.

The flip fingerprint: **low reprojection error + high GPS CE90** = the reconstruction is
internally consistent but globally rotated relative to the GPS/world frame.

## Proof (byte-identical input, stock image, same machine)

| run dir | CE90 | le90 | reproj_norm | outcome |
|---|---|---|---|---|
| `20260628040841` (demo, full pipeline) | 195.92 | 15.69 | 0.240 | full flip |
| `20260628043735` (probe 1) | 35.64 | 22.53 | 0.280 | partial flip |
| `20260628050129` (probe 2) | 8.99 | 6.06 | 0.211 | good |
| `20260628051203` (probe 3) | 8.90 | 5.94 | 0.211 | good |

Last week's "good" runs (same recipe, same machine): `20260624182016`=8.88, `20260624193806`=8.85,
`20260625103311`=8.74. The 8.90/8.99 probes reproduce them exactly → the good basin is real.

### Ruled out (these are byte-identical between an 8.85 m run and the 196 m run)
- ODM image: `opendronemap/odm@sha256:365bf752…`, built **2026-04-20** (rolling tag did NOT drift)
- ODM options.json (except trivial `end_with` / `rerun_all` / `project_path`)
- `cameras.json` focal/distortion (focal_x = 1.184540)
- `geo.txt` (md5 `287a48a5…`, position-only)
- selected frames (md5 `8bb5eea8…`, 475 frames)
- same host (laptop, ThinkPad-P16s)

So it is NOT args/image/calibration/geo/selection. It is solver non-determinism.

## Root cause (from the OpenSfM config the runs printed)

- `matcher_type: FLANN` (+ `flann_algorithm: KDTREE`) — approximate NN, randomized
- `processes: 22` — parallel feature extraction/matching → ordering varies run-to-run
- GPU/CUDA feature extraction (DSPSIFT) — another non-determinism source
- `reconstruction_algorithm: incremental` — bootstrap pair chosen from (jittery) match counts
- `align_method: auto`, `align_orientation_prior: vertical` — final GPS alignment; **the flip
  happens here**: for our oblique, near-planar acquisition the recon→world orientation has a
  ~180° ambiguity that `auto` sometimes resolves the wrong way.

**Key principle: determinism ≠ correctness.** Locking the run (e.g. single-thread) makes it
*repeatable* but could lock onto the *flipped* basin. We need determinism AND the good basin.

## Next steps — config-level experiments (no source edits)

All of these are clean ODM CLI flags forwarded through `scripts/run_odm.sh ... -- <flags>`.
Harness: `scripts/experiments/run_variance.sh <label> <N> -- <flags>` (copies a fixed
md5-identical input, runs OpenSfM N×, reports the CE90 distribution + GOOD/FLIP).

Relevant ODM flags (verified against `opendronemap/odm:gpu --help`):
- `--matcher-type {flann,bruteforce,bow}` — default flann. **bruteforce = exhaustive/deterministic** ("very slow but robust").
- `--max-concurrency N` — default 22. `1` ⇒ removes thread non-determinism.
- `--no-gpu` — CPU feature extraction (removes CUDA non-determinism).
- `--sfm-algorithm {incremental,triangulation,planar}` — default incremental. `triangulation`
  anchors to GPS positions+angles (we have positions only → benefit uncertain). `planar` is
  nadir/flat only (poor fit for our oblique camera).

### Results so far (2026-06-28, byte-identical input, stock image)

**Laptop** (ThinkPad-P16s, earlier same day):

| config | runs (CE90) | good/total | takeaway |
|---|---|---|---|
| FLANN (baseline) | 195.92 / 35.64 / 8.99 / 8.90 | 2/4 | the lottery |
| `--matcher-type bruteforce` (conc+GPU kept) | 126.83 / 119.35 / 9.09 | 1/3 | same flip rate as FLANN |
| `--sfm-algorithm triangulation` | 106.18 / 93.42 / 127.59 | 0/3 | strictly worse — no GPS angles |

**EC2** (g6 + L4, controlled harness `run_variance.sh`, 2026-06-28):

Canonical SRC: `runs/20260628075248/odm_input` — `geo.txt` md5 `287a48a5…`, 475 frames,
`matcher_neighbors=64`, `OPTIMIZE_CAMERAS=1`, image digest `sha256:365bf752…`. Identical
copies hardlinked before each run; fingerprints verified.

| config | runs (CE90 m) | le90 | reproj | good/total | run dirs |
|---|---|---|---|---|---|
| FLANN | 49.19 / **5.10** / 47.51 / 44.33 | 1.31–30.5 | 0.18–0.32 | **1/4** | `20260628075718` … `83156` |
| `--matcher-type bruteforce` | **5.28** / **5.26** / **5.13** | 2.27–2.42 | ~0.18 | **3/3** | `20260628083154` … `85450` |

EC2 takeaways:
1. **Lottery is real** — same byte-identical input → 5 m vs ~45–49 m CE90 on FLANN (partial
   flips, not the catastrophic ~200 m laptop case, but clearly different global alignment).
2. **Bruteforce is stable on EC2** (3/3 good) — contradicts laptop 1/3; likely reflects
   `matcher_neighbors=64` + `OPTIMIZE_CAMERAS=1` on the canonical SRC vs older laptop inputs.
   Full-pipeline orthophoto validation pending (not just `--end-with opensfm`).
3. Laptop conclusion "matching is NOT the cause" is **not fully supported on EC2** — bruteforce
   eliminated FLANN variance here. Still worth testing whether cheaper levers suffice.

**Conclusions (merged):**
1. On laptop, bruteforce did not change flip rate → dominant sources were GPU-SIFT / parallel
   threads / incremental bootstrap / `align_method: auto`. On EC2 with current recipe, bruteforce
   alone was sufficient for stable good-basin CE90 in OpenSfM-only probes.
2. Triangulation flips 0/3 *because* it relies on GPS **angles** we don't provide (position-only
   `geo.txt`). Strong evidence that **orientation is the missing constraint** for FLANN flips.
3. Path splits: (a) ship `--matcher-type bruteforce` if full-pipeline QA passes; (b) cheaper FLANN
   tweaks to try first (`--max-concurrency 1`, `--no-gpu`); (c) orientation constraint if FLANN
   must stay fast.

### FLANN reliability levers (ranked)

Goal: keep default FLANN speed but reduce ~45 m partial-flip rate. Not chasing the rare ~200 m
catastrophic case. **`--max-concurrency 1` is not viable** for production (kills throughput).

| lever | cost | hypothesis | status |
|---|---|---|---|
| `--matcher-type bruteforce` | high (matching only) | deterministic match graph → stable align | **3/3 good EC2**; full ortho QA in progress |
| **CE90 gate + FLANN retry** | 1× extra run when unlucky (~75% of the time?) | operational: cheap default, bruteforce only on flip | not implemented |
| **default bruteforce, FLANN for dev** | policy | ship reliability, accept match-time cost | leading candidate if ortho passes |
| `--max-concurrency 4` (not 1) | modest | partial thread-ordering reduction | untested |
| `--no-gpu` | medium | CUDA SIFT variance | untested; don't combine with full concurrency cut |
| `--sfm-algorithm triangulation` | low | GPS-anchored orientation | 0/3 laptop — needs angles |
| orientation prior / `align_method` override | source change | pin ~180° ambiguity without touching concurrency | parked rotation-prior branch |

**Practical recommendation:** don't fight FLANN concurrency. Either (a) ship bruteforce as the
default matcher if full-pipeline QA looks good, or (b) add a post-OpenSfM CE90 check that
re-runs with bruteforce when CE90 > 15 m. The orientation constraint is the real long-term fix
for FLANN speed, but it's source work.

### Experiment plan (ranked; run when resuming)

1. **Exp A — brute-force matcher.** `run_variance.sh bruteforce 3 -- --matcher-type bruteforce`
   Hypothesis: removes the FLANN match-graph lottery → tighter variance, maybe no flips.
   Likely to help; uncertain it fully eliminates flips (BA/thread residual remains).

2. **Exp B — full determinism.** `run_variance.sh single 2 -- --matcher-type bruteforce --max-concurrency 1 --no-gpu`
   Hypothesis: bit-reproducible runs (high confidence). Then check WHICH basin it locks onto.
   Slow (single-thread). Determinism proof, not a correctness guarantee.

3. **Exp C — GPS-anchored SfM (best shot at fixing the flip).**
   `run_variance.sh triangulate 3 -- --sfm-algorithm triangulation`
   Hypothesis: anchoring structure to the GPS track + vertical prior pins global orientation,
   killing the flip. Biggest upside for *correctness*. Risk: triangulation wants camera angles
   and we ship position-only `geo.txt`; if it underperforms, that's evidence the orientation
   prior is genuinely required.

4. **Exp D — combine** the winning determinism lever with the winning correctness lever.

Decision logic:
- If a config makes runs deterministic AND lands in the good basin (≥5/5 single-digit CE90) → ship it on `main` (pure flag change in `run_odm.sh` defaults).
- If deterministic-but-flipped → the orientation is the problem; revisit the parked
  rotation-prior experiment (done correctly) or an `align_method`/orientation_prior config
  override (the source-ish path we deferred).

## Repo / worktree state (as of lock-in)

| worktree | branch | commit | purpose |
|---|---|---|---|
| `main` | `main` | `02b95e8` | clean stable baseline (stock image, position-only geo) |
| `flip-determinism` | `investigate/flip-determinism` | off `02b95e8` | **this investigation** (config experiments) |
| `rotation-prior-experiment` | `experiment/rotation-prior` | `6e52ff5` | parked C++ BA rotation prior (submodule `rotation-prior-patch` @ `3b44c559`; transpose bug fixed + C++-unit-tested, but never recovered single-digit CE90) |
| `betzalel-improve-keyframe-selection` | `betzalel/improve_keyframe_selection` | `02b95e8` | untouched |
| `betzalel-speedups` | `betzalel/speedups` | `528a7c9` | untouched |

Nothing pushed; all local and reversible. The rotation-prior root-cause writeup lives at
`docs/FINDINGS.md` on the `experiment/rotation-prior` branch (dropped from `main` intentionally).

## How to run

```bash
cd /path/to/scene-reconstruction

# Variance harness (OpenSfM-only, ~9 min/run FLANN)
SRC=/data/odm-results/0088_20260122_eitan_1/runs/20260628075248/odm_input \
  ./scripts/experiments/run_variance.sh bruteforce 3 -- --matcher-type bruteforce

# Full pipeline — best-known recipe + bruteforce
OPTIMIZE_CAMERAS=1 ./scripts/run_odm.sh 0088_20260122_eitan_1 --run 20260628075248 -- \
  --auto-boundary --gps-accuracy 3 --fast-orthophoto --matcher-type bruteforce
```

**Effective args** (what actually hits ODM after `run_odm.sh` wiring):

| source | flag |
|---|---|
| you | `--auto-boundary --gps-accuracy 3 --fast-orthophoto --matcher-type bruteforce` |
| `run_odm.sh` auto | `--matcher-neighbors 64` (from `odm_options.json`) |
| `run_odm.sh` auto | `--cameras …/cameras.json` |
| `OPTIMIZE_CAMERAS=1` | no `--use-fixed-camera-params` (seeded self-cal) |
| default | `--feature-quality high` (ODM default; do not use `ultra`) |

Good vs flip is judged by CE90 (<15 m = good) with low reprojection confirming the flip
signature. Each OpenSfM-only run is ~9 min on FLANN; brute-force / single-concurrency are
substantially slower — budget accordingly.

## Gotchas
- **`unset ODM_IMAGE` is not needed on stock `docker-compose.yml`** — the ODM service hardcodes
  `image: opendronemap/odm:gpu`; nothing reads `ODM_IMAGE`. That env var only mattered on laptop
  worktrees that overrode the image (e.g. `odm-osfm:rotprior`). Safe to drop from run commands here.
- `opendronemap/odm:gpu` is a rolling tag; pin/record the digest (`sha256:365bf752…`) if you
  need exact reproducibility later.
- The `SRC` input dir (`runs/20260628075248/odm_input` on EC2; `runs/20260628040841/odm_input` on
  laptop) is the md5-identical reference; if it gets cleaned, rebuild:
  `./scripts/build.sh 0088_20260122_eitan_1 --select-only --terrain-gpkg /geo/DSM/israelDTM.gpkg --ray-grid 48 27`
