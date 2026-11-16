# Experimental dense-cloud recovery and surface selection

These optional adapters do not change the supported region workflow. Current
experiment receipts and comparisons are in `scan-improvements-20261116` beside
this worktree. No new policy is promoted automatically.

`python -m scene_recon.region.depth_consensus` accepts `--raw`, `--native`,
`--mesh`, `--depths`, and `--output`. All input paths are explicit. `--native`
must be the native visibility-filtered cloud **before** the ODM statistical
filter, so downstream processing applies that filter once in all arms.

The initial prototype uses 2m XY / 0.5m Z support voxels, at least five original
raw points, missing native support within 1m, and at least 1m separation from
the existing mesh. Existing mesh heights use barycentric interpolation on its
actual triangles; unresolved queries stay missing. A centroid-tree search can
miss long triangles; it does not fill holes with an invented triangulation.

Each candidate and existing-surface hypothesis is projected into the saved
native camera-Z depth maps, using their actual K/R/C and depth dimensions.
Only paired positive, finite, smooth four-neighbor samples vote. Three distinct
flights must endorse the candidate, each with at least three maps, majority
agreement within 2% relative camera Z, and a one-degree agreeing-direction
witness. Three flights are required because PLY lacks exact source camera IDs.
Flights receive equal weight. The candidate needs a 0.20 agreement advantage
over the existing surface, and no eligible flight can have majority free-space
contradictions. Shared calibration and estimation neighbors can correlate these
votes; flight separation does not make them independent surveyed evidence.

Multiple candidate layers are resolved by consensus margin; near ties remain
unchanged. At least three adjacent cells must corroborate spatial support with
height agreement within 2m. This is a single full-site rule: no window IDs,
semantic classifications, SCAN holdouts, or hand-picked point IDs enter it.

Two explicit output policies are compared:

- `rescue.ply` preserves all native survivors and adds endorsed raw support.
- `layer-selection.ply` additionally removes competing native points more than
  1m from the endorsed layer, only within those supported cells.

The CLI fingerprints inputs, every depth payload, rules, engine and source.
Stage receipts verify cached outputs. Repeating identical completed work
verifies and reuses it; changed inputs/source or modified outputs fail. Earlier
unreceipted research output must use a new directory. `--stage` allows verified
prepare/consensus/export checkpoints. A ten-million-point rescue cap fails
explicitly rather than silently changing density.
With fewer than three flights or no supported alternatives, it exports the
unchanged native fallback. A caller skips the derived-product experiment when
the rescue count is zero; the supported one-flight workflow remains available.

`python -m scene_recon.region.dense_cloud_derivative` consumes one verified
output policy and clones a frozen solved camera checkpoint. Its required paths
are explicit in `--help`. Parent dense and checkpoint geometry hashes must agree.
The policy's provenance must also match the parent's raw cloud, retained cloud,
mesh and every depth-map payload; a self-consistent cloud receipt from another
scene is rejected before staging any reconstruction.
The native statistical filter, boundary, meshing, nadir texture and ortho recipe
remain unchanged. Adaptive native mesh spacing can change with cloud density
and is recorded in the native log. Clouds and geometry remain separate from
accepted products. The initial surface screen runs without unrelated full 3D
texturing; promising/mixed surfaces can be rendered for visual evaluation.

Evaluate actual surfaces and orthos, not just recovered-point counts: held-out
XY intersections, lost/gained coverage, per-flight and fixed-window regressions,
paired photographic projections and visible seams. Reused development holdouts
do not establish generalization. Eitan/Bislah validation and visible improvement
remain required before any production promotion.

## Lossless working-cache storage

Four matched cross-site dense runs can exhaust the reserved working space if
all native depth caches remain expanded. After a completed matched derivative,
`python -m scene_recon.region.dense_cache pack --run PATH` stores each new depth
map as a verified lossless gzip copy on the same EBS volume. Its receipt and
compressed SHA256 are committed before removing the recoverable working copy.
Portable products, camera geometry, point clouds and MVS archives are retained.
Accepted checkpoints are not passed to this experiment's cache handler.

`python -m scene_recon.region.dense_cache restore --run PATH` restores exact
original bytes and checks every checksum without overwriting changed files.
Restore before a later diagnostic that reads individual depth maps. Completed
product reuse and ordinary ortho/mesh/point-cloud review do not require expansion.
The cache receipt also records actual native far-depth bounds before packing.

## Pinned texture-engine interpretation

The engine pins OpenDroneMap/mvs-texturing commit
`c5a4d0c9a434553533c6e39d426e349fcfa5f48d`. In
`libs/tex/calculate_data_costs.cpp`, nadir mode replaces the GMI/area quality
with an angular score and gives geometrically occluded candidates a much lower
fallback score. It also changes culling. Therefore switching GMI to area while
retaining nadir mode is only an eligibility/masking test, not an isolated test
of those quality rankings. Removing nadir mode changes several behaviors and
can leave many faces unseen. The corrected stock comparison retains nadir mode
and toggles only `--skip_geometric_visibility_test`; it tests the visibility
penalty, with the same angular ranking and input geometry. It must still pass
coverage and appearance checks; disabling visibility is not presumed better.
