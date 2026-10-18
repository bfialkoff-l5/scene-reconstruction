# Eitan real-flight render preview

The historical preview below is preserved as evidence. New runs use the
supported `scripts/render-region.sh` command described in
[the main workflow](MAIN_WORKFLOW.md#real-versus-rendered-frame-and-clip), with
explicit run, flight, frame, clip times and output directory.

The accepted five-flight dense mesh was rendered at an existing flight pose and
along a short segment of that same flight. This changes no reconstruction,
camera calibration, texture, or selected frame. A novel flight path is not part
of this preview.

Run: `/opt/dlami/nvme/eitan_recon/flight-render-20261018`.
Downloads: its `deliverables/` directory. It contains two side-by-side stills
(original versus solved-pose render; original versus GT.csv-pose render), a
three-way still, full-resolution individual images, an overlay, and a 12-second
1920×720 H264 MP4 at 30fps with a moving trajectory marker.

The source is Eitan flight 4, `AvatarS0096.mp4`. The still is frame 6890 at
114.833333 s. The video samples source frames 6540–7258, every other frame from the
60 fps original, covering 109–121 s at real time. Solved camera centers interpolate
linearly and rotations interpolate along the shortest SO(3) arc. The largest
bracketing keyframe gap is 0.45 s. There is no fitted image alignment or motion
smoothing. GT pose is used separately in the still comparison.

Read refined Brown intrinsics from `opensfm/reconstruction.json`, not
`camera_models.json` (which retains the seed). The original video is rectified
with native OpenSfM remapping grids into the mesh's existing perspective camera
grid. Mesh coordinates and camera poses use UTM-local metres; subtract
`[664598,3492718,0]` from raw GT positions. Native exported NVM and the selected
JSON camera agree to numerical precision.

Important validation convention: `add_subshot_tracks` copies raw observations
unchanged for non-panorama cameras. Comparing those observations directly to an
undistorted camera creates a false principal-point-sized residual. Rectify their
coordinates through the refined Brown bearing before checking reprojection.
The chosen camera has 1,230 matched native observations, with 0.98 px median and
2.51 px 90th-percentile reprojection error after the correct conversion.

Implementation is in `audits/flight-render-20261018/prepare_native.py` and
`render_flight.py`. The latter exposes a reusable
`Renderer.render(R_world_to_camera, center_local, K, width, height)` interface;
this initial demonstration fixes its flight/window explicitly. It uses unlit
baked textures, a depth buffer, and perspective rasterization on NVIDIA EGL.

The small isolated host runtime is pinned to `moderngl==5.12.0` and
`glcontext==3.0.0` under `/opt/dlami/nvme/eitan_recon/render-runtime`; encoding uses
the existing pinned ODM container's FFmpeg/libx264. Reproduction commands:

```bash
docker exec eitan-calibration-review-20261017 /code/venv/bin/python \
  /opt/dlami/nvme/eitan_recon/flight-render-20261018/prepare_native.py

PYTHONPATH=/opt/dlami/nvme/eitan_recon/render-runtime:/home/ubuntu/scene-reconstruction-worktrees/regional-selection/src \
OPENBLAS_NUM_THREADS=1 python3 \
  /opt/dlami/nvme/eitan_recon/flight-render-20261018/render_flight.py --video
```

The MP4 was fully decoded successfully: 360 frames, 12 seconds. Video frame 175's
original panel matches source frame 6890 within lossy encoding differences.
The clip has at least 99.53% rendered surface coverage. Roads/fields remain
recognizable; tree crowns are visibly softer, more connected and locally warped
in the mesh. Same-flight views are a rendering/geometry control, not held-out
reconstruction validation. Full evidence is in
`diagnostics/20261018-flight-render.json`.
