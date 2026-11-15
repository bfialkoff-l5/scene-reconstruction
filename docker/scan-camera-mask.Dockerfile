# Minimal versioned extension; no host or runtime library overlays.
# The build launcher verifies and tags this exact local content ID before build.
FROM scene-recon-native:6540018edf6468ba9
USER root
COPY scripts/patch-camera-mask.py /opt/scan-camera-mask/patch.py
RUN /code/venv/bin/python /opt/scan-camera-mask/patch.py /code/SuperBuild/install/bin/opensfm/opensfm/src/bundle > /opt/scan-camera-mask/source-manifest.json \
 && cmake -S /code/SuperBuild/install/bin/opensfm/opensfm/src -B /tmp/scan-camera-mask-build \
      -DOPENSFM_BUILD_TESTS=OFF -DPYTHON_EXECUTABLE=/code/venv/bin/python \
      -DCMAKE_PREFIX_PATH=/code/SuperBuild/install -DADDITIONAL_INCLUDE_DIRS=/code/SuperBuild/install/include \
      -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /tmp/scan-camera-mask-build --target pybundle -j2 \
 && rm -rf /tmp/scan-camera-mask-build \
 && /code/venv/bin/python -c 'from opensfm import pybundle; assert hasattr(pybundle.BundleAdjuster(), "set_camera_parameters_to_optimize")'
LABEL org.opencontainers.image.title="SCAN shared-camera subset calibration" \
      org.opencontainers.image.description="Pinned native engine plus hash-guarded camera masks; original Brown defaults preserved"
