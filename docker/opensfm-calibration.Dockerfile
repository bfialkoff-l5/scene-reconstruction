# RETIRED: custom OpenSfM fork / odm-osfm:rotprior is no longer used.
# Stock image: opendronemap/odm:3.6.1-gpu
# Original calibration Dockerfile kept for historical reference only.
# Calibration workflow OpenSfM image.
#
# Same patched OpenSfM build as docker/opensfm-build.Dockerfile, tagged separately for
# calibration provenance. Production ODM remains on ODM_IMAGE=opendronemap/odm:gpu unless
# explicitly overridden.
#
# Build:
#   docker build -f docker/opensfm-calibration.Dockerfile -t odm-osfm:calibration third_party/opensfm
#
# Run calibration OpenSfM integration tests:
#   docker run --rm -v "$PWD":/work -w /work odm-osfm:calibration bash -lc \
#     'PYTHONPATH=/work/src:/code/SuperBuild/install/bin/opensfm python3 -m pytest tests/calibration/test_opensfm_mask.py -q'

FROM opendronemap/odm:gpu

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential cmake pkg-config python3-dev wget ca-certificates git \
      libeigen3-dev libgoogle-glog-dev libgflags-dev libsuitesparse-dev liblapack-dev \
      libtbb-dev \
 && rm -rf /var/lib/apt/lists/*

RUN cd /tmp \
 && wget -q http://ceres-solver.org/ceres-solver-2.0.0.tar.gz \
 && tar xf ceres-solver-2.0.0.tar.gz \
 && cd ceres-solver-2.0.0 \
 && git apply /code/SuperBuild/cmake/ceres.patch \
 && mkdir build && cd build \
 && cmake .. \
      -DCMAKE_C_FLAGS=-fPIC -DCMAKE_CXX_FLAGS=-fPIC \
      -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
      -DMINIGLOG=ON -DMINIGLOG_MAX_LOG_LEVEL=-100 \
      -DCMAKE_INSTALL_PREFIX:PATH=/code/SuperBuild/install \
 && make "-j$(nproc)" \
 && make install \
 && test -f /code/SuperBuild/install/lib/libceres.a \
 && cd /tmp && rm -rf ceres-solver-2.0.0 ceres-solver-2.0.0.tar.gz

ARG OSFM=/code/SuperBuild/install/bin/opensfm

COPY . ${OSFM}/

RUN rm -f ${OSFM}/opensfm/*.so

RUN mkdir -p /tmp/osfm-build && cd /tmp/osfm-build \
 && cmake ${OSFM}/opensfm/src \
      -DCMAKE_BUILD_TYPE=Release \
      -DCERES_ROOT_DIR=/code/SuperBuild/install \
      -DOpenCV_DIR=/code/SuperBuild/install/lib/cmake/opencv4 \
      -DADDITIONAL_INCLUDE_DIRS=/code/SuperBuild/install/include \
      -DOPENSFM_BUILD_TESTS=on \
      -DPYTHON_EXECUTABLE=/code/venv/bin/python3 \
 && make "-j$(nproc)" \
 && ctest --output-on-failure -R bundle_test \
 && rm -rf /tmp/osfm-build

RUN python3 -m pip install --no-cache-dir pandas pyarrow

RUN cd /tmp && python3 -c "from opensfm import pybundle, pygeometry; b=pybundle.BundleAdjuster(); print('opensfm calibration image OK')"

LABEL org.opencontainers.image.title="odm-osfm-calibration" \
      org.opencontainers.image.description="Patched OpenSfM with Brown parameter masks and camera covariance for calibration"
