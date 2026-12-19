# Multi-stage lean Dockerfile for Recon Viewer v2 (~900 MB final image, zero Node/build bloat at runtime)

# ---------------------------------------------------------------------------
# Stage 1: Build Vite + TypeScript SPA frontend & extract local WASM decoders
# ---------------------------------------------------------------------------
FROM node:20-slim AS frontend-build
WORKDIR /build
COPY frontend/package.json frontend/tsconfig.json frontend/vite.config.ts frontend/index.html ./
RUN npm install --no-audit --no-fund
COPY frontend/src ./src
RUN npm run build && \
    mkdir -p dist/decoders/basis dist/decoders/draco dist/decoders/laz && \
    cp node_modules/three/examples/jsm/libs/basis/basis_transcoder.* dist/decoders/basis/ && \
    cp node_modules/three/examples/jsm/libs/draco/gltf/draco_decoder.* dist/decoders/draco/ && \
    cp node_modules/three/examples/jsm/libs/draco/gltf/draco_wasm_wrapper.js dist/decoders/draco/ && \
    find node_modules/laz-perf -name "laz-perf.wasm" -exec cp {} dist/decoders/laz/laz-perf.wasm \;

# ---------------------------------------------------------------------------
# Stage 2: Compile C++ obj2tiles & meshoptimizer gltfpack (static fast binaries)
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS native-build
RUN apt-get update && apt-get install -y --no-install-recommends \
      g++ git ca-certificates cmake make \
    && rm -rf /var/lib/apt/lists/*

COPY packer/obj2tiles.cpp /src/obj2tiles.cpp
RUN g++ -O3 -std=c++17 /src/obj2tiles.cpp -o /usr/local/bin/obj2tiles

RUN git clone --depth 1 --branch v0.22 https://github.com/zeux/meshoptimizer.git /src/meshoptimizer && \
    cmake -S /src/meshoptimizer -B /src/meshoptimizer/build -DMESHOPT_BUILD_GLTFPACK=ON -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /src/meshoptimizer/build --target gltfpack -j "$(nproc)" && \
    cp /src/meshoptimizer/build/gltfpack /usr/local/bin/gltfpack

# ---------------------------------------------------------------------------
# Stage 3: Lean runtime (Nginx + FastAPI/uvicorn + GDAL + toktx + pmtiles + gltfpack + obj2tiles)
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      nginx gdal-bin libgdal-dev curl ca-certificates libwebp7 libzstd1 \
    && rm -rf /var/lib/apt/lists/*

# Install KTX-Software (toktx) and go-pmtiles official Linux x86_64 binaries
RUN curl -fsSL https://github.com/KhronosGroup/KTX-Software/releases/download/v4.4.2/KTX-Software-4.4.2-Linux-x86_64.deb -o /tmp/ktx.deb && \
    dpkg -i /tmp/ktx.deb && rm -f /tmp/ktx.deb && \
    curl -fsSL https://github.com/protomaps/go-pmtiles/releases/download/v1.31.2/go-pmtiles_1.31.2_Linux_x86_64.tar.gz -o /tmp/pmtiles.tar.gz && \
    tar -xzf /tmp/pmtiles.tar.gz -C /usr/local/bin pmtiles && rm -f /tmp/pmtiles.tar.gz && \
    chmod +x /usr/local/bin/pmtiles

COPY --from=native-build /usr/local/bin/obj2tiles /usr/local/bin/obj2tiles
COPY --from=native-build /usr/local/bin/gltfpack /usr/local/bin/gltfpack

RUN pip install --no-cache-dir \
      fastapi==0.115.6 \
      uvicorn==0.32.1 \
      pillow==11.0.0 \
      rasterio==1.4.3 \
      rio-tiler==7.2.2 \
      numpy==2.1.3

WORKDIR /app
COPY --from=frontend-build /build/dist /app/www
COPY server /app/server
COPY packer /app/packer
COPY nginx.conf /etc/nginx/nginx.conf
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh /app/packer/pack.py

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
