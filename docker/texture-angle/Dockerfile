ARG BASE_IMAGE=sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121
FROM ${BASE_IMAGE} AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg-dev libpng-dev libtiff-dev patch && rm -rf /var/lib/apt/lists/*
COPY sources.json max-view-angle.patch *.tar.gz /sources/
RUN /code/venv/bin/python -c 'import hashlib,json,pathlib; p=pathlib.Path("/sources"); m=json.loads((p/"sources.json").read_text()); assert all(hashlib.sha256((p/r["file"]).read_bytes()).hexdigest()==r["sha256"] for r in m["archives"])'
RUN mkdir -p /build/mve /build/texture/elibs/{mapmap,rayint,eigen} && \
    tar -xzf /sources/mve.tar.gz -C /build/mve --strip-components=1 && \
    tar -xzf /sources/mvs-texturing.tar.gz -C /build/texture --strip-components=1 && \
    mkdir -p /build/texture/elibs/mapmap /build/texture/elibs/rayint /build/texture/elibs/eigen && \
    tar -xzf /sources/mapmap.tar.gz -C /build/texture/elibs/mapmap --strip-components=1 && \
    tar -xzf /sources/rayint.tar.gz -C /build/texture/elibs/rayint --strip-components=1 && \
    tar -xzf /sources/eigen.tar.gz -C /build/texture/elibs/eigen --strip-components=1
# Dependencies are downloaded and checksum-verified before building; the
# upstream ExternalProject targets would otherwise refetch moving branches.
RUN printf 'add_custom_target(ext_mapmap)\nadd_custom_target(ext_rayint)\nadd_custom_target(ext_eigen)\n' > /build/texture/elibs/CMakeLists.txt && \
    cd /build/texture && patch --batch --fuzz=0 -p1 < /sources/max-view-angle.patch && \
    cmake -S /build/mve -B /build/mve -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /build/mve --target mve mve_util mve_sfm mve_dmrecon -j4 && \
    cmake -S /build/texture -B /build/texture-build -DCMAKE_BUILD_TYPE=Release -DMVE_ROOT=/build/mve && \
    cmake --build /build/texture-build --target texrecon -j4 && \
    mkdir -p /provenance && cp /sources/sources.json /sources/max-view-angle.patch /provenance/ && \
    dpkg-query -W > /provenance/build-packages.txt && \
    sha256sum /build/texture-build/apps/texrecon/texrecon > /provenance/binary.sha256
FROM ${BASE_IMAGE}
COPY --from=build /build/texture-build/apps/texrecon/texrecon /code/SuperBuild/install/bin/texrecon
COPY --from=build /provenance/ /opt/texture-angle-provenance/
LABEL scene_recon.texture_angle="configurable; full3D default75; nadir unchanged"
