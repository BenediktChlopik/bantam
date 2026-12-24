# Bantam for Docker on Linux with an NVIDIA GPU. Model files are not part of the image: mount them at /opt/bantam/models.

# ---- build the engine ----
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/bantam
COPY build.sh ./
COPY patches ./patches
RUN ./build.sh

# ---- runtime: CUDA libraries without the compiler ----
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 aria2 ca-certificates curl util-linux libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/bantam
# same path as in the build stage: the binaries find their shared libraries there
COPY --from=build /opt/bantam/llama.cpp/build/bin ./llama.cpp/build/bin
COPY run.sh ./
COPY scripts ./scripts
COPY data ./data

# listen on all interfaces inside the container; restrict access with `docker run -p`
ENV Q4_HOST=0.0.0.0
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["./run.sh"]
