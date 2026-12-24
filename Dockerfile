# Bantam for Docker on Linux with an NVIDIA GPU. Model files are not part of the image: mount them at /opt/bantam/models.

# ---- build the engine ----
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS build
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/bantam
COPY build.sh ./
COPY patches ./patches
# docker build --build-arg BANTAM_PORTABLE=1: an image that also runs on other CPUs with AVX2
ARG BANTAM_PORTABLE=0
RUN BANTAM_PORTABLE=$BANTAM_PORTABLE ./build.sh

# ---- runtime: CUDA libraries without the compiler ----
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-numpy aria2 ca-certificates curl util-linux libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/bantam
# same path as in the build stage: the binaries find their shared libraries there
COPY --from=build /opt/bantam/llama.cpp/build/bin ./llama.cpp/build/bin
COPY --from=build /opt/bantam/llama.cpp/gguf-py ./llama.cpp/gguf-py
COPY run.sh ./
COPY scripts ./scripts
COPY data ./data

# listen on all interfaces inside the container; restrict access with `docker run -p`
ENV Q4_HOST=0.0.0.0
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["./run.sh"]
