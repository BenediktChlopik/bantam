# Bantam for Docker on Linux with an NVIDIA GPU. Model files are not part of the image: mount them at /opt/bantam/models.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
      git cmake build-essential python3 aria2 ca-certificates util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/bantam
COPY build.sh ./
COPY patches ./patches
RUN ./build.sh

COPY run.sh ./
COPY scripts ./scripts

# listen on all interfaces inside the container; restrict access with `docker run -p`
ENV Q4_HOST=0.0.0.0
EXPOSE 8080
ENTRYPOINT ["./run.sh"]
