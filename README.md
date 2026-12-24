# Bantam for the GTX 1660

Run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a 6 GB GTX 1660. This is a fork of
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam): patches for llama.cpp plus a launcher that sizes the
memory layout for your machine.

| Default | Value |
|---|---|
| Model file | UD-IQ3_XXS ([Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) |
| Context | 256K tokens (262144) |
| Server | OpenAI-compatible API on port 8080 |

## Status

| Check | Result |
|---|---|
| Launcher and download tests (`scripts/test_launcher.sh`, stubbed GPU and downloader) | pass |
| Engine build with all patches (`build.sh`, CUDA 12.0, Ubuntu 24.04) | builds |
| Docker image build and Docker Compose run | **not tested** |
| Model download and inference on a real GPU | **not tested** |

UD-IQ3_XXS is a **tight fit at 256K** on 6 GB. The expert cache is estimated at only about 400 MiB, so speed will likely
be well below the upstream 256K figures. See [PLAN.md](PLAN.md) for the estimate and the open work.

## Changes compared with upstream

- **Defaults:** UD-IQ3_XXS and a 256K context.
- **VRAM reserve:** measured at start (occupied memory plus 200 MiB) instead of a fixed 500 MiB.
- **Downloads:** files are written as `.part` until complete, interrupted downloads resume, and free disk space is
  checked first.
- **Errors:** clear messages for a missing driver or engine. A failing memory estimate no longer produces a broken
  server command.
- **Build:** fetches only the pinned llama.cpp commit and refuses a source tree that does not match `patches/`.
- **Docker:** `Dockerfile` with a smaller runtime stage and health check, plus `compose.yaml`.
- **New:** `--ub`, `Q4_HOST`, `scripts/sweep_1660.sh`, `scripts/test_launcher.sh`.

## Requirements

- Linux (x86_64) and an NVIDIA GPU with 6 GB VRAM, with a working NVIDIA driver (`nvidia-smi` runs)
- 24 GB RAM or more. With less, the experts are memory-mapped instead of pinned and decoding is much slower
- An SSD with about 30 GB free for the model files, plus space for the Docker image

## Install with Docker (recommended)

### 1. Install Docker and the NVIDIA Container Toolkit

Install [Docker Engine](https://docs.docker.com/engine/install/), then the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
On Ubuntu or Debian:

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Check that containers see the GPU:

```bash
sudo docker run --rm --gpus all ubuntu nvidia-smi
```

### 2. Build the image

```bash
git clone -b gtx1660-iq3-256k https://github.com/BenediktChlopik/bantam
cd bantam
sudo docker build -t bantam .
```

The CUDA base image is several GB. The engine is compiled for the CPU of the build machine, so build on the machine
that will run it.

### 3. Download the model (once)

```bash
mkdir -p models
sudo docker run --rm -v "$PWD/models:/opt/bantam/models" --entrypoint scripts/setup_models.sh bantam
```

### 4. Check the memory plan

```bash
sudo docker run --rm --gpus all -v "$PWD/models:/opt/bantam/models" bantam --dry-run
```

### 5. Start the server

```bash
sudo docker run -d --name bantam --gpus all --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/opt/bantam/models" \
  bantam
sudo docker logs -f bantam
```

Test it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

Stop and remove it with `sudo docker rm -f bantam`.

The server has no API key and is published on localhost only. If you expose it to a network, add one by appending
`-- --api-key YOUR_KEY` after the image name.

### Docker Compose (instead of steps 2, 3 and 5)

```bash
sudo docker compose build
sudo docker compose run --rm setup
sudo docker compose up -d bantam
sudo docker compose logs -f bantam
```

Stop it with `sudo docker compose down`.

## Install without Docker

Needs CUDA toolkit 12.x, CMake 3.18+, a C++17 compiler, git, Python 3 and `aria2c`.

```bash
./build.sh
scripts/setup_models.sh
./run.sh --dry-run
./run.sh
```

## Options

Options go after `./run.sh`, or after the image name with Docker.

| Option | Effect |
|---|---|
| `--ctx N` / `--ctx max` | context length |
| `--quality fast` | UD-IQ2_XXS, for 16 GB RAM |
| `--quant NAME` | a specific quantization |
| `--prefill-first` | faster prompt processing, slower decoding |
| `--ub N` | force the micro-batch size |
| `--port P` | server port inside the machine or container |
| `--dry-run` | print the memory plan and exit |

Other models must be downloaded first: `scripts/setup_models.sh UD-IQ2_XXS`.

Environment variables (`docker run -e NAME=value`): `Q4_DISPLAY_MIB` (VRAM not to use; default `auto`, which is what is
occupied at start plus 200 MiB), `Q4_RAM_GIB` (RAM to plan for; set it if you limit container memory), `Q4_HOST`, `Q4_MODELS`,
`Q4_BIN`, `Q4_PREFETCH`.

## Tools

| Script | Purpose |
|---|---|
| `scripts/test_launcher.sh` | tests the launcher and download logic without GPU or network |
| `scripts/sweep_1660.sh` | compares micro-batch sizes at long context on your card (without Docker) |

## Updating

```bash
git pull
./build.sh                      # without Docker
sudo docker compose up -d --build bantam   # with Docker Compose
```

If `build.sh` reports that `llama.cpp` does not match `patches/`, delete the `llama.cpp` directory and run it again.
A tree built by an earlier version of this fork can trigger this once. Downloaded models in `models/` are kept.

## Troubleshooting

| Message | What to do |
|---|---|
| `nvidia-smi not found` | install the NVIDIA driver; with Docker, pass `--gpus all` |
| `engine not built` | run `./build.sh` |
| `missing ...gguf` | run `scripts/setup_models.sh` with the quant named in the message |
| `experts do not fit pinned` | use 24 GB RAM or more, or download UD-IQ2_XXS and use `--quality fast` |
| `context ... does not fit` | close other GPU programs or use a smaller `--ctx` |
| out of GPU memory while running | set a larger reserve, for example `Q4_DISPLAY_MIB=800` |

## Performance

The original author measured UD-IQ3_XXS on a **GTX 1660 SUPER** at **16K** context: 27–30 tokens/s decoding and about
456 tokens/s prefill. Expect less at 256K (the KV cache is
then quantized and the expert cache small), and on a non-SUPER GTX 1660, which has less memory bandwidth. Further
measurements, design and patches are described in the [lab notebook](docs/lab-notebook.md) and in the
[upstream README](https://github.com/mohamed-rabee3/bantam#readme).

## Licenses

Patches and scripts: MIT ([LICENSE](LICENSE)). llama.cpp: MIT. Model weights are not included and are subject to the
Qwen license; GGUF files are by Unsloth.
