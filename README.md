# Bantam for the GTX 1660

Run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a 6 GB GTX 1660. This is a fork of
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam): patches for llama.cpp plus a launcher that sizes the
memory layout for your machine.

| Default | Value |
|---|---|
| Model file | UD-IQ3_XXS ([Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) |
| Context | 256K tokens (262144) |
| Server | OpenAI-compatible API on port 8080 |

> **Status:** these defaults have not been tested on a real GPU. Run a dry run first (see [Quick start](#quick-start-docker)).

## Contents

- [Requirements](#requirements)
- [Quick start (Docker)](#quick-start-docker)
- [Install without Docker](#install-without-docker)
- [Usage](#usage)
- [Performance](#performance)
- [Long contexts (512K and more)](#long-contexts-512k-and-more)
- [Licenses](#licenses)

## Requirements

- Linux (x86_64) and an NVIDIA GPU with 6 GB VRAM, with a working NVIDIA driver (`nvidia-smi` runs)
- 24 GB RAM or more. With less, the experts are memory-mapped instead of pinned and decoding is much slower
- An SSD with about 30 GB free for the model files, plus space for the Docker image

## Quick start (Docker)

Recommended. The steps are: install the container toolkit, build the image, download the model, check the plan, start.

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
git clone https://github.com/BenediktChlopik/bantam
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

## Install without Docker

Needs CUDA toolkit 12.x, CMake 3.18+, a C++17 compiler, git, Python 3 and `aria2c`.

```bash
./build.sh
scripts/setup_models.sh
./run.sh --dry-run
./run.sh
```

## Usage

Options go after `./run.sh`, or after the image name with Docker (for example `bantam --ctx 524288 --dry-run`).

| Option | Effect |
|---|---|
| `--ctx N` / `--ctx max` | context length; `max` picks the largest usable context (256K on 6 GB) |
| `--quant NAME` | use a specific quantization |
| `--quality fast` | UD-IQ2_XXS, for 16 GB RAM |
| `--prefill-first` | faster prompt processing, slower decoding |
| `--port P` | server port inside the machine or container |
| `--cli` | run `llama-cli` instead of the server |
| `--dry-run` | print the memory plan and exit |

Other models must be downloaded first, for example `scripts/setup_models.sh UD-IQ2_XXS`.

Environment variables (with Docker: `-e NAME=value`):

| Variable | Default | Purpose |
|---|---|---|
| `Q4_DISPLAY_MIB` | 500 | VRAM kept free for the desktop; use 0 on a headless machine |
| `Q4_RAM_GIB` | system RAM | RAM to plan for; set it if you limit container memory |
| `Q4_HOST` | 127.0.0.1 | server listen address (the Docker image uses 0.0.0.0) |
| `Q4_MODELS` | `./models/unsloth` | model directory |
| `Q4_BIN` | `./llama.cpp/build/bin` | llama.cpp binaries |
| `Q4_PREFETCH` | automatic | router look-ahead prefetch (`k`, 0 disables) |

## Performance

The original author measured UD-IQ3_XXS on a **GTX 1660 SUPER** at **16K** context: 27–30 tokens/s decoding and about
456 tokens/s prefill. Expect less at 256K, and on a non-SUPER GTX 1660, which has less memory bandwidth. Further
measurements, design and patches are described in the [lab notebook](docs/lab-notebook.md) and in the
[upstream README](https://github.com/mohamed-rabee3/bantam#readme).

## Long contexts (512K and more)

Contexts above the 256K default work with an explicit `--ctx`; `--ctx max` does not select them.

```bash
./run.sh --ctx 524288 --dry-run   # check the memory plan first
./run.sh --ctx 524288             # 512K
```

When the KV cache no longer fits on the GPU, `run.sh` moves it to system RAM (`-nkvo`, quantized to q4_0). Sizes
between 256K and 1M can be passed the same way, but only 512K and 1M have been tested.

The measurements below used UD-IQ2_M, not the default UD-IQ3_XXS. Add `--quant UD-IQ2_M` to reproduce them.

| Context | Hardware | Status |
|---|---|---|
| 512K | 6 GB GPU, 32 GB RAM | tested: 125 tok/s prefill, 59 min for 444K tokens, 16 tok/s decode, 3/3 needles retrieved |
| 1M | 6 GB GPU, 32 GB RAM | loads and runs; the fill was stopped at 463K tokens (73 tok/s and falling, estimated 3.5–4 h in total) |
| 512K | 6 GB GPU, 16 GB RAM | does not fit: by `run.sh`'s RAM budget there is not enough room for the KV cache next to the pinned experts |

The long fill is paid once per document: in multi-turn use, cached tokens are not prefilled again. See §5.30–5.35 of
the [lab notebook](docs/lab-notebook.md).

### Ways to speed up long contexts

None of the following has been benchmarked at 512K.

- **Larger micro-batch.** With the KV cache in RAM, `run.sh` only tries micro-batches of 256 and below. With
  UD-IQ2_XXS at 256K (KV on the GPU), going from 256 to 1024 raised prefill by 55% and lowered decode by 8%. To try 512
  at 512K, give up some expert cache to make room: `./run.sh --ctx 524288 -- -ub 512 --moe-cache-mib 700`.
- **Headless system.** `Q4_DISPLAY_MIB=0 ./run.sh --ctx 524288` frees the 500 MiB reserved for the display.
- **Fill once.** `llama-server` can save and restore a slot's cache (`--slot-save-path`), which would avoid reading the
  same document again after a restart. Not tested with Bantam.

`--prefill-first` is not expected to help here: the RAM fallback chooses its own micro-batch.

## Licenses

Patches and scripts: MIT ([LICENSE](LICENSE)). llama.cpp: MIT. Model weights are not included and are subject to the
Qwen license; GGUF files are by Unsloth.
