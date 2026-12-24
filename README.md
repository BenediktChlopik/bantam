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
be well below the upstream 256K figures. See [Plan](#plan) for the estimate and the open work.

See [Plan](#plan) for open work and [Patch notes](#patch-notes) for what changed compared with upstream.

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

## Plan

These items were **not** implemented. No GTX 1660, model files or Docker Hub access were available, so nothing here
could be measured. Sources for the numbers are the sections of [docs/lab-notebook.md](docs/lab-notebook.md)
(measured by the upstream author on a GTX 1660 SUPER).

### The main issue: IQ3_XXS is tight at 256K

Upstream measured 256K with smaller model files. UD-IQ3_XXS keeps more on the GPU (§2.1: trunk + output head
1.98 GiB, against 1.54 GiB for UD-IQ2_XXS), which comes out of the expert cache. **Estimate**, with 500 MiB reserved:

| Micro-batch | Expert cache, IQ2_XXS (measured, §5.35) | Expert cache, IQ3_XXS (estimated) | Prefill, IQ2_XXS |
|---|---|---|---|
| 1024 | 587 MiB | about 140 MiB | 249 tok/s |
| 512 | 763 MiB | about 310 MiB | 208 tok/s |
| 256 | 850 MiB | about 400 MiB | 161 tok/s |

If this holds, the planner picks micro-batch 256, and both prefill and decode are clearly below the upstream 256K
figures.

### P1: needs a GTX 1660

| Task | How | Done when |
|---|---|---|
| Check the real memory plan | `./run.sh --dry-run` | KV type, micro-batch and cache size are recorded |
| Validate the automatic VRAM reserve | long prompts near 256K, desktop and headless | no out-of-memory; the 200 MiB margin is confirmed or changed |
| Choose the micro-batch | `scripts/sweep_1660.sh` | prefill and decode for 256, 512 and 1024 are compared |
| Adjust the planner | if 512 beats 256 clearly, prefer it in the "largest cache" fallback of `run.sh` | a test in `scripts/test_launcher.sh` covers the rule |
| Recalibrate the memory slack (`650 + ub/8 + ctx/2048`) | §5.20; calibrated on a SUPER with 500 MiB reserved | worst-case prompt runs with the new value |

### P2: better use of the 6 GB

- **Requantize the IQ3_XXS trunk from Q8_0 to Q6_K** (§5.9). Experts stay byte-exact. Saves about 0.12 GiB of VRAM for
  the cache; KLD 0.0544 → 0.0554. Needs the model file and a per-tensor requantization script.
- **Compare with UD-IQ2_M** (§5.9, §5.22). Task scores are within noise of IQ3_XXS, decode at 16K was 34 against
  30 tok/s, and it leaves more VRAM. Try it with `scripts/setup_models.sh UD-IQ2_M && ./run.sh --quant UD-IQ2_M`.
- **Fewer experts per token** (§5.27), opt-in: `./run.sh -- --override-kv qwen4exp.expert_used_count=int:6` gave
  about 14% faster decode on IQ2_XXS, with a measurable quality loss. Not suitable as a default.

### P3: engine work

| Idea | Expected gain | Effort and risk |
|---|---|---|
| Faster indexer and quantized-KV attention at long context (§5.19) | unknown; matters most at 256K | CUDA kernel work |
| Hot experts in higher precision (§5.32) | quality at equal memory, mainly for 16 GB RAM | several days; new MoE path and cache changes |
| Cheaper output head (§5.20: 1.3–1.9 ms per token) | a few percent decode at most | new quantization of one tensor |
| Move to a newer llama.cpp commit | upstream fixes | all six patches must be rebased and re-validated |

Kernel fusion was analyzed upstream (§5.29) and is worth about 1%, so it is not planned.

### Packaging and robustness

- **Build and run the Docker image once** on a real machine, including `docker compose`.
- **CI:** a GitHub Actions job for `scripts/test_launcher.sh` and the engine build.
- **Pin and verify:** pin base images by digest, and check SHA-256 sums of downloaded model files.
- **Portable image:** the engine is compiled for the build machine's CPU. Sharing the image needs
  `-DGGML_NATIVE=OFF` and explicit CPU flags, then a speed comparison.
- **Several GPUs:** `run.sh` reads the first GPU listed by `nvidia-smi`, which may not be CUDA device 0.

## Patch notes

All entries are from 2026-12-24, newest first.

### Documentation

- README now contains the plan and these patch notes.
- Added sections on status, updating and troubleshooting; Docker Compose has its own section.

### Robustness, packaging and tools

- VRAM reserve is measured at start (occupied memory plus 200 MiB) instead of a fixed 500 MiB.
- Downloads are written as `.part` until complete, resume after an interruption, and check free disk space first.
- Clear messages for a missing driver or engine. A failing memory estimate no longer produces a broken server command.
- `build.sh` fetches only the pinned llama.cpp commit and refuses a source tree that does not match `patches/`.
- Docker: smaller runtime stage, health check and `compose.yaml`.
- New: `--ub`, `scripts/sweep_1660.sh`, `scripts/test_launcher.sh`, `PLAN.md`.

### Docker setup

- Rewrote the README and added `Dockerfile`, `.dockerignore` and `Q4_HOST`.

### GTX 1660 defaults

- UD-IQ3_XXS and a 256K context by default; `scripts/setup_models.sh` downloads this model without arguments.
- Warning when the experts do not fit into RAM.

The llama.cpp patches in [`patches/`](patches) are unchanged from upstream.

## Licenses

Patches and scripts: MIT ([LICENSE](LICENSE)). llama.cpp: MIT. Model weights are not included and are subject to the
Qwen license; GGUF files are by Unsloth.
