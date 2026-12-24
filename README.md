# Bantam for the GTX 1660

Run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a 6 GB GTX 1660. This is a fork of
[mohamed-rabee3/bantam](https://github.com/mohamed-rabee3/bantam): patches for llama.cpp plus a launcher that sizes the
memory layout for your machine.

| Default | Value |
|---|---|
| Model file | UD-IQ3_XXS ([Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) |
| Context | 256K tokens (262144) |
| Experts | loaded dynamically: SSD ↔ RAM pool (half of the experts) ↔ GPU cache |
| Server | OpenAI-compatible API on port 8080 |

## Status

| Check | Result |
|---|---|
| Launcher, download and sweep tests (`scripts/test_launcher.sh`) | pass |
| Dynamic expert loading (`tests/run_engine_test.sh`: tiny Qwen4 model, software GPU) | output identical to loading without the pool |
| Engine build with all patches (`build.sh`, CUDA 12.0, Ubuntu 24.04) | builds |
| Docker image build and Docker Compose run | **not tested** |
| Real model and speed on a GTX 1660 | **not tested, no tokens-per-second figures yet** |

UD-IQ3_XXS is a **tight fit at 256K** on 6 GB: the GPU expert cache is estimated at only 300–400 MiB. See
[Plan](#plan) for open work and [Patch notes](#patch-notes) for what changed.

## Dynamic expert loading

The routed experts (13.2 GiB for UD-IQ3_XXS) are not loaded into RAM as a whole:

- **VRAM:** the experts used most right now (LRU cache).
- **RAM:** a pinned pool of fixed size with the experts that the GPU cache misses most. Colder experts make room.
- **SSD:** everything else, read when needed. Reads for the predicted experts of the next layer, and for the next layer
  while a prompt is processed, start early.

The pool is remembered in `models/ram-profile-*.txt` on a clean shutdown, so the next start begins with the right
experts. Free RAM is still used by Linux as a file cache, but it can be reclaimed at any time.

| `--ram-cache` | Pinned RAM for experts | Use it when |
|---|---|---|
| `auto` (default) | up to half, 6.6 GiB | 16 GB RAM, or other programs need RAM |
| `N` | N MiB | you want to set the limit |
| `full` | all, 13.2 GiB | 24 GB RAM or more and **maximum speed** matters most |
| `off` | none | very little RAM |

Loading from the SSD costs time. Generation mostly reuses the same experts, but **prompt processing** needs almost all
of them for every micro-batch, so it depends on SSD speed when the file cache is small. Use an NVMe SSD.

### Getting the most tokens per second at 256K

1. Close other GPU programs, or run headless.
2. `scripts/setup_models.sh UD-IQ3_XXS-lean` makes a variant with a smaller GPU part (needs another 16 GB of disk).
   `run.sh` then uses it by default. Its quality has not been evaluated; choose the original with `--quant UD-IQ3_XXS`.
3. `scripts/sweep_1660.sh --save` measures micro-batches on your card and stores the best one for `run.sh`.
4. With 24 GB RAM or more, compare with `scripts/sweep_1660.sh --ram-cache full`.
5. `--turbo` uses 6 instead of 8 experts: about 14% faster in the upstream test with UD-IQ2_XXS, with lower quality.

## Requirements

- Linux (x86_64) and an NVIDIA GPU with 6 GB VRAM, with a working NVIDIA driver (`nvidia-smi` runs)
- 16 GB RAM; 24 GB or more if all experts should stay in RAM (`--ram-cache full`)
- An SSD, preferably NVMe, with about 30 GB free for the model files, plus space for the Docker image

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

The CUDA base image is several GB. The engine is compiled for the CPU of the build machine. For an image that runs on
other CPUs with AVX2, add `--build-arg BANTAM_PORTABLE=1`.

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
| `--ram-cache auto\|N\|full\|off` | how much RAM the experts may use, see above |
| `--turbo` | 6 instead of 8 experts per token: faster, lower quality |
| `--quality fast` | UD-IQ2_XXS, the smallest model |
| `--quant NAME` | a specific quantization |
| `--prefill-first` | faster prompt processing, slower decoding |
| `--ub N` | force the micro-batch size |
| `--no-tune` | ignore the result of `sweep_1660.sh --save` |
| `--gpu N` | GPU index as shown by `nvidia-smi` |
| `--port P` | server port inside the machine or container |
| `--dry-run` | print the memory plan and exit |

Other models must be downloaded first: `scripts/setup_models.sh UD-IQ2_XXS`.

Environment variables (`docker run -e NAME=value`): `Q4_DISPLAY_MIB` (VRAM not to use; default `auto`, which is what is
occupied at start plus 200 MiB), `Q4_RAM_GIB` (RAM to plan for; set it if you limit container memory), `Q4_HOST`, `Q4_MODELS`,
`Q4_BIN`, `Q4_PREFETCH`, `Q4_RAM_CACHE` and `Q4_GPU` (defaults for `--ram-cache` and `--gpu`).

## Tools

| Script | Purpose |
|---|---|
| `scripts/test_launcher.sh` | tests the launcher and download logic without GPU or network |
| `scripts/sweep_1660.sh` | compares micro-batch sizes at 256K on your card; `--save` stores the winner |
| `scripts/requant_trunk.py` | makes the `-lean` variants |
| `tests/run_engine_test.sh` | tests the patched engine without an NVIDIA GPU |

With Docker, run the sweep like this:

```bash
sudo docker run --rm --gpus all --ulimit memlock=-1 -v "$PWD/models:/opt/bantam/models" -v "$PWD/logs:/opt/bantam/logs" \
  --entrypoint scripts/sweep_1660.sh bantam --save
```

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
| `experts do not fit pinned` | `--ram-cache full` needs about 20 GB RAM; the pool is used instead |
| `SHA-256 mismatch` | run the download again; see the message if the file was replaced on Hugging Face |
| `context ... does not fit` | close other GPU programs or use a smaller `--ctx` |
| out of GPU memory while running | set a larger reserve, for example `Q4_DISPLAY_MIB=800` |

## Performance

The original author measured UD-IQ3_XXS on a **GTX 1660 SUPER** at **16K** context: 27–30 tokens/s decoding and about
456 tokens/s prefill. Expect less at 256K (the KV cache is
then quantized and the expert cache small), and on a non-SUPER GTX 1660, which has less memory bandwidth. Further
measurements, design and patches are described in the [lab notebook](docs/lab-notebook.md) and in the
[upstream README](https://github.com/mohamed-rabee3/bantam#readme).

## Plan

Section numbers (§) refer to the [lab notebook](docs/lab-notebook.md), measured by the upstream author on a
GTX 1660 SUPER. **No speed of this fork has been measured yet:** no NVIDIA GPU was available.

### Implemented

| Item | Where | Checked |
|---|---|---|
| Dynamic expert loading SSD ↔ RAM ↔ VRAM with a bounded RAM pool | patch 06, `--ram-cache` | logits identical with and without the pool, on a tiny Qwen4 model and a software GPU |
| Micro-batch choice from real measurements | `scripts/sweep_1660.sh --save` | logic, with a stub server |
| Planner prefers micro-batch 512 over 256 when it keeps 75% of the cache | `run.sh` | logic |
| Smaller trunk (Q8_0 → Q6_K) and output head (→ Q4_K), experts byte-exact | `scripts/setup_models.sh UD-IQ3_XXS-lean` | tiny model; not the real file |
| 6 instead of 8 experts per token, opt-in | `--turbo` | flag only |
| Correct GPU on machines with several | `--gpu N` | logic |
| Pinned base images, SHA-256 checks, portable build | `Dockerfile`, `scripts/dl.sh`, `BANTAM_PORTABLE=1` | checks tested; image not built |
| CI for launcher and engine | `.github/workflows/tests.yml` | same scripts run locally |

### Needs your GTX 1660

| Task | How |
|---|---|
| Real memory plan | `./run.sh --dry-run` |
| Best micro-batch at 256K | `scripts/sweep_1660.sh --save` |
| Best RAM pool size | sweep with `--ram-cache 4000`, `8000`, `full` and compare |
| VRAM margins: 200 MiB reserve, slack `650 + ub/8 + ctx/2048` | long prompts near 256K, watch for out-of-memory |
| Quality and speed of `UD-IQ3_XXS-lean` | sweep with `--quant UD-IQ3_XXS-lean` and `--quant UD-IQ3_XXS`; the Q4_K head has no quality data |
| UD-IQ2_M as an alternative | sweep with `--quant UD-IQ2_M`; 34 against 30 tok/s at 16K (§5.22), similar task scores (§5.9) |
| Docker image | build and run it once |

Estimated expert cache at 256K with UD-IQ3_XXS and 500 MiB reserved: about 140 / 310 / 400 MiB for micro-batch
1024 / 512 / 256. Upstream measured 587 / 763 / 850 MiB with the smaller UD-IQ2_XXS (§5.35).

### Not implemented

| Idea | Why not |
|---|---|
| Faster CUDA kernels for the indexer and quantized-KV attention (§5.19) | cannot be developed or validated without the GPU |
| Hot experts in higher precision (§5.32) | needs a new two-tensor MoE path, and raises PCIe traffic, so it would lower tokens per second |
| Newer llama.cpp | tried on 2026-12-24 with commit `3eb48dc7e`: patches 03, 04 and 06 conflict in the MoE cache and Qwen4 code. A port needs new GPU measurements |
| Kernel fusion | about 1% (§5.29) |

## Patch notes

All entries are from 2026-12-24, newest first.

### Dynamic expert loading and tuning

- **New engine patch 06:** bounded RAM pool between SSD and GPU cache, with early SSD reads and a warm start.
- **Default changed:** `--ram-cache auto` keeps at most half of the experts pinned. The previous behavior is
  `--ram-cache full`.
- `sweep_1660.sh --save` stores the best micro-batch and `run.sh` uses it.
- The planner prefers micro-batch 512 over 256 when little VRAM is left.
- New: `-lean` model variants, `--turbo`, `--gpu`, container memory limits are respected.
- SHA-256 checks for UD-IQ3_XXS, UD-IQ2_M, UD-IQ2_XXS and the n-gram table; base images pinned by digest; portable build.
- Tests for the engine without an NVIDIA GPU, and a GitHub Actions workflow.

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

Patches 00–05 in [`patches/`](patches) are unchanged from upstream; patch 06 is new in this fork.

## Licenses

Patches and scripts: MIT ([LICENSE](LICENSE)). llama.cpp: MIT. Model weights are not included and are subject to the
Qwen license; GGUF files are by Unsloth.
