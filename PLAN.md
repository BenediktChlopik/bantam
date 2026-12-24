# Plan: open optimizations for the GTX 1660 (UD-IQ3_XXS, 256K)

These items were **not** implemented. No GTX 1660, model files or Docker Hub access were available, so nothing here
could be measured. Sources for the numbers are the sections of [docs/lab-notebook.md](docs/lab-notebook.md)
(measured by the upstream author on a GTX 1660 SUPER).

## The main issue: IQ3_XXS is tight at 256K

Upstream measured 256K with smaller model files. UD-IQ3_XXS keeps more on the GPU (§2.1: trunk + output head
1.98 GiB, against 1.54 GiB for UD-IQ2_XXS), which comes out of the expert cache. **Estimate**, with 500 MiB reserved:

| Micro-batch | Expert cache, IQ2_XXS (measured, §5.35) | Expert cache, IQ3_XXS (estimated) | Prefill, IQ2_XXS |
|---|---|---|---|
| 1024 | 587 MiB | about 140 MiB | 249 tok/s |
| 512 | 763 MiB | about 310 MiB | 208 tok/s |
| 256 | 850 MiB | about 400 MiB | 161 tok/s |

If this holds, the planner picks micro-batch 256, and both prefill and decode are clearly below the upstream 256K
figures.

## P1: needs a GTX 1660

| Task | How | Done when |
|---|---|---|
| Check the real memory plan | `./run.sh --dry-run` | KV type, micro-batch and cache size are recorded |
| Validate the automatic VRAM reserve | long prompts near 256K, desktop and headless | no out-of-memory; the 200 MiB margin is confirmed or changed |
| Choose the micro-batch | `scripts/sweep_1660.sh` | prefill and decode for 256, 512 and 1024 are compared |
| Adjust the planner | if 512 beats 256 clearly, prefer it in the "largest cache" fallback of `run.sh` | a test in `scripts/test_launcher.sh` covers the rule |
| Recalibrate the memory slack (`650 + ub/8 + ctx/2048`) | §5.20; calibrated on a SUPER with 500 MiB reserved | worst-case prompt runs with the new value |

## P2: better use of the 6 GB

- **Requantize the IQ3_XXS trunk from Q8_0 to Q6_K** (§5.9). Experts stay byte-exact. Saves about 0.12 GiB of VRAM for
  the cache; KLD 0.0544 → 0.0554. Needs the model file and a per-tensor requantization script.
- **Compare with UD-IQ2_M** (§5.9, §5.22). Task scores are within noise of IQ3_XXS, decode at 16K was 34 against
  30 tok/s, and it leaves more VRAM. Try it with `scripts/setup_models.sh UD-IQ2_M && ./run.sh --quant UD-IQ2_M`.
- **Fewer experts per token** (§5.27), opt-in: `./run.sh -- --override-kv qwen4exp.expert_used_count=int:6` gave
  about 14% faster decode on IQ2_XXS, with a measurable quality loss. Not suitable as a default.

## P3: engine work

| Idea | Expected gain | Effort and risk |
|---|---|---|
| Faster indexer and quantized-KV attention at long context (§5.19) | unknown; matters most at 256K | CUDA kernel work |
| Hot experts in higher precision (§5.32) | quality at equal memory, mainly for 16 GB RAM | several days; new MoE path and cache changes |
| Cheaper output head (§5.20: 1.3–1.9 ms per token) | a few percent decode at most | new quantization of one tensor |
| Move to a newer llama.cpp commit | upstream fixes | all six patches must be rebased and re-validated |

Kernel fusion was analyzed upstream (§5.29) and is worth about 1%, so it is not planned.

## Packaging and robustness

- **Build and run the Docker image once** on a real machine, including `docker compose`.
- **CI:** a GitHub Actions job for `scripts/test_launcher.sh` and the engine build.
- **Pin and verify:** pin base images by digest, and check SHA-256 sums of downloaded model files.
- **Portable image:** the engine is compiled for the build machine's CPU. Sharing the image needs
  `-DGGML_NATIVE=OFF` and explicit CPU flags, then a speed comparison.
- **Several GPUs:** `run.sh` reads the first GPU listed by `nvidia-smi`, which may not be CUDA device 0.
