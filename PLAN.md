# Plan: optimizations for the GTX 1660 (UD-IQ3_XXS, 256K)

Section numbers (§) refer to the [lab notebook](docs/lab-notebook.md), measured by the upstream author on a
GTX 1660 SUPER. **No speed of this fork has been measured yet:** no NVIDIA GPU was available.

## Implemented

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

## Needs your GTX 1660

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

## Not implemented

| Idea | Why not |
|---|---|
| Faster CUDA kernels for the indexer and quantized-KV attention (§5.19) | cannot be developed or validated without the GPU |
| Hot experts in higher precision (§5.32) | needs a new two-tensor MoE path, and raises PCIe traffic, so it would lower tokens per second |
| Newer llama.cpp | tried on 2026-12-24 with commit `3eb48dc7e`: patches 03, 04 and 06 conflict in the MoE cache and Qwen4 code. A port needs new GPU measurements |
| Kernel fusion | about 1% (§5.29) |
