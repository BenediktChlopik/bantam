#!/bin/bash
# build.sh — build the Bantam engine: upstream llama.cpp at a pinned commit + the patches in patches/.
# usage: ./build.sh [-j N]      needs git, cmake >= 3.18, a C++17 compiler and the CUDA toolkit (12.x tested upstream)
# env:   LLAMA_REPO (default https://github.com/ggml-org/llama.cpp), BANTAM_CMAKE_ARGS (extra cmake flags),
#        BANTAM_PORTABLE=1 (runs on any x86-64 CPU with AVX2, instead of only the CPU type of this machine)
# Output: llama.cpp/build/bin (run.sh looks there by default).
set -e
cd "$(dirname "$0")"
here=$PWD
COMMIT=7a7142b20f012d06e9a351e3ab0bc9b6553b9475
REPO=${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}
JOBS=$(nproc); [ "$1" = -j ] && [ -n "$2" ] && JOBS=$2

# fetch only the pinned commit instead of the whole history
if [ ! -d llama.cpp/.git ]; then
  git init -q llama.cpp
  git -C llama.cpp remote add origin "$REPO"
fi
cd llama.cpp
git cat-file -e "$COMMIT^{commit}" 2>/dev/null || git fetch -q --depth 1 origin $COMMIT
[ "$(git rev-parse -q --verify HEAD || true)" = $COMMIT ] || git checkout -q $COMMIT

# the marker records which patch set is in the tree, so a changed or half-applied set is never built silently
marker=.git/bantam-patches
want=$(cat "$here"/patches/*.patch | sha256sum | cut -d' ' -f1)
if [ "$(cat $marker 2>/dev/null)" != "$want" ]; then
  if [ -z "$(git status --porcelain)" ]; then
    for p in "$here"/patches/*.patch; do echo "applying $(basename "$p")"; git apply "$p"; done
    echo "$want" > $marker
  else
    echo "error: llama.cpp has changes that do not match patches/. Delete the llama.cpp directory and run build.sh again." >&2
    exit 1
  fi
fi

[ "$BANTAM_PORTABLE" = 1 ] && BANTAM_CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON $BANTAM_CMAKE_ARGS"
# PTX for sm_61 and sm_80 (JIT-compiled once for Pascal/Turing/Ampere+ on first start) and the MMQ kernels:
# +46% prefill on Turing compared with the cuBLAS path (docs/lab-notebook.md).
# shellcheck disable=SC2086
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ=ON -DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" \
      -DCMAKE_BUILD_TYPE=Release $BANTAM_CMAKE_ARGS
cmake --build build -j "$JOBS" --target llama-server llama-cli llama-fit-params
echo "built: $PWD/build/bin — now: scripts/setup_models.sh && ./run.sh"
