#!/bin/bash
# Build the patched engine with the Vulkan backend and run the functional tests on a tiny random Qwen4 model.
# No NVIDIA GPU needed: Mesa's software device (llvmpipe) is enough. This checks correctness, not speed.
# needs: git cmake g++ libvulkan-dev glslc spirv-headers mesa-vulkan-drivers python3-numpy
# usage: tests/run_engine_test.sh [work-dir]      env: LLAMA_REPO
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$here/.engine-test}
COMMIT=$(sed -n 's/^COMMIT=//p' "$here/build.sh")
if [ ! -d "$work/src/.git" ]; then
  mkdir -p "$work/src"
  git -C "$work/src" init -q
  git -C "$work/src" fetch -q --depth 1 "${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}" $COMMIT
fi
cd "$work/src"
git checkout -q -f $COMMIT
git clean -q -fd
for p in "$here"/patches/*.patch; do git apply "$p"; done
# the generated test model gets 64 experts instead of 2, so that the cache has something to evict
sed -i '0,/case LLM_ARCH_DEEPSEEK2:/s//case LLM_ARCH_DEEPSEEK2:\n        case LLM_ARCH_QWEN4EXP:/' tests/test-llama-archs.cpp
cmake -B "$work/build" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON > /dev/null
cmake --build "$work/build" -j "$(nproc)" --target llama test-llama-archs llama-quantize
cd "$work/build"
g++ -w -O1 -std=c++17 -I../src/include -I../src/ggml/include "$here/tests/ram-tier-test.cpp" -o ram-tier-test \
  -Lbin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$PWD/bin"
export GGML_VK_VISIBLE_DEVICES=0 GGML_BASE_LIB=$PWD/bin/libggml-base.so GGUF_PY=$work/src/gguf-py PYTHONPATH=$work/src/gguf-py
mkdir -p tiny
for seed in 1 2; do
  ./bin/test-llama-archs -a qwen4exp -d 1.0 -s $seed -o tiny > /dev/null 2>&1
  ./ram-tier-test tiny/qwen4exp-moe.gguf 8192 12 2> engine.log || { tail -n 40 engine.log; exit 1; }
done
./bin/llama-quantize --tensor-type norm=f32 tiny/qwen4exp-moe.gguf tiny/q8.gguf Q8_0 > /dev/null 2>&1
python3 "$here/scripts/requant_trunk.py" tiny/q8.gguf tiny/lean.gguf --head Q4_K
python3 "$here/tests/check_requant.py" tiny/q8.gguf tiny/lean.gguf
./ram-tier-test tiny/lean.gguf 8192 12 2> engine.log || { tail -n 40 engine.log; exit 1; }
echo "all engine tests passed"
