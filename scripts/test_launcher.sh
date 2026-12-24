#!/bin/bash
# Tests for run.sh and scripts/setup_models.sh with stubbed GPU tools and downloader (no GPU, no network).
# The memory figures are made up: this checks the launcher logic, not real VRAM use.
# usage: scripts/test_launcher.sh
here=$(cd "$(dirname "$0")/.." && pwd)
t=$(mktemp -d) || exit 1; trap 'rm -rf "${t:?}"' EXIT
mkdir -p $t/bin $t/engine $t/models/unsloth/UD-IQ3_XXS
export PATH=$t/bin:$PATH Q4_BIN=$t/engine Q4_MODELS=$t/models/unsloth Q4_RAM_GIB=32
unset Q4_DISPLAY_MIB Q4_HOST Q4_PREFETCH
fail=0
check() {  # name, expected substring, actual output
  if [[ $3 == *"$2"* ]]; then echo "ok   $1"; else echo "FAIL $1: expected '$2' in:"; echo "$3"; fail=1; fi
}
stub() { printf '#!/bin/bash\n%s\n' "$2" > "$1"; chmod +x "$1"; }
stub $t/bin/nvidia-smi 'echo "6144, 5900"'
stub $t/engine/llama-fit-params 'echo "CUDA0 3000 900 300"'
touch $t/models/unsloth/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
run() { "$here/run.sh" --dry-run "$@" 2>&1; }

o=$(run)
check "default model" "UD-IQ3_XXS (pinned experts)" "$o"
check "default context" "-c 262144" "$o"
check "auto VRAM reserve" "(444 MiB reserved)" "$o"
check "local listen address" "--host 127.0.0.1" "$o"
check "fixed VRAM reserve" "(500 MiB reserved)" "$(Q4_DISPLAY_MIB=500 run)"
check "forced micro-batch" "-ub 512" "$(run --ub 512)"
check "forced micro-batch with --ctx max" "-ub 512" "$(run --ctx max --ub 512)"
check "low RAM uses mmap" "(mmap experts)" "$(Q4_RAM_GIB=16 run)"
check "engine not built" "run ./build.sh" "$(Q4_BIN=$t/nowhere run)"
stub $t/engine/llama-fit-params 'echo "boom: cannot allocate" >&2; exit 1'
check "fit-params error is shown" "boom: cannot allocate" "$(run)"
stub $t/bin/nvidia-smi 'echo "driver mismatch"; exit 9'
check "nvidia-smi failure" "did not report GPU memory" "$(run)"

# downloads: the fake aria2c writes a minimal GGUF header; FAIL=1 simulates an interrupted download
stub $t/bin/aria2c 'while [ $# -gt 0 ]; do case $1 in -d) d=$2; shift ;; -o) o=$2; shift ;; esac; shift; done
if [ "$FAIL" = 1 ]; then echo partial > "$d/$o"; touch "$d/$o.aria2"; exit 1; fi
python3 -c "import struct,sys
h = b\"GGUF\"
for k in (b\"split.no\", b\"split.count\"): h += struct.pack(\"<Q\", len(k)) + k + struct.pack(\"<IH\", 2, 0)
open(sys.argv[1], \"wb\").write(h)" "$d/$o"; rm -f "${d:?}/${o:?}.aria2"'
stub $t/bin/df 'echo h; echo "x 1 1 ${FREE_KB:-99999999} 1% /"'
export Q4_MODELS=$t/dl/unsloth
f=$Q4_MODELS/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
check "disk space check" "not enough disk space" "$(FREE_KB=1000 "$here/scripts/setup_models.sh" 2>&1)"
FAIL=1 "$here/scripts/setup_models.sh" >/dev/null 2>&1
check "interrupted download leaves no model file" "absent" "$([ -f $Q4_MODELS/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ] && echo present || echo absent)"
o=$("$here/scripts/setup_models.sh" 2>&1)
check "download resumes" "ready: UD-IQ3_XXS" "$o"
check "model and engram link exist" "yes" "$([ -f $f ] && [ -e ${f/00001-of/00002-of} ] && echo yes)"
check "second run is a no-op" "ready" "$(FAIL=1 "$here/scripts/setup_models.sh" 2>&1)"
exit $fail
