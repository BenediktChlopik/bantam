#!/bin/bash
# Tests for run.sh and scripts/setup_models.sh with stubbed GPU tools and downloader (no GPU, no network).
# The memory figures are made up: this checks the launcher logic, not real VRAM use.
# usage: scripts/test_launcher.sh
here=$(cd "$(dirname "$0")/.." && pwd)
t=$(mktemp -d) || exit 1; trap 'rm -rf "${t:?}"' EXIT
mkdir -p $t/bin $t/engine $t/models/unsloth/UD-IQ3_XXS
export PATH=$t/bin:$PATH Q4_BIN=$t/engine Q4_MODELS=$t/models/unsloth Q4_RAM_GIB=32
unset Q4_DISPLAY_MIB Q4_HOST Q4_PREFETCH Q4_GPU Q4_RAM_CACHE LLAMA_MOE_CACHE_RAM_MIB LLAMA_MOE_CACHE_RAM_PROFILE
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
check "default model loads experts dynamically" "UD-IQ3_XXS (dynamic experts, RAM pool 6758 of 13516 MiB)" "$o"
check "pool size reaches the engine" "LLAMA_MOE_CACHE_RAM_MIB=6758" "$o"
check "all experts in RAM" "(pinned experts)" "$(run --ram-cache full)"
check "fixed pool size" "RAM pool 3000 of" "$(run --ram-cache 3000)"
check "pool larger than the experts" "RAM pool 13516 of" "$(run --ram-cache 99999)"
check "no pool" "--moe-cache-cpu-share 0.8" "$(run --ram-cache off)"
check "bad pool size" "needs a size in MiB" "$(run --ram-cache lots)"
check "turbo" "expert_used_count=int:6" "$(run --turbo)"
check "GPU choice" "CUDA_VISIBLE_DEVICES=1 " "$(run --gpu 1)"
check "unknown quant" "unknown quant" "$(mkdir -p $Q4_MODELS/UD-X && touch $Q4_MODELS/UD-X/Qwen4-35B-A3B-UD-X-00001-of-00002.gguf; run --quant UD-X)"
echo "UD-IQ3_XXS 262144 256" > $t/models/tune.txt
check "tuned micro-batch" "-ub 256" "$(run)"
check "tuning is per context" "-ub 1024" "$(run --ctx 131072)"
check "ignore tuning" "-ub 1024" "$(run --no-tune)"
rm $t/models/tune.txt
# 256K with UD-IQ3_XXS as estimated in PLAN.md: caches of 140 / 310 / 400 MiB for ub 1024 / 512 / 256
stub $t/engine/llama-fit-params 'while [ $# -gt 0 ]; do case $1 in -ub) u=$2 ;; -ctk) k=$2 ;; esac; shift; done
[ "$k" = q4_0 ] || { echo "CUDA0 9000 0 0"; exit; }
case $u in 2048) m=5500 ;; 1024) m=4654 ;; 512) m=4548 ;; *) m=4490 ;; esac; echo "CUDA0 $m 0 0"'
check "tight VRAM prefers ub 512 over 256" "MoE cache 310 MiB, ub 512" "$(run)"
stub $t/engine/llama-fit-params 'echo "CUDA0 3000 900 300"'
check "default context" "-c 262144" "$o"
check "auto VRAM reserve" "(444 MiB reserved)" "$o"
check "local listen address" "--host 127.0.0.1" "$o"
check "fixed VRAM reserve" "(500 MiB reserved)" "$(Q4_DISPLAY_MIB=500 run)"
check "forced micro-batch" "-ub 512" "$(run --ub 512)"
check "forced micro-batch with --ctx max" "-ub 512" "$(run --ctx max --ub 512)"
check "16 GiB RAM still gets a pool" "RAM pool 6758 of" "$(Q4_RAM_GIB=16 run)"
check "8 GiB RAM: pool shrinks" "RAM pool 2048 of" "$(Q4_RAM_GIB=8 run)"
check "full falls back when RAM is short" "using --ram-cache auto" "$(Q4_RAM_GIB=16 run --ram-cache full)"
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
check "damaged download is rejected" "SHA-256 mismatch" "$("$here/scripts/setup_models.sh" 2>&1)"
export SKIP_SHA256=1
o=$("$here/scripts/setup_models.sh" 2>&1)
check "download resumes" "ready: UD-IQ3_XXS" "$o"
check "model and engram link exist" "yes" "$([ -f $f ] && [ -e ${f/00001-of/00002-of} ] && echo yes)"
check "second run is a no-op" "ready" "$(FAIL=1 "$here/scripts/setup_models.sh" 2>&1)"

# sweep: a stub server answers /health and the two chat requests of longctx.py; decode is slower and prefill faster with a larger ub
stub $t/engine/llama-server 'while [ $# -gt 0 ]; do case $1 in --port) p=$2 ;; -ub) u=$2 ;; esac; shift; done
exec python3 -c "
import json, re, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
p, u = int(sys.argv[1]), int(sys.argv[2])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header(\"Content-Length\", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.send({})
    def do_POST(self):
        q = self.rfile.read(int(self.headers[\"Content-Length\"])).decode()
        codes = \" \".join(re.findall(r\"door is (\\d+)\", q))
        tg = {256: 20.0, 512: 19.6, 1024: 15.0}[u]
        self.send({\"choices\": [{\"message\": {\"content\": codes}}], \"timings\": {\"prompt_n\": 1, \"prompt_per_second\": float(u), \"predicted_per_second\": tg, \"predicted_n\": 1}})
HTTPServer((\"127.0.0.1\", p), H).serve_forever()
" $p $u'
stub $t/bin/nvidia-smi 'echo "6144, 5900"'
stub $t/engine/llama-fit-params 'echo "CUDA0 3000 900 300"'
o=$(Q4_MODELS=$t/models/unsloth LOGS=$t/logs PORT=18089 "$here/scripts/sweep_1660.sh" --save 2000 2>&1)
check "sweep saves the best micro-batch" "micro-batch 512" "$o"
check "run.sh uses the sweep result" "-ub 512" "$(Q4_MODELS=$t/models/unsloth run)"
exit $fail
