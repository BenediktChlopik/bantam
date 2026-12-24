#!/bin/bash
# Compare micro-batch sizes on the real card: prefill speed, decode speed at depth and needle retrieval.
# usage: scripts/sweep_1660.sh [--save] [--quant NAME] [--ram-cache V] [doc-tokens] [ub ...]
#   default: 200000 tokens, ub 256 512 1024
#   --save   run.sh uses the winner from now on for this quant and context: the fastest decode, and among results
#            within 3% of it the fastest prefill
# env: CTX (default 262144), PORT (default 8089), LOGS (default logs). Stop other GPU programs first. One ub takes up to about 30 min.
set -e
cd "$(dirname "$0")/.."
save=0; args=()
while [ $# -gt 0 ]; do
  case $1 in
    --save) save=1; shift ;;
    --quant|--ram-cache) args+=("$1" "$2"); shift 2 ;;
    *) break ;;
  esac
done
tokens=${1:-200000}; [ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- 256 512 1024
CTX=${CTX:-262144}; PORT=${PORT:-8089}
MODELS=${Q4_MODELS:-models/unsloth}
LOGS=${LOGS:-logs}; mkdir -p "$LOGS"; out=$LOGS/sweep_1660.jsonl; now=$(mktemp)
pid=""
stop() { if [ -n "$pid" ]; then kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; pid=""; fi; }
trap 'stop; rm -f "${now:?}"' EXIT
for ub in "$@"; do
  log=$LOGS/sweep_ub$ub.log
  ./run.sh --no-tune --ctx $CTX --ub $ub --port $PORT "${args[@]}" > $log 2>&1 &
  pid=$!
  until curl -fsS http://127.0.0.1:$PORT/health >/dev/null 2>&1; do
    kill -0 $pid 2>/dev/null || { echo "ub $ub: server did not start, see $log"; pid=""; break; }
    sleep 2
  done
  [ -n "$pid" ] || continue
  grep '^plan' $log
  if r=$(python3 scripts/longctx.py --url http://127.0.0.1:$PORT --tokens $tokens); then
    echo "{\"ub\": $ub, \"plan\": \"$(grep '^plan' $log)\", \"result\": $r}" | tee -a $out $now
  else
    echo "ub $ub: benchmark failed, see $log"
  fi
  stop
  grep 'llama_moe_cache:' $log || true
done
echo "results in $out"
[ $save = 1 ] && python3 - "$now" "$MODELS/../tune.txt" "$CTX" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["result"]["needles_found"] == 3]
if not rows:
    sys.exit("nothing saved: no run found all three hidden numbers")
best = max(r["result"]["tg_at_depth"] for r in rows)
win = max((r for r in rows if r["result"]["tg_at_depth"] >= 0.97 * best), key=lambda r: r["result"]["pp"])
quant, ctx, path = win["plan"].split(":", 1)[1].split()[0], sys.argv[3], sys.argv[2]
old = [l for l in open(path)] if os.path.exists(path) else []
with open(path, "w") as f:
    f.writelines(l for l in old if l.split()[:2] != [quant, ctx])
    f.write(f"{quant} {ctx} {win['ub']}\n")
print(f"saved: {quant}, context {ctx}: micro-batch {win['ub']} ({win['result']['tg_at_depth']} tok/s decode, {win['result']['pp']} tok/s prefill)")
PY
