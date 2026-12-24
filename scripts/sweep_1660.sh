#!/bin/bash
# Compare micro-batch sizes on the real card: prefill speed, decode speed at depth and needle retrieval.
# usage: scripts/sweep_1660.sh [doc-tokens] [ub ...]     default: 200000 tokens, ub 256 512 1024
# env: CTX (default 262144), PORT (default 8089). Stop other GPU programs first. One ub takes up to about 30 min.
set -e
cd "$(dirname "$0")/.."
tokens=${1:-200000}; [ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- 256 512 1024
CTX=${CTX:-262144}; PORT=${PORT:-8089}
mkdir -p logs; out=logs/sweep_1660.jsonl
pid=""
stop() { if [ -n "$pid" ]; then kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; pid=""; fi; }
trap stop EXIT
for ub in "$@"; do
  log=logs/sweep_ub$ub.log
  ./run.sh --ctx $CTX --ub $ub --port $PORT > $log 2>&1 &
  pid=$!
  until curl -fsS http://127.0.0.1:$PORT/health >/dev/null 2>&1; do
    kill -0 $pid 2>/dev/null || { echo "ub $ub: server did not start, see $log"; pid=""; break; }
    sleep 5
  done
  [ -n "$pid" ] || continue
  grep '^plan' $log
  if r=$(python3 scripts/longctx.py --url http://127.0.0.1:$PORT --tokens $tokens); then
    echo "{\"ub\": $ub, \"plan\": \"$(grep '^plan' $log)\", \"result\": $r}" | tee -a $out
  else
    echo "ub $ub: benchmark failed, see $log"
  fi
  stop
done
echo "results in $out"
