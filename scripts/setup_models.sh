#!/bin/bash
# Download + prepare model files for run.sh.
# usage: scripts/setup_models.sh [QUANT...]   (default: UD-IQ3_XXS)   QUANT = UD-IQ2_XXS UD-IQ2_M UD-Q2_K_XL UD-IQ3_XXS UD-Q3_K_XL UD-IQ4_XS UD-Q4_K_XL mixA mixB,
#   UD-IQ3_XXS-lean, UD-IQ2_M-lean (byte-exact experts, trunk Q8_0 -> Q6_K, output head -> Q4_K: more VRAM for the expert cache)
# - the engram (per-layer token embedding) table is the same 10.7 GiB IQ4_NL file for every quant <= Q4: it is downloaded
#   once, stamped as split 2/2 and symlinked next to each main file (no --ple needed, one copy on disk)
# - mixA / mixB are spliced locally from UD-IQ2_XXS + UD-IQ2_M (byte-exact tensors, see progress.md §5.15)
set -e
cd "$(dirname "$0")/.."
R=unsloth/Qwen4-35B-A3B-GGUF
M=${Q4_MODELS:-models/unsloth}
C=$M/../custom
E=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
command -v aria2c >/dev/null || { echo "install aria2c (much faster than plain HF downloads)"; exit 1; }
[ $# -gt 0 ] || set -- UD-IQ3_XXS

# approximate download sizes in MiB (docs/lab-notebook.md §2.1), used for the free-space check
declare -A SIZE=( [engram]=10990 [UD-IQ2_XXS]=11320 [UD-IQ2_M]=14390 [UD-Q2_K_XL]=15400 [UD-IQ3_XXS]=16400 [UD-Q3_K_XL]=18450 [UD-IQ4_XS]=19570 [UD-Q4_K_XL]=23570 )
# SHA-256 from the Hugging Face API, 2026-12-24
declare -A SHA=( [engram]=da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b
  [UD-IQ3_XXS]=baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30
  [UD-IQ2_M]=01099c649b59bf60a5560403b198c0b95267fa631393d108e8ad2580b130be38
  [UD-IQ2_XXS]=a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b )
main_file() { echo "$M/$1/Qwen4-35B-A3B-$1-00001-of-00002.gguf"; }
complete() { [ -f "$1" ] && [ ! -f "$1.aria2" ]; }
have_mib() { local k=0 f; for f in "$1" "$1.part"; do [ -f "$f" ] && k=$(( k + $(du -k "$f" | cut -f1) )); done; echo $(( k / 1024 )); }

need=0
complete "$E" || need=$(( need + ${SIZE[engram]} - $(have_mib "$E") ))
for q in "$@"; do
  case $q in
    mix*) continue ;;
    UD-IQ3_XXS-lean|UD-IQ2_M-lean) q=${q%-lean}; need=$(( need + ${SIZE[$q]} )) ;;
  esac
  [ -n "${SIZE[$q]}" ] || { echo "unknown quant $q"; exit 1; }
  complete "$(main_file $q)" || need=$(( need + ${SIZE[$q]} - $(have_mib "$(main_file $q)") ))
done
if [ $need -gt 0 ]; then
  mkdir -p "$M"
  free=$(df -Pk "$M" | awk 'NR==2{print int($4/1024)}')
  [ "$free" -ge "$need" ] || { echo "not enough disk space in $M: need about $need MiB, $free MiB free"; exit 1; }
fi

complete "$E" || scripts/dl.sh $R engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file $M/engram ${SHA[engram]}
python3 scripts/set_split.py "$E" 2 2   # idempotent; also repairs a run that stopped right after the download
get() {  # unsloth quant
  local q=$1
  complete "$(main_file $q)" || scripts/dl.sh $R $q/Qwen4-35B-A3B-$q-00001-of-00002.gguf $M/$q ${SHA[$q]}
  ln -sf ../engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file $M/$q/Qwen4-35B-A3B-$q-00002-of-00002.gguf
}
for q in "$@"; do
  case $q in
    mixA|mixB)
      get UD-IQ2_XXS; get UD-IQ2_M
      rx='ffn_down_exps'; [ $q = mixB ] && rx='ffn_(gate|up)_exps'
      mkdir -p $C/$q
      python3 scripts/gguf_splice.py $M/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        $M/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf "$rx" $C/$q/Qwen4-35B-A3B-$q-00001-of-00002.gguf
      ln -sf ../../$(basename $M)/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file $C/$q/Qwen4-35B-A3B-$q-00002-of-00002.gguf ;;
    UD-*-lean)
      get ${q%-lean}
      out=$C/$q/Qwen4-35B-A3B-$q-00001-of-00002.gguf
      mkdir -p $C/$q
      if [ ! -f "$out" ]; then
        python3 scripts/requant_trunk.py "$(main_file ${q%-lean})" "$out.part" --head Q4_K
        mv "$out.part" "$out"
      fi
      ln -sf ../../$(basename $M)/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file $C/$q/Qwen4-35B-A3B-$q-00002-of-00002.gguf ;;
    UD-*) get $q ;;
    *) echo "unknown quant $q"; exit 1 ;;
  esac
done
echo "ready: $*"
