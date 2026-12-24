#!/bin/bash
# usage: dl.sh <repo> <path-in-repo> <local-dest-dir> [sha256]      (SKIP_SHA256=1 skips the check)
# Downloads to <name>.part and renames when complete, so an interrupted download is never mistaken for a model file.
set -e
repo=${1:?repo}; path=${2:?path}; dest=${3:?destination directory}
name=$(basename "$path")
mkdir -p "$dest"
final="${dest:?}/${name:?}"
part="$final.part"
# a partial file left by an older version of this script
if [ -f "$final.aria2" ]; then mv "$final" "$part"; mv "$final.aria2" "$part.aria2"; fi
# without its control file a multi-connection download cannot be resumed safely: start that one file again
[ -f "$part.aria2" ] || rm -f "${dest:?}/${name:?}.part"
aria2c -x16 -s16 -k4M --file-allocation=none --console-log-level=error --summary-interval=30 --show-console-readout=false \
  --auto-file-renaming=false --continue=true --auto-save-interval=5 -d "$dest" -o "$name.part" \
  "https://huggingface.co/$repo/resolve/main/$path"
if [ -n "$4" ] && [ "$SKIP_SHA256" != 1 ]; then
  echo "checking SHA-256 of $name"
  if [ "$(sha256sum "$part" | cut -d' ' -f1)" != "$4" ]; then
    mv "$part" "$final.bad"
    echo "SHA-256 mismatch: $final.bad is damaged, or the file on Hugging Face was replaced. Run again to download it again," >&2
    echo "or compare the hash with the file page on Hugging Face and use SKIP_SHA256=1." >&2
    exit 1
  fi
fi
mv "$part" "$final"
