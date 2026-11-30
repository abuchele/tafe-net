#!/bin/bash
#SBATCH --job-name=tafe-extract-data
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Re-verify and extract the dataset archives (CPU job, no network). Archives were downloaded and verified
# locally (tools/fetch_local.sh) and uploaded through the transfer node (tools/upload_incoming.sh), per the
# Explorer rule that transfers go via xfer. Archives are untrusted: unzip/tar refuse absolute and ../ paths,
# nothing from them is executed. Archives are kept (deleting needs approval). Re-runnable: finished steps are skipped.
# usage: sbatch slurm/extract_data.sbatch
set -euo pipefail
P=${TAFE_HOME:-$HOME/tafe-net}
IN=$P/data/_incoming
RAW=$P/data/raw
mkdir -p "$RAW" "$P/data/zero-shot"
echo "host: $(hostname)  start: $(date -Is)"

echo "== verifying archives against the local sha256"
for name in natural vrd_json xlsa17 glove mitstates_hf nesy4vrd; do
  want=$(sed -n 's/.*sha256=\([0-9a-f]*\).*/\1/p' "$IN/$name/VERIFIED")
  got=$(sha256sum "$IN/$name/download" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$got" ] || { echo "ERROR: [$name] sha256 $got != $want"; exit 1; }
  echo "[$name] OK $got"
done

echo "== extracting"
# zero-shot: xlsa17 -> data/raw/xlsa17, lowercase links in data/zero-shot/ (the loader uses e.g. 'awa2')
if [ ! -d "$RAW/xlsa17" ]; then mkdir "$RAW/xlsa17.tmp"; unzip -q "$IN/xlsa17/download" -d "$RAW/xlsa17.tmp"; mv "$RAW/xlsa17.tmp" "$RAW/xlsa17"; fi
for D in AWA1 AWA2 CUB SUN APY; do
  src=$(find "$RAW/xlsa17" -maxdepth 3 -type d -name "$D" | head -1)
  [ -n "$src" ] || { echo "ERROR: $D not found in xlsa17"; exit 1; }
  l=$P/data/zero-shot/$(echo "$D" | tr A-Z a-z)
  [ -L "$l" ] || ln -s "$src" "$l"
done
# MIT-States natural split + metadata
if [ ! -d "$RAW/natural" ]; then mkdir "$RAW/natural.tmp"; tar -xzf "$IN/natural/download" -C "$RAW/natural.tmp" --no-same-owner; mv "$RAW/natural.tmp" "$RAW/natural"; fi
# VRD annotations
if [ ! -d "$RAW/vrd_json" ]; then mkdir "$RAW/vrd_json.tmp"; unzip -q "$IN/vrd_json/download" -d "$RAW/vrd_json.tmp"; mv "$RAW/vrd_json.tmp" "$RAW/vrd_json"; fi
# Images are NOT unpacked here: shared storage is too slow for ~58k small files. extract_features.sbatch
# unpacks them from the archives into node-local /tmp (slurm/lib.sh stage_images).
# GloVe 300d only
if [ ! -f "$RAW/glove/glove.6B.300d.txt" ]; then
  mkdir -p "$RAW/glove"; unzip -q "$IN/glove/download" glove.6B.300d.txt -d "$RAW/glove"
fi

echo "== counts"
echo "GloVe 300d lines: $(wc -l < "$RAW/glove/glove.6B.300d.txt") (expect 400000)"
ls -l "$P/data/zero-shot"
du -sh "$IN"
echo "done: $(date -Is)"
