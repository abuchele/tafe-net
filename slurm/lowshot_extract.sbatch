#!/bin/bash
#SBATCH --job-name=tafe-lowshot-extract
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=04:00:00
#SBATCH --exclude=d1012
#SBATCH --output=logs/%x-%j.out
# ResNet-10 (SGM) features of one ImageNet split for the low-shot benchmark (few-shot/extract_features.py).
# usage: sbatch -J tafe-lowshot-extract-<split> slurm/lowshot_extract.sbatch <train|val> <ILSVRC2012_img_<split>.tar | Kaggle .zip | image dir> <modelfile> [extra args]
#   a .tar source is read directly (no unpacking); a directory must hold <split>/<wnid>/<file> as in <split>.json.
#   Smoke test first: add  --limit 5000  (nothing is saved) and  --time=00:30:00 -p gpu-short  on the sbatch line.
# Time limit is a guess until the smoke test measures img/s (train: 1.28M images; val: 50k).
set -euo pipefail
SPLIT=${1:?split}; SRC=${2:?source}; MODEL=${3:?modelfile}; shift 3
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID  split: $SPLIT  source: $SRC"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$SRC" in *.tar) SRCARG=(--tar "$SRC");; *.zip) SRCARG=(--zip "$SRC");; *) SRCARG=(--image-root "$SRC");; esac
python -m few-shot.extract_features --split "$SPLIT" "${SRCARG[@]}" --modelfile "$MODEL" \
  --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "done: $(date -Is)"
