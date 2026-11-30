#!/bin/bash
#SBATCH --job-name=tafe-gzsl-calib
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# GZSL calibrated stacking (see tools/gzsl_calibrate.py): gamma chosen on the val-protocol model's checkpoint,
# applied to the main model. Checkpoints are the FINAL-epoch checkpoint_latest.pth.tar of each run.
# usage: sbatch slurm/gzsl_calibrate.sbatch <TAG> <MAIN_RUN_DIR> <VAL_RUN_DIR> [extra tool args, e.g. --hidden-dim 512 --att-key att]
#   *_RUN_DIR = the .../run_1 folder that holds checkpoint_latest.pth.tar (relative to the repo root)
set -euo pipefail
usage="usage: gzsl_calibrate.sbatch <TAG> <MAIN_RUN_DIR> <VAL_RUN_DIR> [tool args]"
TAG=${1:?$usage}; MAIN=${2:?$usage}; VAL=${3:?$usage}; shift 3
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
OUT=outputs/gzsl_calibrate/$TAG.json
mkdir -p outputs/gzsl_calibrate
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists; refusing to overwrite"; exit 1; }
for d in "$MAIN" "$VAL"; do [ -f "$d/checkpoint_latest.pth.tar" ] || { echo "ERROR: no checkpoint in $d"; exit 1; }; done
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID  tag: $TAG"
echo "main ckpt: $(sha256sum $MAIN/checkpoint_latest.pth.tar | cut -c1-16)  val ckpt: $(sha256sum $VAL/checkpoint_latest.pth.tar | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -I tools/gzsl_calibrate.py --data-root data/zero-shot/awa2 \
    --main-ckpt "$MAIN/checkpoint_latest.pth.tar" --val-ckpt "$VAL/checkpoint_latest.pth.tar" --out "$OUT" "$@"
echo "done: $(date -Is)"
