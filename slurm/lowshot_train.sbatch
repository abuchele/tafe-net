#!/bin/bash
#SBATCH --job-name=tafe-lowshot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=08:00:00
#SBATCH --exclude=d1012
#SBATCH --output=logs/%x-%j.out
# One TAFE-Net low-shot ImageNet run (few-shot/train_lowshot.py): n examples per novel class, trial EXPID, test setup.
# usage: sbatch -J tafe-lowshot-n<N>-e<EXPID> slurm/lowshot_train.sbatch <N> <EXPID> <SEED> [extra train args]
# Output: outputs/lowshot/<setup>-n<N>-e<EXPID>-s<SEED>${TAG:+-$TAG}. The run checkpoints every 2000 iterations; if the
# folder already holds a checkpoint and no results.json, the job RESUMES it (so a timed-out run is continued by
# resubmitting the same command); if results.json exists it refuses.
set -euo pipefail
N=${1:?n}; E=${2:?expid}; SEED=${3:?seed}; shift 3
SETUP=test
for a in "$@"; do [ "${prev:-}" = "--setup" ] && SETUP=$a; prev=$a; done
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
OUT=outputs/lowshot/$SETUP-n$N-e$E-s$SEED${TAG:+-$TAG}
if [ -e "$OUT/results.json" ]; then echo "ERROR: $OUT already finished; refusing to overwrite"; exit 1; fi
[ -e "$OUT/checkpoint.pth.tar" ] && echo "resuming $OUT"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID  out: $OUT"
echo "code sha256: $(cat few-shot/*.py models.py tafenet.py utils.py | sha256sum | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
python -m few-shot.train_lowshot --n "$N" --expid "$E" --seed "$SEED" --save-folder "$OUT" "$@"
set +x
echo "done: $(date -Is)"
