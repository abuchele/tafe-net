#!/bin/bash
#SBATCH --job-name=tafe-check-lite
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# CPU check that the --lite-data path matches the default path and is faster (SUN and CUB). No GPU.
# usage: sbatch slurm/check_lite_data.sbatch
set -euo pipefail
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID"
python -I tools/check_lite_data.py data/zero-shot/sun data/zero-shot/cub
echo "done: $(date -Is)"
