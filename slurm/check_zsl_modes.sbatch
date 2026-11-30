#!/bin/bash
#SBATCH --job-name=tafe-check-zsl
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# CPU checks of the new ZSData modes (feat_norm, att+glove, protocol=val) on the real AWA2 files. No GPU.
# usage: sbatch slurm/check_zsl_modes.sbatch
set -euo pipefail
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID"
python -I tools/check_zsl_modes.py data/zero-shot/awa2 data/raw/glove/glove.6B.300d.txt
echo "done: $(date -Is)"
