#!/bin/bash
#SBATCH --job-name=tafe-check-fewshot
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# CPU checks of FewShotData (support/query split, determinism, candidate sets) on the real AWA2 files. No GPU.
# usage: sbatch slurm/check_fewshot.sbatch [DATASET]   (default awa2)
set -euo pipefail
DS=${1:-awa2}
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID  dataset: $DS"
python -I tools/check_fewshot.py data/zero-shot/$DS
echo "done: $(date -Is)"
