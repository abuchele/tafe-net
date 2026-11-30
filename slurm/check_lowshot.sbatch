#!/bin/bash
#SBATCH --job-name=tafe-check-lowshot
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=00:30:00
#SBATCH --exclude=d1012
#SBATCH --output=logs/%x-%j.out
# GPU checks of few-shot/train_lowshot.py without ImageNet (tools/check_lowshot.py): pair_logits == TAFENet.forward,
# a synthetic-feature training run with checkpoint/resume, and s/iter + peak memory at the paper's sizes.
# usage: sbatch slurm/check_lowshot.sbatch [BATCH_SIZE] [--diagnose]   (default 1000)
set -euo pipefail
BS=${1:-1000}; shift || true
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m tools.check_lowshot --batch-size "$BS" "$@"
echo "done: $(date -Is)"
