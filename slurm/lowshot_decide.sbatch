#!/bin/bash
#SBATCH --job-name=tafe-lowshot-decide
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# CPU only, standard-library python3: apply the pre-registered rule in tools/lowshot_decide.py to the low-shot
# validation runs, write outputs/lowshot/decision.json, and submit the 10 test runs + a collector job.
# usage: sbatch --dependency=afterany:<validation job ids> slurm/lowshot_decide.sbatch [--dry-run]
set -euo pipefail
cd "${TAFE_HOME:-$HOME/tafe-net}"
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID"
python3 tools/lowshot_decide.py "$@"
echo "done: $(date -Is)"
