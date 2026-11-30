#!/bin/bash
#SBATCH --job-name=tafe-eszsl
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# ESZSL closed-form baseline on AWA2 (xlsa17), to check our data and evaluation independently of TAFE-Net.
# CPU only, no GPU. Reads data/zero-shot/awa2 (the same files the TAFE-Net runs used); writes outputs/eszsl/awa2.json.
# usage: sbatch slurm/eszsl.sbatch [DATASET]     (default awa2; any of awa1 awa2 cub sun apy)
set -euo pipefail
DS=${1:-awa2}
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
OUT=outputs/eszsl
mkdir -p "$OUT"
[ ! -e "$OUT/$DS.json" ] || { echo "ERROR: $OUT/$DS.json exists; refusing to overwrite"; exit 1; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID  dataset: $DS"
echo "data md5: $(md5sum data/zero-shot/$DS/res101.mat data/zero-shot/$DS/att_splits.mat | cut -c1-12 | tr '\n' ' ')"
python -I tools/eszsl.py data/zero-shot/$DS --out "$OUT/$DS.json"
echo "done: $(date -Is)"
