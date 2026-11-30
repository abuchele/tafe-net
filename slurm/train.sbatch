#!/bin/bash
#SBATCH --job-name=tafe-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Train (and evaluate every epoch) one configs.json entry with a fixed seed.
# Output: outputs/<CFG>/s<SEED>/<dataset>/<arch>/<CFG>/run_1/ (one save folder per job, so no run_id race).
# The optimizer state is not checkpointed, so a run must finish inside one job: size --time from the smoke test.
# usage: sbatch -J tafe-<CFG>-s<SEED> slurm/train.sbatch <CFG> <SEED> [extra train args, e.g. --epochs 2]
#   ZSL configs are short: add  -p gpu-short --time=02:00:00  on the sbatch line.
set -euo pipefail
usage="usage: train.sbatch <CFG> <SEED> [extra args]"
CFG=${1:?$usage}; SEED=${2:?$usage}; shift 2
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
stage_env
cd "$P"
OUT=outputs/$CFG/s$SEED${TAG:+-$TAG}
if [ -e "$OUT" ]; then echo "ERROR: $OUT exists; refusing to mix runs (set TAG=... or remove it)"; exit 1; fi

# configs.json entry -> argv ("" values are bare flags). The module comes from the "python3" key.
mapfile -t ARGV < <(python -I - "$CFG" <<'EOF'
import json, sys
c = json.load(open('configs.json'))[sys.argv[1]]
for k, v in c.items():
    if k == 'python3':
        print('-m'); print(v.split()[-1])
    else:
        print(k)
        if v != '':
            print(v)
EOF
)
echo "host: $(hostname)  start: $(date -Is)  job: $SLURM_JOB_ID"
echo "code sha256: $(cat compositional-zs/*.py zero-shot/*.py models.py tafenet.py utils.py configs.json 2>/dev/null | sha256sum | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set -x
python "${ARGV[@]}" --save-folder "$OUT" --seed "$SEED" "$@"
set +x
echo "done: $(date -Is)"
