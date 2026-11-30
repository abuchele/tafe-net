#!/bin/bash
#SBATCH --job-name=tafe-build-data
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Build compositional-zs splits + metadata from the raw downloads, then run the data checks (CPU job).
# usage: sbatch slurm/build_data.sbatch
set -euo pipefail
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
RAW=$P/data/raw
stage_env
cd "$P"
echo "host: $(hostname)  start: $(date -Is)"
# No --images: images live only in the archives (unpacked per job by extract_features.sbatch, which fails if
# any metadata image is missing). Counts are still checked against the README numbers.

python -I tools/build_compose_data.py mit-states --glove $RAW/glove/glove.6B.300d.txt \
    --natural $RAW/natural/mit-states
python -I tools/build_compose_data.py stanfordvrd --glove $RAW/glove/glove.6B.300d.txt \
    --vrd-json $RAW/vrd_json

rc=0
for d in mit-states stanfordvrd; do python -I tools/check_data.py compose data/compositional-zs/$d || rc=1; done
for d in awa1 awa2 cub sun apy; do python -I tools/check_data.py zsl data/zero-shot/$d || rc=1; done
echo "done: $(date -Is)  rc=$rc"
exit $rc
