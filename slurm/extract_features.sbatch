#!/bin/bash
#SBATCH --job-name=tafe-feats
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Extract ImageNet-pretrained backbone features for one compositional dataset (replaces the locked
# upstream features; see tools/extract_features.py for the choices). All backbones share one decode pass.
# usage: sbatch -J tafe-feats-<dataset> slurm/extract_features.sbatch <mit-states|stanfordvrd> [ARCH ...]
#        default ARCHs: resnet18 resnet50 resnet101 dla34 dla102
set -euo pipefail
usage="usage: extract_features.sbatch <mit-states|stanfordvrd> [ARCH ...]"
DS=${1:?$usage}; shift
case $DS in mit-states|stanfordvrd) ;; *) echo "$usage"; exit 1;; esac
ARCHS=("$@"); [ ${#ARCHS[@]} -gt 0 ] || ARCHS=(resnet18 resnet50 resnet101 dla34 dla102)
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
# Pretrained weights come from data/weights (uploaded via the transfer node); no downloads from this job.
export HF_HUB_OFFLINE=1 TORCH_HOME=$JOBTMP/torch HF_HOME=$JOBTMP/hf
cd "$P"
echo "host: $(hostname)  start: $(date -Is)"
stage_env
IMG=$(stage_images "$DS")                                  # node-local /tmp copy, removed at job exit
echo "args: DS=$DS ARCHS=${ARCHS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv

python -I tools/check_data.py compose data/compositional-zs/$DS                    # preflight
python -I tools/extract_features.py data/compositional-zs/$DS --images "$IMG" --archs "${ARCHS[@]}" --workers 8
for a in "${ARCHS[@]}"; do python -I tools/check_data.py compose data/compositional-zs/$DS --feat $a; done
echo "done: $(date -Is)"
