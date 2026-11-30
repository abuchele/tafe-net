#!/bin/bash
#SBATCH --job-name=tafe-setup-env
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Build the project env in node-local /tmp (shared storage is too slow for many small files, see slurm/lib.sh),
# save it as ONE tar file on scratch ($ENV_TAR), then prove the tarball works from a different path (each job
# unpacks it into its own /tmp dir) by running the smoke test from a fresh unpack.
# Choices (ours): Python 3.11 from conda-forge only; torch 2.5.1 + cu121 wheels (upstream used torch 1.1).
# usage: sbatch slurm/setup_env.sbatch
set -euo pipefail
source "${TAFE_HOME:-$HOME/tafe-net}/slurm/lib.sh"
[ -e "$ENV_TAR" ] && { echo "ERROR: $ENV_TAR already exists"; exit 1; }
echo "host: $(hostname)  start: $(date -Is)"

module load anaconda3/2024.06
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$JOBTMP/pkgs PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1
B=$JOBTMP/build/env
conda create -y -q -p "$B" -c conda-forge --override-channels python=3.11 pip
"$B/bin/python" -m pip install -q --no-input torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$B/bin/python" -m pip install -q --no-input numpy==1.26.4 scipy==1.14.1 tqdm==4.66.5 timm==1.0.11
echo "built in ${SECONDS}s, $(du -sh "$B" | cut -f1)"

mkdir -p "$S/envs" "$P/envs"
"$B/bin/python" -m pip freeze > "$P/envs/tafenet.freeze.txt"
tar -cf "$ENV_TAR.tmp" -C "$JOBTMP/build" env
mv "$ENV_TAR.tmp" "$ENV_TAR"
echo "wrote $ENV_TAR ($(du -h "$ENV_TAR" | cut -f1)) at ${SECONDS}s"
rm -rf "$JOBTMP/build" "$JOBTMP/pkgs"

stage_env       # fresh unpack at a different path: this is exactly what every later job does
cd "$P"
python -I - <<'PY'
import sys; sys.path.insert(0, '.')
import torch, torchvision, scipy, numpy, timm, tqdm
print('python', sys.version.split()[0], 'torch', torch.__version__, 'torchvision', torchvision.__version__,
      'scipy', scipy.__version__, 'numpy', numpy.__version__, 'timm', timm.__version__)
print('torch CUDA build', torch.version.cuda, '| cuda available here:', torch.cuda.is_available())
# TAFE-Net forward/backward on CPU: catches in-place autograd errors under modern torch
import models
m = models.tafenet_default(600, 2048, 2048, 2048)
x, e = torch.randn(8, 2048), torch.randn(8, 600)
out, w = m(x, e)
loss = out.mean() + w[-1].mean()
loss.backward()
print('tafenet forward/backward OK, out', tuple(out.shape), 'n weights', len(w))
PY
echo "done: $(date -Is)  total ${SECONDS}s"
