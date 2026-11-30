# Sourced by the slurm/*.sbatch jobs. Shared /home and /scratch (VAST NFS) are very slow for small-file writes
# (measured 2026-11-20: ~4-5 s per 50 KB file on both, during the RC "VAST Storage Upgrade"), while node-local
# /tmp writes 2000 files in 3 s. So: keep only big single files on shared storage (env tarball, zip archives,
# feature/metadata files, logs), and unpack anything made of many small files into a per-job dir in local /tmp.
# Paths come from the environment, so the scripts name no user: TAFE_HOME = the repo on the cluster (default ~/tafe-net),
# TAFE_SCRATCH = scratch space for rebuildable files such as the env tarball (default /scratch/$USER/tafe-net).
P=${TAFE_HOME:-$HOME/tafe-net}
S=${TAFE_SCRATCH:-/scratch/${USER:-$(id -un)}/tafe-net}           # scratch: purged monthly, not backed up; holds only rebuildable files
ENV_TAR=$S/envs/tafenet.tar
IN=$P/data/_incoming
JOBTMP=/tmp/tafe-${SLURM_JOB_ID:-$$}
mkdir -p "$JOBTMP"
trap 'rm -rf "$JOBTMP"' EXIT
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  lib.sh start: $(date -Is)"
# A stalled NFS read must fail the job fast, not hold an idle GPU (2026-11-20: job 12014384 sat 1h+ with an empty log
# on d1012 and triggered an RC idle-GPU warning). Staging normally takes 5-30 s.
STAGE_TIMEOUT=${STAGE_TIMEOUT:-600}

# Unpack the env tarball into $JOBTMP/env and put it on PATH (no conda activate needed; we call `python`).
stage_env() {
  [ -f "$ENV_TAR" ] || { echo "ERROR: $ENV_TAR missing; run slurm/setup_env.sbatch first"; exit 1; }
  local t0=$SECONDS
  timeout "$STAGE_TIMEOUT" tar -xf "$ENV_TAR" -C "$JOBTMP" \
    || { echo "ERROR: env staging failed or exceeded ${STAGE_TIMEOUT}s on $(hostname)"; exit 1; }
  export PATH=$JOBTMP/env/bin:$PATH
  export PYTHONNOUSERSITE=1
  # conda-forge OpenSSL looks for CA certs under the BUILD prefix, which no longer exists after unpacking elsewhere
  # (2026-11-20: CERTIFICATE_VERIFY_FAILED). Point it at the env's own bundle; verification stays on.
  [ -f "$JOBTMP/env/ssl/cacert.pem" ] && export SSL_CERT_FILE=$JOBTMP/env/ssl/cacert.pem
  echo "env staged from $ENV_TAR in $((SECONDS - t0))s: $(python -c 'import sys; print(sys.executable)')"
}

# Unpack the images of one compositional dataset into $JOBTMP/images/<ds>; prints that path last.
stage_images() {
  local ds=$1 t0=$SECONDS d=$JOBTMP/images/$1
  mkdir -p "$d"
  case $ds in
    mit-states)
      timeout "$STAGE_TIMEOUT" unzip -q "$IN/mitstates_hf/download" 'dataset/mitstates/images/*' -d "$d/_z"
      mv "$d/_z/dataset/mitstates/images" "$d/root"; rm -rf "$d/_z" ;;
    stanfordvrd)
      timeout "$STAGE_TIMEOUT" unzip -q "$IN/nesy4vrd/download" 'vrd_images/*' -d "$d/_z"
      mkdir -p "$d/root"
      for s in train test; do
        mkdir -p "$d/_z/$s"; unzip -q "$d/_z/vrd_images/vrd_${s}_images.zip" -d "$d/_z/$s"
        img=$(find "$d/_z/$s" -type f -name '*.jpg' -print -quit)
        mv "$(dirname "$img")" "$d/root/${s}_images"
      done
      rm -rf "$d/_z" ;;
    *) echo "ERROR: stage_images: unknown dataset $ds"; exit 1 ;;
  esac
  echo "images staged for $ds in $((SECONDS - t0))s: $(find "$d/root" -type f | wc -l) files" >&2
  echo "$d/root"
}
