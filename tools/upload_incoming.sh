#!/bin/bash
# Upload verified downloads from data/_incoming/ to the cluster through its transfer node (ssh alias in
# $TAFE_XFER_HOST, default explorer-transfer), resuming with sftp `reput`, then compare sha256 on both ends.
# usage: bash tools/upload_incoming.sh [name ...]      (default: every verified source)
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${TAFE_XFER_HOST:-explorer-transfer}
RDIR=${TAFE_REMOTE_DIR:-tafe-net}/data/_incoming      # remote repo, relative to the remote home unless absolute
SSH_OPTS=(-o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ConnectTimeout=30)

names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  for v in data/_incoming/*/VERIFIED; do names+=("$(basename "$(dirname "$v")")"); done
fi

for name in "${names[@]}"; do
  d=data/_incoming/$name
  [ -f "$d/VERIFIED" ] || { echo "ERROR: [$name] not verified locally"; exit 1; }
  local_sha=$(sed -n 's/.*sha256=\([0-9a-f]*\).*/\1/p' "$d/VERIFIED")
  size=$(stat -f %z "$d/download")
  ssh "${SSH_OPTS[@]}" $HOST "mkdir -p $RDIR/$name"
  if [ "$(ssh "${SSH_OPTS[@]}" $HOST "cat $RDIR/$name/UPLOADED 2>/dev/null | cut -d' ' -f1")" = "$local_sha" ]; then
    echo "[$name] already uploaded and verified"; continue
  fi
  echo "[$name] $(date '+%H:%M:%S') uploading $size bytes"
  for try in $(seq 1 30); do
    rsize=$(ssh "${SSH_OPTS[@]}" $HOST "stat -c %s $RDIR/$name/download 2>/dev/null || echo 0")
    [ "$rsize" = "$size" ] && break
    if [ "$rsize" -gt "$size" ]; then echo "ERROR: [$name] remote larger than local"; exit 1; fi
    cmd=put; [ "$rsize" -gt 0 ] && cmd=reput
    sftp "${SSH_OPTS[@]}" -q -b - $HOST <<< "$cmd $d/download $RDIR/$name/download" || echo "[$name] sftp attempt $try interrupted at remote size $rsize"
  done
  [ "$rsize" = "$size" ] || [ "$(ssh "${SSH_OPTS[@]}" $HOST "stat -c %s $RDIR/$name/download")" = "$size" ] \
    || { echo "ERROR: [$name] size mismatch after retries"; exit 1; }
  remote_sha=$(ssh "${SSH_OPTS[@]}" $HOST "sha256sum $RDIR/$name/download | cut -d' ' -f1")
  [ "$remote_sha" = "$local_sha" ] || { echo "ERROR: [$name] sha256 mismatch local=$local_sha remote=$remote_sha"; exit 1; }
  sftp "${SSH_OPTS[@]}" -q -b - $HOST <<< "put $d/VERIFIED $RDIR/$name/VERIFIED"
  ssh "${SSH_OPTS[@]}" $HOST "echo '$remote_sha  uploaded $(date -u +%FT%TZ)' > $RDIR/$name/UPLOADED"
  echo "[$name] $(date '+%H:%M:%S') OK  sha256 matches on both ends"
done
echo "upload done $(date '+%H:%M:%S')"
