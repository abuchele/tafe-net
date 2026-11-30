#!/bin/bash
# Download the low-shot ImageNet benchmark files of Hariharan & Girshick (ICCV 2017) into data/lowshot/.
# Run on the transfer node:  ssh <transfer-node alias> 'bash ~/tafe-net/few-shot/fetch_lowshot.sh'  (repo: $TAFE_HOME, default ~/tafe-net)
# Source: github.com/facebookresearch/low-shot-shrink-hallucinate (archived 2023-10-31, read-only), licence
# CC BY-NC 4.0 (kept as data/lowshot/LICENSE). ImageNet itself is NOT downloaded here.
#   label_idx.json                 base / novel class split (setup 1 = validation, setup 2 = test)
#   train.json, val.json           ImageNet image lists; feature rows follow this order
#   experiment_cfgs/splitfile_{1..5}.json   the 5 trials: 20 candidate support images per class
#   code/ResNetBasic.py, code/ResNetFeat.py the ResNet-10 definition (imported by few-shot/extract_features.py)
#   models.zip (1,026,313,390 B)   their trained models; we unpack only the ResNet10_sgm entries
set -euo pipefail
P=${TAFE_HOME:-$HOME/tafe-net}
D=$P/data/lowshot
B=https://raw.githubusercontent.com/facebookresearch/low-shot-shrink-hallucinate/main
mkdir -p "$D/experiment_cfgs" "$D/code" "$D/models"
cd "$D"
get() { [ -s "$2" ] && { echo "have $2"; return; }; curl -fL --retry 3 --max-time 1800 -o "$2.part" "$1" && mv "$2.part" "$2"; }
for f in label_idx.json train.json val.json LICENSE; do get "$B/$f" "$f"; done
for i in 1 2 3 4 5; do get "$B/experiment_cfgs/splitfile_$i.json" "experiment_cfgs/splitfile_$i.json"; done
for f in ResNetBasic.py ResNetFeat.py; do get "$B/$f" "code/$f"; done
get https://dl.fbaipublicfiles.com/low-shot-shrink-hallucinate/models.zip models.zip
test "$(stat -c %s models.zip)" = 1026313390 || { echo "ERROR: models.zip size differs from 1026313390"; exit 1; }
unzip -l models.zip > models.zip.listing
echo "--- models.zip entries matching ResNet10_sgm:"; grep -i 'ResNet10_sgm' models.zip.listing || echo "(none: inspect models.zip.listing)"
unzip -n -q models.zip '*ResNet10_sgm*' -d models || echo "WARNING: no ResNet10_sgm entries unpacked; see models.zip.listing"
find models -type f | head -20
sha256sum label_idx.json train.json val.json LICENSE experiment_cfgs/*.json code/*.py models.zip > SHA256SUMS
cat SHA256SUMS
