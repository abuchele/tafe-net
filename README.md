# TAFE-Net reproduction

This repository reproduces **TAFE-Net: Task-Aware Feature Embeddings for Low Shot Learning** (Wang et al., CVPR 2019,
[arXiv 1904.05967](https://arxiv.org/abs/1904.05967)). It starts from the authors' released code
([ucbdrive/tafe-net](https://github.com/ucbdrive/tafe-net)) and adds:

- data pipelines that rebuild the inputs from public sources (the upstream feature bundles are no longer accessible);
- SLURM job scripts for Northeastern's Explorer cluster;
- fixes and ablations for the zero-shot (AWA2) gap;
- an AWA2 few-shot extension;
- an ImageNet low-shot trainer for the paper's few-shot experiment (Sec. 4.3), which was never released.

The original README, with the paper's result tables, is kept as [`README_UPSTREAM.md`](README_UPSTREAM.md).

---

## 1. What is reproduced, and where it stands

All numbers are single runs unless marked. "Final" is the last epoch or iteration; the released code also reports a
"best" epoch, which it selects **on the test set**, so final is the honest number.

| Experiment | Paper | Ours | Status |
|---|---|---|---|
| Compositional ZSL, MIT-States / StanfordVRD, 4 backbones | README table | MIT-States plain top-1 within ~0.2 of the paper on all 4 backbones; StanfordVRD r101 matches, the others 1–2.2 below | done (seed 0); features re-extracted |
| AWA2 ZSL top-1 | 69.3 | released config 30.5 final; with fixes 53.4 final (56–61 peak) | done; gap not closed |
| AWA2 GZSL H | 52.2 | released config 30.6 final; with fixes 47.0 final, 53.1 best-epoch (test-selected) | done |
| AWA1, CUB, SUN, aPY (ZSL / GZSL) | README table | run with the AWA2 fixes, hyperparameters copied from AWA2 | done; run `tools/collect_results.py` |
| AWA2 few-shot extension (K = 0–10 images per unseen class) | not in paper | see §5.4 | done |
| ImageNet low-shot, n = 1, 2 (Table 6) | novel top-5 43.0 / 53.9 | v1 base-only n = 1: ~30 (4 trials) | v2 episodic trainer in validation |

The two code problems found on AWA2 are both in the released ZSL trainer and are off by default (so released behaviour
stays reproducible): the loss applies a sigmoid twice (`--loss bce` fixes it), and image features are fed unnormalised
(`--feat-norm l2`). Each cost about 23 points of ZSL top-1 on its own.

---

## 2. Repository layout

```
tafenet.py, models.py        TAFE-Net model (models.tafenet_default, tafenet_apy)
utils.py                     metrics, checkpointing
configs.json                 one entry per experiment (flags passed to the trainer)
launch.py                    upstream launcher (not used by the SLURM jobs)
compositional-zs/            compositional ZSL trainer + loader
zero-shot/
  train_zsl.py, zsl_data.py      ZSL / GZSL trainer + xlsa17 loader
  train_fewshot.py, fewshot_data.py   AWA2-style few-shot extension (K images per unseen class)
few-shot/
  fetch_lowshot.sh           downloads the Hariharan & Girshick low-shot benchmark files
  extract_features.py        ResNet-10 (SGM) features of ImageNet for that benchmark
  train_lowshot.py           ImageNet low-shot trainer, v2 (episodic, base classes only)
  train_lowshot_v1.py        previous version (kept to reproduce earlier runs)
slurm/                       one sbatch script per job type (see §3)
tools/                       data fetch/upload, data checks, ESZSL baseline, calibration, result collectors, plots
slides/                      LaTeX tables and the results deck
data/, outputs/, logs/       not committed
```

---

## 3. Setup

### 3.1 Requirements

The cluster environment (built by `slurm/setup_env.sbatch`): Python 3.11, torch 2.5.1 (CUDA 12.1 wheels),
torchvision 0.20.1, numpy 1.26.4, scipy 1.14.1, tqdm, timm. The exact package list is written to
`envs/tafenet.freeze.txt`. Upstream used torch 1.1; the code has been updated where modern torch required it.

To run locally instead of on SLURM, install the same packages and call the trainers directly (§5 shows the
`python -m ...` commands that the sbatch scripts wrap).

### 3.2 Cluster settings

The scripts name no user or account. They read these environment variables (set them in your cluster shell profile):

| Variable | Used by | Default |
|---|---|---|
| `SBATCH_ACCOUNT` | `sbatch` itself: the Slurm account to charge (or pass `-A <account>` on each `sbatch`) | your default account |
| `TAFE_HOME` | all jobs: the repo on the cluster | `~/tafe-net` |
| `TAFE_SCRATCH` | `slurm/lib.sh`: scratch space for rebuildable files (the env tarball) | `/scratch/$USER/tafe-net` |
| `TAFE_XFER_HOST` | `tools/upload_incoming.sh` (run locally): SSH alias of the cluster's transfer node | `explorer-transfer` |
| `TAFE_REMOTE_DIR` | `tools/upload_incoming.sh`: the repo on the cluster, relative to your remote home | `tafe-net` |

Submit every job **from the repo root** (`cd $TAFE_HOME` first), and create `logs/` there once (`mkdir -p logs`). The
job logs are written to `logs/<job name>-<job id>.out`, a path relative to where `sbatch` was run. The headers request
partitions and GPU types that exist on Explorer (`gpu`, `gpu-short`, `short`, `v100-sxm2`); change them for another
cluster.

Cluster rules that shaped the scripts:
- file transfers go through a dedicated transfer node, never the login node;
- shared storage is slow for many small files, so the env and image archives are unpacked per job into node-local `/tmp`;
- nothing runs on login nodes.

### 3.3 Build the environment

```bash
sbatch slurm/setup_env.sbatch          # CPU job; writes $S/envs/tafenet.tar and runs an import + forward/backward smoke test
```

Every later job calls `stage_env` from `slurm/lib.sh`, which unpacks that tarball into `/tmp/tafe-$SLURM_JOB_ID`.

---

## 4. Getting the data

### 4.1 Zero-shot and compositional data (xlsa17, MIT-States, StanfordVRD, GloVe)

The upstream Google Drive bundles are access-locked, so everything is rebuilt from public sources.
Downloads happen on a local machine, are checked, then uploaded through the transfer node.

```bash
# 1. local machine: download each source into data/_incoming/<name>/download and verify it
bash tools/fetch_local.sh                    # or: bash tools/fetch_local.sh xlsa17 glove
#    sources: xlsa17 (Xian et al. proposed splits + ResNet-101 features), MIT-States natural split,
#    VRD json annotations, GloVe 6B, MIT-States images (Hugging Face mirror), NeSy4VRD images (Zenodo)

# 2. local machine: upload through the transfer node; sha256 is compared on both ends
bash tools/upload_incoming.sh

# 3. cluster: re-verify and extract (CPU). Creates data/zero-shot/{awa1,awa2,cub,sun,apy} links into xlsa17
sbatch slurm/extract_data.sbatch

# 4. cluster: build the compositional splits/metadata and run the data checks on all 7 datasets
sbatch --dependency=afterok:<extract job> slurm/build_data.sbatch
```

`tools/check_data.py` checks every dataset against the published split sizes (for xlsa17: Xian et al., TPAMI 2018,
Table 2). For example, AWA2 has 37,322 images, 85 attributes, 23,527 trainval, 5,882 test-seen and 7,913 test-unseen.

**Compositional features only:** extract ImageNet-pretrained backbone features from the images (GPU). Pretrained
weights must already be in `data/weights` (uploaded the same way; the job does not download).

```bash
sbatch -J tafe-feats-mit slurm/extract_features.sbatch mit-states          # resnet18/50/101, dla34/102 by default
sbatch -J tafe-feats-vrd slurm/extract_features.sbatch stanfordvrd
```

The AWA2 experiments need only steps 1–3 (xlsa17 ships its own ResNet-101 features). Step 4 is still worth running
for its checks.

### 4.2 ImageNet low-shot benchmark (few-shot experiment only)

You need the benchmark files of Hariharan & Girshick (ICCV 2017), ImageNet-1K images, and their ResNet-10 checkpoint.

```bash
# benchmark files + ResNet-10 (SGM) checkpoint, on the transfer node (CC BY-NC 4.0; kept as data/lowshot/LICENSE)
ssh $TAFE_XFER_HOST 'bash ~/tafe-net/few-shot/fetch_lowshot.sh'
```

**ImageNet** came from Kaggle, because image-net.org was unreachable from the cluster:
1. Accept the rules of the Kaggle competition `imagenet-object-localization-challenge`.
2. Create a Kaggle API token on the cluster. Keep it private.
3. On the transfer node, download the competition zip (about 155 GB) to scratch. We used the Kaggle CLI from a small venv.

The zip is read in place; it is never unpacked.

```bash
# features: val first (50k images, under 1 min), then train (only the 556,610 images the benchmark uses, about 6 min)
Z=/scratch/<user>/tafe-net/imagenet/imagenet-object-localization-challenge.zip
M=data/lowshot/models/models/checkpoints/ResNet10_sgm/89.tar
sbatch -J tafe-lowshot-extract-val   slurm/lowshot_extract.sbatch val   $Z $M
sbatch -J tafe-lowshot-extract-train slurm/lowshot_extract.sbatch train $Z $M     # add --dependency=afterok:<val job>
```

Output: `data/lowshot/features/ResNet10_sgm/{train,val}_{feats,labels,used}.npy`. The extractor checks that every
image it needs was found and written once. It also checks the checkpoint's own 389-class accuracy (72.5% top-1).

---

## 5. Running experiments

### 5.1 How a training job works

```bash
sbatch -J tafe-<CFG>-s<SEED> [-p gpu-short --time=02:00:00] slurm/train.sbatch <CFG> <SEED> [extra trainer flags]
```

- `<CFG>` is a key of `configs.json`; its flags are passed to the trainer, then `[extra trainer flags]` are appended.
- Output goes to `outputs/<CFG>/s<SEED>[-<TAG>]/<dataset>/<arch>/<CFG>/run_1/`. The folder contains `log_train.txt`, checkpoints and (few-shot) `results.json`.
  Set `TAG=...` in the environment to keep several runs of one config apart. The job refuses to overwrite an existing folder.
- Evaluation runs after every epoch. Optimizer state is not checkpointed, so a run must finish inside one job.
- Typical times on a V100: AWA2 ZSL or GZSL, 60 epochs, about 20–30 min. Use `gpu-short` with a 2 h limit.

Summarise all runs (final and code-selected best epoch, next to the paper's numbers):

```bash
python3 -I tools/collect_results.py outputs
```

### 5.2 AWA2 zero-shot (ZSL and GZSL)

| Config | What it is |
|---|---|
| `awa2-zsl`, `awa2-gzsl` | the released configs, unchanged (`original_att`, double sigmoid, raw features, hidden 512) |
| `awa2-zsl-paper`, `awa2-gzsl-paper` | released configs with the paper's stated hidden size 2048 |
| `awa2-zsl-att-bce` | `att` attributes + loss fix |
| `awa2-zsl-att-l2` | `att` attributes + L2-normalised features |
| `awa2-zsl-att-bce-l2` | both fixes (the "fixed" ZSL setup) |
| `awa2-gzsl-fix` | GZSL with both fixes |
| `awa2-gzsl-val`, `awa2-gzsl-fix-val` | validation twins (pseudo-unseen classes from `val_loc`; used only to choose the calibration γ) |
| `awa2-zsl-glove`, `awa2-zsl-glove-fix` | attributes + GloVe class-name embedding (did not help) |

Released baseline, then the fixed setup:

```bash
sbatch -J tafe-awa2-zsl-s0        -p gpu-short --time=02:00:00 slurm/train.sbatch awa2-zsl 0
sbatch -J tafe-awa2-gzsl-s0       -p gpu-short --time=02:00:00 slurm/train.sbatch awa2-gzsl 0
sbatch -J tafe-awa2-zsl-fix-s0    -p gpu-short --time=02:00:00 slurm/train.sbatch awa2-zsl-att-bce-l2 0
sbatch -J tafe-awa2-gzsl-fix-s0   -p gpu-short --time=02:00:00 slurm/train.sbatch awa2-gzsl-fix 0
```

The trainer flags behind the fixes, all defaulting to the released behaviour:

| Flag | Values | Effect |
|---|---|---|
| `--att-key` | `auto` (released: `original_att`), `att` | which xlsa17 attribute matrix describes a class |
| `--loss` | `logits` (released), `bce` | `bce` removes the double sigmoid |
| `--feat-norm` | `none` (released), `l2` | L2-normalise image features |
| `--class-desc` | `att`, `att+glove` | append a GloVe class-name embedding (needs `--emb-dim 385`) |
| `--protocol` | `test`, `val` | `val` trains a validation twin |
| `--lite-data` | off / on | identical numbers, much faster data loading on SUN/CUB |

**Independent data check (ESZSL baseline, CPU, about 1 min):**

```bash
sbatch slurm/eszsl.sbatch awa2      # writes outputs/eszsl/awa2.json
```

ESZSL reached 58.2% on our AWA2 files (`att` attributes, L2 features), against the published 58.6. This confirms the
data and evaluation are sound, so the TAFE-Net gap lies in its training setup.

**GZSL calibration (optional, not in the paper).** Calibrated stacking: subtract γ from the seen-class logits. γ is
chosen on the validation twin with a rule fixed beforehand (centre of the plateau where validation H is within 1 point
of its maximum), then applied once to the test model.

```bash
R=outputs/awa2-gzsl-fix/s0/awa2/tafenet_default/awa2-gzsl-fix/run_1
V=outputs/awa2-gzsl-fix-val/s0/awa2/tafenet_default/awa2-gzsl-fix-val/run_1
sbatch slurm/gzsl_calibrate.sbatch awa2-gzsl-fix $R $V --att-key att --feat-norm l2
# writes outputs/gzsl_calibrate/awa2-gzsl-fix.json (the test-selected "oracle" γ is reported too, labelled invalid)
```

**The other xlsa17 datasets:** `{awa1,cub,sun,apy}-{zsl,gzsl}-fix` apply the AWA2 fixes with AWA2's hyperparameters.
The authors released only AWA2's settings, so these are transfers, not tuned runs. aPY uses `tafenet_apy` (a 2-layer
task-embedding network, as in the paper). For SUN use the `-lite` configs.

### 5.3 Compositional zero-shot (MIT-States, StanfordVRD)

Configs: `mit-states-{resnet-18,resnet-50,resnet-101,dla-34,dla-102}` and the matching `stanford-vrd-*`. After the
features exist (§4.1):

```bash
sbatch -J tafe-mit-states-resnet-101-s0 slurm/train.sbatch mit-states-resnet-101 0     # gpu, about 3.3 min/epoch on a V100
```

### 5.4 AWA2 few-shot extension

This tests whether zero-shot accuracy improves when a few labelled images of the unseen classes are available. It is
our extension, not an experiment from the paper.

- **Base classes:** the trainval classes, with all their images.
- **Novel classes:** the test-unseen classes. K labelled images of each are added to training; `--shot-seed` picks which.
- **Queries:** the remaining novel-class images.
- The class description stays the attribute vector, and the AWA2 fixes are on. K = 0 is plain zero-shot.

Metrics:
- **novel-only:** top-1 with only the 10 novel classes as candidates;
- **generalized:** novel, base and H, with all 50 classes as candidates.

```bash
# one run: K images per novel class, support draw S, model seed 0 (class-balanced sampling by default)
TAG=k1-ss0 sbatch -J tafe-awa2-fewshot-k1-ss0 -p gpu-short --time=01:30:00 \
    slurm/train.sbatch awa2-fewshot 0 --k 1 --shot-seed 0

# the sweep we ran: K = 0 once, K in {1,2,5,10} x shot-seed {0,1,2}
for K in 1 2 5 10; do for S in 0 1 2; do
  TAG=k$K-ss$S sbatch -J tafe-awa2-fs-k$K-ss$S -p gpu-short --time=01:30:00 \
      slurm/train.sbatch awa2-fewshot 0 --k $K --shot-seed $S
done; done

# uniform instead of class-balanced sampling: add --balance none and a different TAG, e.g. TAG=k1-ss0-unbal
```

Check the support/query split first (CPU, no GPU): `sbatch slurm/check_fewshot.sbatch awa2`.
Summarise (mean ± std over shot seeds per K and sampling mode, final and query-selected best epoch):
`python3 tools/collect_fewshot.py outputs`.

Results (final epoch, mean of 3 runs):

| K | Novel-only top-1 | Generalized H, balanced | Generalized H, uniform |
|---|---|---|---|
| 0 | 52.8 | 43.6 | 43.3 |
| 1 | 65.7 | 14.6 | 37.8 |
| 2 | 81.3 | 32.1 | not run |
| 5 | 86.8 | 56.2 | not run |
| 10 | 92.6 | 69.4 | not run |

A single image already helps choose among the unseen classes. In the generalized setting, class-balanced sampling
over-repeats the one or two support images and H drops at K = 1–2. Uniform sampling removes most of that drop.

### 5.5 ImageNet low-shot (the paper's few-shot experiment, Table 6)

Protocol, as stated in the paper:
- n = 1 and 2 examples per novel class, five trials (`splitfile_1..5`);
- top-5 accuracy on the novel classes and on all classes, using the benchmark's ResNet-10 SGM features;
- the task description is the mean feature of a class's images.

**Trainer v2** (`few-shot/train_lowshot.py`) uses standard episodic meta-learning:
- **Training:** base classes only. Each iteration samples 100 base classes; n images of each form the description
  and `--queries-per-class` other images are classified. Support and query images are always distinct.
- **Novel support images:** never trained on; they are only the novel classes' descriptions at test time.

**Trainer v1** (`train_lowshot_v1.py`) trained on the novel support images as well. At n = 1 the image to classify was
then its own description, and novel accuracy collapsed (0.9% top-5).

`--setup val` uses the benchmark's validation classes (193 base + 300 novel) for choosing settings.
`--setup test` (196 base + 311 novel) is the reported setup. Choose settings on `val` only.

```bash
# checks without ImageNet: equivalence with the released model, a synthetic run with resume, episode sampling, speed
sbatch --gres=gpu:1 --exclude=d1025 slurm/check_lowshot.sbatch 1000

# one run: slurm/lowshot_train.sbatch <n> <trial> <seed> [trainer flags]; output outputs/lowshot/<setup>-n<N>-e<E>-s<SEED>[-<TAG>]
F="--optim adam --lr 1e-4 --elr 1e-5 --wd 0 --iters 3000 --step 800 --eval-every 500 --queries-per-class 10"
TAG=ep-q10 sbatch -p gpu-short --time=00:30:00 --gres=gpu:1 --exclude=d1025 \
    -J tafe-lowshot-val-n1 slurm/lowshot_train.sbatch 1 1 0 --setup val $F

# the reported set: n in {1,2} x trials 1-5 on the test setup, then summarise next to Table 6
for n in 1 2; do for e in 1 2 3 4 5; do
  TAG=ep-q10 sbatch -p gpu-short --time=00:30:00 --gres=gpu:1 --exclude=d1025 \
      -J tafe-lowshot-test-n$n-e$e slurm/lowshot_train.sbatch $n $e 0 $F
done; done
python3 tools/collect_lowshot.py outputs/lowshot          # mean ± std over trials, final iteration, with the paper's numbers
```

A run checkpoints every 2,000 iterations. Resubmitting the same command resumes it, and the job refuses to overwrite
a finished run. Each 3,000-iteration run takes about 4–12 minutes depending on the GPU.

Choices that are ours, not the paper's (all are flags, recorded in each run's `args.json`):

| Choice | Paper | Ours | Why |
|---|---|---|---|
| Optimiser | SGD, lr 0.1 / 0.01, ÷10 every 8k, 30k iterations | Adam 1e-4 / 1e-5, 3,000 iterations, ÷10 every 800 | the paper's SGD diverges (NaN within ~15 iterations) with this model; longer training did not help on validation |
| Training classes | not stated | base only | the paper describes novel examples as "provided at inference time"; standard for this kind of method |
| Weight decay | not stated (H&G: 1e-3) | 0 with Adam | the setting that trained on validation |
| Base-class test description | not stated | mean of all its images | "hundreds of examples from the base classes" at inference |

Results so far: v1 base-only, n = 1, test setup, 4 trials reached top-5 novel 29.3–32.2 and all 51.4–52.7
(paper 43.0 / 55.7). The v2 trainer is being validated before its test set is run.

---

## 6. Plots and tables

- `python3 -I tools/extract_curves.py outputs <out.json>`: per-epoch and per-iteration curves from all logs (AWA2 ZSL,
  GZSL, calibration, few-shot, ImageNet low-shot) in one JSON file for plotting.
- `slides/tables.tex`, `slides/deck.tex`: LaTeX result tables and the results deck.

---

## 7. Caveats that apply to every number

- **Model selection:** the released code has no validation split and selects its "best" epoch on the test set. We
  report the final epoch as the headline and show best-epoch numbers only as labelled context.
- **Per-class accuracy:** the released code averages per-class accuracy per batch, then weights batches by size. This
  differs slightly from the exact mean (about 3.5 points lower on one AWA2 GZSL model).
- **Seeds:** most configurations are a single seed. Differences of a few points can be noise. The few-shot runs use 3
  support draws or seeds, and the ImageNet runs use 5 trials.
- **Features:** compositional features are re-extracted with standard ImageNet weights, not the authors' features.

## Citation

```bibtex
@inproceedings{wang2019tafe,
  title={TAFE-Net: Task-Aware Feature Embeddings for Low Shot Learning},
  author={Wang, Xin and Yu, Fisher and Wang, Ruth and Darrell, Trevor and Gonzalez, Joseph E},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  pages={1831--1840},
  year={2019}
}
```

The low-shot benchmark files and ResNet-10 model are from Hariharan & Girshick, "Low-shot Visual Recognition by
Shrinking and Hallucinating Features" (ICCV 2017), CC BY-NC 4.0.
