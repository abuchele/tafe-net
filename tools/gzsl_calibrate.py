"""Calibrated stacking for GZSL (Chao et al. 2016): subtract a constant gamma from the scores of the SEEN classes.

Why: TAFE-Net GZSL is strongly biased to seen classes (AWA2 released model: seen ~87 vs unseen ~22).
gamma is chosen WITHOUT touching test classes, with a second model trained under `--protocol val`
(train on 80% of the samples of the `train_loc` classes; held-out 20% = pseudo-seen test set; `val_loc` classes =
pseudo-unseen). gamma is picked on that validation setup and then applied, unchanged, to the main model
(trained on trainval) and scored on the real GZSL test sets.

Scores are the classifier LOGITS (pre-sigmoid; read with a hook on `model.classifier`), so they do not saturate;
gamma is in logit units, grid 0..20 step 0.1. (v1 of this tool used sigmoid probabilities: the released model's seen
scores saturated near 1 and the argmax gamma sat on a cliff edge, see AGENT.md 2026-11-27.)

Selection rules, both computed on the VALIDATION curve only. Fixed on 2026-11-27, before the fixed-setup models were scored:
  plateau (headline): the largest contiguous run of grid points with H >= max(H) - 1.0; gamma = the middle point of that run.
  argmax (for comparison): the smallest gamma with the maximum H (v1 rule).
Reported for the main model: gamma = 0 (no calibration), the plateau gamma, the argmax gamma, and the ORACLE gamma that
maximises H on the test sets (an upper bound, not a valid result: shown only to judge how well the chosen gamma transferred).
`grid_edge` flags a selected gamma at the end of the grid.

Metric: exact mean per-class top-1 over the evaluation set. The training logs use a batch-averaged version, so the
gamma = 0 row can differ slightly from the logged final-epoch numbers.

usage (repo root, GPU env):
  python -I tools/gzsl_calibrate.py --data-root data/zero-shot/awa2 --main-ckpt <main>.pth.tar --val-ckpt <val>.pth.tar \
      --emb-dim 85 --hidden-dim 512 [--att-key auto|att] [--feat-norm none|l2] [--class-desc att|att+glove] --out out.json
Both checkpoints must come from the same configuration (only --protocol differs). Checkpoints are loaded with
weights_only=True.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())          # python -I drops the script dir / cwd from sys.path; run from the repo root
import models                            # noqa: E402
ZSData = importlib.import_module('zero-shot.zsl_data').ZSData

GRID = np.round(np.arange(0.0, 20.0001, 0.1), 2)
PLATEAU_TOL = 1.0                        # points of H below the maximum that still count as "on the plateau"


def load_model(ckpt, a, device):
    model = models.tafenet_default(a.emb_dim, a.feat_dim, a.input_dim, a.hidden_dim)
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['state_dict'].items()}
    model.load_state_dict(sd)
    return model.to(device).eval(), int(ck['epoch'])


@torch.no_grad()
def score_matrix(model, ds, device, bs=64):
    """Classifier logit for every (image, candidate class) pair -> n x C, built exactly as validate() builds it."""
    classes = ds.task_list
    C = len(classes)
    emb = torch.tensor(np.stack([ds.att[c] for c in classes]), dtype=torch.float32, device=device)
    grab = []
    hook = model.classifier.register_forward_hook(lambda m, i, o: grab.append(o.detach()))   # last Linear = pre-sigmoid
    out = []
    for i in range(0, len(ds), bs):
        x = torch.tensor(ds.subset_feats[i:i + bs], dtype=torch.float32, device=device)
        B = x.shape[0]
        xr = x.unsqueeze(1).expand(B, C, -1).reshape(B * C, -1)
        te = emb.unsqueeze(0).expand(B, C, -1).reshape(B * C, -1)
        model(xr, te)
        out.append(grab.pop().view(B, C).cpu())
    hook.remove()
    return torch.cat(out).numpy(), np.asarray(ds.subset_labels), np.asarray(classes)


def acc(S, y, classes, seen_mask, gamma):
    S = S.copy()
    S[:, seen_mask] -= gamma
    pred = classes[S.argmax(1)]
    return 100.0 * float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def curve(Su, yu, Ss, ys, classes, seen_mask):
    rows = []
    for g in GRID:
        u, s = acc(Su, yu, classes, seen_mask, g), acc(Ss, ys, classes, seen_mask, g)
        rows.append((float(g), u, s, 2 * u * s / (u + s) if u + s > 0 else 0.0))
    return rows


def pick_argmax(rows):
    return rows[int(np.argmax([r[3] for r in rows]))]        # first maximum = smallest gamma


def pick_plateau(rows):
    H = np.array([r[3] for r in rows])
    ok = H >= H.max() - PLATEAU_TOL
    best, i = None, 0                                         # longest run; ties -> the first (smallest gamma)
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j)
            i = j + 1
        else:
            i += 1
    return rows[(best[0] + best[1]) // 2], (rows[best[0]][0], rows[best[1]][0])


def evaluate(ckpt, protocol, a, device):
    kw = dict(root=a.data_root, att_key=a.att_key, feat_norm=a.feat_norm, class_desc=a.class_desc,
              glove_path=a.glove_path, protocol=protocol)
    model, epoch = load_model(ckpt, a, device)
    train = ZSData(subset='train', **kw)
    unseen = ZSData(subset='test', gzsl=True, seen=False, **kw)
    seen = ZSData(subset='test', gzsl=True, seen=True, **kw)
    Su, yu, classes = score_matrix(model, unseen, device)
    Ss, ys, classes_s = score_matrix(model, seen, device)
    assert (classes == classes_s).all()
    seen_mask = np.isin(classes, np.unique(train.subset_labels))
    assert not (set(np.unique(yu)) & set(np.unique(train.subset_labels))), 'unseen eval classes seen in training'
    logit_range = (float(np.percentile(Ss[:, seen_mask], 1)), float(np.percentile(Ss[:, seen_mask], 99)))
    return dict(epoch=epoch, n_candidates=int(len(classes)), n_seen_cls=int(seen_mask.sum()),
                n_unseen_eval=int(len(yu)), n_seen_eval=int(len(ys)), seen_logit_p1_p99=logit_range,
                rows=curve(Su, yu, Ss, ys, classes, seen_mask))


def fmt(r):
    return 'unseen %.2f  seen %.2f  H %.2f' % (r[1], r[2], r[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--main-ckpt', required=True)
    ap.add_argument('--val-ckpt', required=True)
    ap.add_argument('--emb-dim', type=int, default=85)
    ap.add_argument('--feat-dim', type=int, default=2048)
    ap.add_argument('--input-dim', type=int, default=2048)
    ap.add_argument('--hidden-dim', type=int, default=512)
    ap.add_argument('--att-key', default='auto')
    ap.add_argument('--feat-norm', default='none')
    ap.add_argument('--class-desc', default='att')
    ap.add_argument('--glove-path', default='data/raw/glove/glove.6B.300d.txt')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, flush=True)

    val = evaluate(a.val_ckpt, 'val', a, device)
    g_arg = pick_argmax(val['rows'])
    g_pla, run = pick_plateau(val['rows'])
    print('VALIDATION (val model, epoch %d, %d candidate classes; seen-class logits p1..p99 = %.1f..%.1f):' % (
        val['epoch'], val['n_candidates'], *val['seen_logit_p1_p99']))
    print('  gamma=0                       H %.2f' % val['rows'][0][3])
    print('  argmax  gamma=%-5.1f          %s' % (g_arg[0], fmt(g_arg)))
    print('  plateau gamma=%-5.1f (run %.1f..%.1f)  %s' % (g_pla[0], run[0], run[1], fmt(g_pla)), flush=True)

    test = evaluate(a.main_ckpt, 'test', a, device)
    at = {round(r[0], 2): r for r in test['rows']}
    oracle = max(test['rows'], key=lambda r: r[3])
    print('TEST (main model, epoch %d, %d candidate classes; seen-class logits p1..p99 = %.1f..%.1f), '
          'exact mean per-class top-1:' % (test['epoch'], test['n_candidates'], *test['seen_logit_p1_p99']))
    lines = (('no calibration (gamma=0)', at[0.0]),
             ('plateau gamma=%.1f  [headline]' % g_pla[0], at[round(g_pla[0], 2)]),
             ('argmax  gamma=%.1f' % g_arg[0], at[round(g_arg[0], 2)]),
             ('ORACLE  gamma=%.1f (not valid)' % oracle[0], oracle))
    for name, r in lines:
        print('  %-34s %s' % (name, fmt(r)))
    edge = GRID[-1]
    json.dump(dict(gamma_plateau=g_pla[0], plateau_run=run, gamma_argmax=g_arg[0],
                   grid_edge=bool(g_pla[0] >= edge or g_arg[0] >= edge or run[1] >= edge),
                   val=val, test=test, test_at_zero=at[0.0], test_at_plateau=at[round(g_pla[0], 2)],
                   test_at_argmax=at[round(g_arg[0], 2)], test_oracle=oracle, args=vars(a)),
              open(a.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
