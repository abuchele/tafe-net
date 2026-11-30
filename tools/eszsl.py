"""ESZSL baseline (Romera-Paredes & Torr 2015) on an xlsa17 dataset, to check data + evaluation independently of TAFE-Net.

Closed form (X: d x m features, Y: m x z one-hot over training classes, S: a x z class signatures):
    W = (X X^T + g I)^-1  X Y S^T  (S S^T + l I)^-1          (d x a)
    score(x, class c) = x^T W s_c                             (argmax over the candidate classes)

Protocol (Xian et al. 2017, proposed split): g and l are chosen from 10^-3..10^3 by training on `train_loc` classes
and scoring ZSL on the disjoint `val_loc` classes; the model is then refit on `trainval_loc` and scored ONCE on
`test_unseen_loc` (ZSL: only unseen classes are candidates). Metric: mean per-class top-1 (%). No test-set tuning.
Four variants are reported, all of them (none picked by test accuracy): attributes `att` (L2-normalised per class)
or `original_att` x features raw or L2-normalised.

usage: python -I tools/eszsl.py <dir with res101.mat and att_splits.mat> [--out result.json]
The inputs are untrusted downloads: only scipy.io.loadmat reads them (no pickle).
"""
import argparse
import itertools
import json
from os.path import join

import numpy as np
from scipy.io import loadmat

GRID = [10.0 ** e for e in range(-3, 4)]


def mean_per_class_top1(scores, y_true, classes):
    """scores: n x len(classes); y_true: global labels; classes: global label of each score column."""
    pred = classes[scores.argmax(1)]
    return 100.0 * np.mean([(pred[y_true == c] == c).mean() for c in classes])


def fit(X, y, classes, S, g, l, cache):
    """cache holds X X^T for this training set; S is a x (all classes), classes = global labels used for training."""
    Ss = S[:, classes]                                        # a x z
    Y = (y[:, None] == classes[None, :]).astype(np.float64)   # m x z
    XYS = X.T @ (Y @ Ss.T) if 'XYS' not in cache else cache['XYS']
    cache['XYS'] = XYS
    A = np.linalg.solve(cache['XXt'] + g * np.eye(X.shape[1]), XYS)
    B = np.linalg.inv(Ss @ Ss.T + l * np.eye(Ss.shape[0]))
    return A @ B                                              # d x a


def make_cache(X):
    return {'XXt': X.T @ X}


def run(feats, labels, S, tr, va, trva, te):
    """feats: n x d. Returns dict of results for one (feats, S) variant."""
    ytr, yva, ytrva, yte = labels[tr], labels[va], labels[trva], labels[te]
    ctr, cva, ctrva, cte = (np.unique(v) for v in (ytr, yva, ytrva, yte))
    assert not set(ctr) & set(cva), 'train and val classes overlap'
    assert not set(ctrva) & set(cte), 'trainval and test-unseen classes overlap'
    Xtr, Xva, Xtrva, Xte = feats[tr], feats[va], feats[trva], feats[te]

    cache = make_cache(Xtr)
    best = (-1.0, None, None)
    for g, l in itertools.product(GRID, GRID):
        W = fit(Xtr, ytr, ctr, S, g, l, cache)
        acc = mean_per_class_top1(Xva @ W @ S[:, cva], yva, cva)
        if acc > best[0]:
            best = (acc, g, l)
    val_acc, g, l = best
    cache = make_cache(Xtrva)
    W = fit(Xtrva, ytrva, ctrva, S, g, l, cache)
    test_acc = mean_per_class_top1(Xte @ W @ S[:, cte], yte, cte)
    return dict(gamma=g, lam=l, val_acc=val_acc, test_acc=test_acc,
                grid_edge=(g in (GRID[0], GRID[-1]) or l in (GRID[0], GRID[-1])),
                n_train=int(len(tr)), n_val=int(len(va)), n_trainval=int(len(trva)), n_test=int(len(te)),
                classes=dict(train=len(ctr), val=len(cva), trainval=len(ctrva), test_unseen=len(cte)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    fl = loadmat(join(a.root, 'res101.mat'))
    sp = loadmat(join(a.root, 'att_splits.mat'))
    feats = fl['features'].T.astype(np.float64)               # n x d
    labels = fl['labels'].astype(int).squeeze() - 1
    loc = {k: sp[k].squeeze() - 1 for k in ('train_loc', 'val_loc', 'trainval_loc', 'test_unseen_loc')}
    print('features', feats.shape, 'labels', labels.shape, {k: len(v) for k, v in loc.items()}, flush=True)

    feats_l2 = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    results = {}
    for att_key, (fname, F) in itertools.product(('att', 'original_att'), (('raw', feats), ('l2', feats_l2))):
        S = sp[att_key].astype(np.float64)                    # a x classes
        r = run(F, labels, S, loc['train_loc'], loc['val_loc'], loc['trainval_loc'], loc['test_unseen_loc'])
        name = f'{att_key}+{fname}'
        results[name] = r
        print(f"{name:20s} gamma={r['gamma']:g} lambda={r['lam']:g} val={r['val_acc']:.2f} "
              f"TEST unseen top-1={r['test_acc']:.2f}  grid_edge={r['grid_edge']}", flush=True)
    if a.out:
        json.dump(results, open(a.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
