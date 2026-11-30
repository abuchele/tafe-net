"""CPU check that the `lite` data path gives the same values as the default path, and how much faster it is.
usage (repo root): python -I tools/check_lite_data.py <data/zero-shot/sun> [<data/zero-shot/cub> ...]
Checks, for training (non-GZSL) and GZSL-evaluation datasets: class index, features, and the class-attribute rows that
train()/validate() actually use (collated batch, old path) == the lite table; then times the loaders. Exits non-zero on mismatch."""
import importlib
import os
import sys
import time

import numpy as np
import torch
import torch.utils.data as D

sys.path.insert(0, os.getcwd())
ZSData = importlib.import_module('zero-shot.zsl_data').ZSData
KW = dict(att_key='att', feat_norm='l2')


def ok(msg):
    print('OK  ', msg, flush=True)


def one(root, name, gzsl):
    old = ZSData(root, subset='test' if gzsl else 'train', gzsl=gzsl, seen=False, **KW)
    new = ZSData(root, subset='test' if gzsl else 'train', gzsl=gzsl, seen=False, lite=True, **KW)
    assert (old.task_list == new.task_list).all() and (old.loc == new.loc).all()
    table = torch.as_tensor(new.att[new.task_list]).float()
    assert table.shape == (len(new.task_list), old.att.shape[1])
    rng = np.random.RandomState(0)
    for i in rng.choice(len(old), 200, replace=False):
        img_o, _, _, t_o = old[i]
        img_n, _, _, t_n = new[i]
        assert t_o == t_n == old.task_list.tolist().index(old.subset_labels[i]), (i, t_o, t_n)
        assert (img_o == img_n).all()
    # what train()/validate() really consume: the collated per-sample lists of the default path
    b_old = next(iter(D.DataLoader(old, batch_size=8, shuffle=False, num_workers=0)))
    b_new = next(iter(D.DataLoader(new, batch_size=8, shuffle=False, num_workers=0)))
    assert torch.equal(b_old[3], b_new[3]) and torch.equal(b_old[0], b_new[0])
    for j in range(len(new.task_list)):
        assert torch.equal(b_old[2][j][0].float(), table[j]), 'attribute row %d differs' % j
    ok('%s %s: %d classes, class index / features identical on 200 samples, all %d attribute rows identical to the lite table' % (
        name, 'GZSL-eval' if gzsl else 'train', len(new.task_list), len(new.task_list)))

    def speed(ds, workers):
        loader = D.DataLoader(ds, batch_size=32, shuffle=not gzsl, num_workers=workers)
        it = iter(loader)
        next(it)                                          # warm-up (worker start)
        t0 = time.time()
        n = 0
        for _ in range(30):
            try:
                next(it); n += 1
            except StopIteration:
                break
        return (time.time() - t0) / max(n, 1)

    w = 0 if gzsl else 4
    so, sn = speed(old, w), speed(new, w)
    print('     %s %s loader time per batch of 32 (%d workers): default %.3f s, lite %.4f s (%.0fx faster)' % (
        name, 'GZSL-eval' if gzsl else 'train', w, so, sn, so / sn), flush=True)
    assert sn < so, 'lite path is not faster'


for root in sys.argv[1:]:
    name = os.path.basename(root.rstrip('/'))
    one(root, name, gzsl=False)
    one(root, name, gzsl=True)
print('all checks passed')
