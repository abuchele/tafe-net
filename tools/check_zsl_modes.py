"""CPU checks for the new ZSData modes (feat_norm, class_desc='att+glove', protocol='val') and that defaults are unchanged.
usage (repo root): python -I tools/check_zsl_modes.py <data/zero-shot/awa2> [glove file]
Exits non-zero on the first failed assertion."""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
ZSData = importlib.import_module('zero-shot.zsl_data').ZSData
root = sys.argv[1]
glove = sys.argv[2] if len(sys.argv) > 2 else 'data/raw/glove/glove.6B.300d.txt'


def ok(msg):
    print('OK  ', msg, flush=True)


base = ZSData(root, subset='train')
ok('default: att %s, feats %s, mean feature norm %.2f (raw, not 1)' % (
    base.att.shape, base.feats.shape, np.linalg.norm(base.feats[:1000], axis=1).mean()))
assert abs(np.linalg.norm(base.feats[:1000], axis=1).mean() - 1) > 0.1

l2 = ZSData(root, subset='train', feat_norm='l2')
n = np.linalg.norm(l2.feats, axis=1)
assert np.allclose(n, 1, atol=1e-5), n[:5]
assert (l2.loc == base.loc).all()
ok('feat_norm=l2: every feature has unit norm, same samples')

g = ZSData(root, subset='train', att_key='att', class_desc='att+glove', glove_path=glove)
a0 = ZSData(root, subset='train', att_key='att')
d = a0.att.shape[1]
assert g.att.shape == (a0.att.shape[0], d + 300), g.att.shape
assert np.allclose(g.att[:, :d], a0.att)
assert np.allclose(np.linalg.norm(g.att[:, d:], axis=1), 1, atol=1e-5)
assert np.isfinite(g.att).all()
ok('class_desc=att+glove: att %s = %d attribute dims + 300 GloVe dims (unit-norm), no NaN' % (g.att.shape, d))

# validation protocol
kw = dict(protocol='val')
tr = ZSData(root, subset='train', gzsl=False, **kw)
un = ZSData(root, subset='test', gzsl=True, seen=False, **kw)
se = ZSData(root, subset='test', gzsl=True, seen=True, **kw)
test_un = ZSData(root, subset='test', gzsl=True, seen=False)
test_cls = set(np.unique(test_un.subset_labels))
tr_cls, un_cls, se_cls = (set(np.unique(x.subset_labels)) for x in (tr, un, se))
assert not (set(tr.loc) & set(se.loc)), 'fit and held-out seen samples overlap'
assert se_cls == tr_cls, 'held-out seen set must cover exactly the training classes'
assert not (tr_cls & un_cls), 'val-unseen classes appear in training'
assert not ((tr_cls | un_cls) & test_cls), 'val protocol touches test-unseen classes'
assert set(un.task_list) == tr_cls | un_cls and len(un.task_list) == len(tr_cls) + len(un_cls)
ok('protocol=val: train %d samples/%d classes, held-out seen %d, pseudo-unseen %d samples/%d classes, %d candidates; '
   'no overlap with test-unseen classes' % (len(tr.loc), len(tr_cls), len(se.loc), len(un.loc), len(un_cls),
                                           len(un.task_list)))

# released split unchanged by the refactor
t = ZSData(root, subset='test', gzsl=True, seen=True)
assert len(t.task_list) == len(np.unique(t.labels)) == 50
assert len(base.loc) == len(np.atleast_1d(base.att_splits['trainval_loc'].squeeze()))
ok('protocol=test (default): GZSL candidates = all %d classes, train = trainval_loc (%d samples)' % (
    len(t.task_list), len(base.loc)))
print('all checks passed')
