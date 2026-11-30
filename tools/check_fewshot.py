"""CPU checks for FewShotData on the real xlsa17 files. usage (repo root): python -I tools/check_fewshot.py <data/zero-shot/awa2>
Exits non-zero on the first failed assertion."""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
FewShotData = importlib.import_module('zero-shot.fewshot_data').FewShotData
ZSData = importlib.import_module('zero-shot.zsl_data').ZSData
root = sys.argv[1]
KW = dict(att_key='att', feat_norm='l2')


def ok(msg):
    print('OK  ', msg, flush=True)


ref = ZSData(root, subset='train', **KW)
trainval = set(ref.loc)
un_ref = ZSData(root, subset='test', gzsl=False, **KW)
novel = set(np.unique(un_ref.subset_labels))
test_unseen = set(un_ref.loc)

for k in (0, 1, 5):
    tr = FewShotData(root, subset='train', k=k, shot_seed=0, **KW)
    q = FewShotData(root, subset='test', k=k, shot_seed=0, gzsl=False, **KW)
    s_loc, q_loc = set(tr.support_loc), set(q.loc)
    assert not (s_loc & q_loc), 'support and query overlap'
    assert s_loc | q_loc == test_unseen, 'support + query must equal test_unseen_loc'
    assert set(tr.loc) == trainval | s_loc and len(tr.loc) == len(trainval) + len(s_loc)
    per = np.bincount(tr.labels[tr.support_loc], minlength=tr.labels.max() + 1)[sorted(novel)]
    assert (per == k).all(), per
    assert set(np.unique(q.subset_labels)) == novel and set(q.task_list) == novel
    assert set(tr.task_list) == set(np.unique(ref.subset_labels)) | (novel if k > 0 else set())
    ok('k=%d: %d support samples (exactly %d per novel class), query %d, train %d samples / %d classes' % (
        k, len(s_loc), k, len(q_loc), len(tr.loc), len(tr.task_list)))

a = FewShotData(root, subset='train', k=3, shot_seed=7, **KW)
b = FewShotData(root, subset='train', k=3, shot_seed=7, **KW)
c = FewShotData(root, subset='train', k=3, shot_seed=8, **KW)
assert (a.support_loc == b.support_loc).all(), 'same shot_seed must give the same support set'
assert set(a.support_loc) != set(c.support_loc), 'different shot_seed must change the support set'
ok('support sampling is deterministic per shot_seed and differs across shot_seeds')

g_n = FewShotData(root, subset='test', k=3, shot_seed=0, gzsl=True, seen=False, **KW)
g_b = FewShotData(root, subset='test', k=3, shot_seed=0, gzsl=True, seen=True, **KW)
allc = set(np.unique(g_n.labels))
assert set(g_n.task_list) == allc and set(g_b.task_list) == allc
base_ref = ZSData(root, subset='test', gzsl=True, seen=True, **KW)
assert (g_b.loc == base_ref.loc).all(), 'base-class test set must be the released test_seen_loc'
assert not (set(g_b.loc) & set(a.loc)), 'base test samples leaked into training'
ok('generalized candidates = all %d classes; base test set = released test_seen_loc (%d samples), disjoint from training' % (
    len(allc), len(g_b.loc)))

k0 = FewShotData(root, subset='train', k=0, shot_seed=0, **KW)
assert (k0.loc == ref.loc).all() and len(k0.support_loc) == 0
ok('k=0 reproduces the zero-shot training set')
print('all checks passed')
