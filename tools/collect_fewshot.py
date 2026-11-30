"""Aggregate few-shot runs: mean +/- std over runs (shot-seeds / seeds) per dataset and k, final epoch and best epoch.
usage: python3 tools/collect_fewshot.py [outputs]      (needs only the standard library)"""
import glob
import json
import statistics as st
import sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else 'outputs'
runs = defaultdict(list)
for f in sorted(glob.glob(root + '/*fewshot*/**/results.json', recursive=True)):
    if 'smoke' in f:                     # 2-epoch smoke/timing runs are not results
        continue
    r = json.load(open(f))
    runs[(r['dataset'], r['k'], r.get('balance', 'class'))].append(r)


def ms(v):
    return '%.2f +/- %.2f' % (st.mean(v), st.stdev(v)) if len(v) > 1 else '%.2f' % v[0]


print('%-8s %3s %-5s %3s | %-16s %-16s %-16s %-16s | %-16s' % (
    'dataset', 'k', 'bal', 'n', 'final novel-only', 'final gen novel', 'final gen base', 'final H', 'best novel-only*'))
for (ds, k, bal), rs in sorted(runs.items()):
    print('%-8s %3d %-5s %3d | %-16s %-16s %-16s %-16s | %-16s' % (
        ds, k, bal, len(rs), ms([r['final']['novel_only'] for r in rs]), ms([r['final']['gen_novel'] for r in rs]),
        ms([r['final']['gen_base'] for r in rs]), ms([r['final']['H'] for r in rs]),
        ms([r['best_novel_only']['novel_only'] for r in rs])))
print('* best epoch is chosen on the query set (optimistic); the final-epoch columns are the honest ones.')
