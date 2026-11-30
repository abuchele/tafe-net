"""Aggregate low-shot ImageNet runs (few-shot/train_lowshot.py): mean +/- std over trials (expid) per setup and n,
final iteration, next to TAFE-Net's numbers in the paper's Table 6 (top-5 %, test setup).
usage: python3 tools/collect_lowshot.py [outputs/lowshot]      (standard library only)"""
import glob
import json
import re
import statistics as st
import sys
from collections import defaultdict

PAPER = {1: (43.0, 55.7), 2: (53.9, 61.9)}         # TAFE-Net, Table 6: (novel top-5, all top-5)

root = sys.argv[1] if len(sys.argv) > 1 else 'outputs/lowshot'
runs = defaultdict(list)
for f in sorted(glob.glob(root + '/*/results.json')):
    r = json.load(open(f))
    m = re.match(r'^(?:test|val)-n\d+-e\d+-s\d+(?:-(.*))?$', f.split('/')[-2])   # <setup>-n<N>-e<E>-s<SEED>[-<TAG>]
    runs[(r['setup'], r['n'], (m.group(1) or '') if m else f.split('/')[-2])].append(r)   # TAGs are not pooled


def ms(v):
    return '%.2f +/- %.2f' % (st.mean(v), st.stdev(v)) if len(v) > 1 else '%.2f' % v[0]


print('%-5s %-22s %2s %6s | %-15s %-15s | %-6s %-6s | %-15s %-15s' % (
    'setup', 'tag', 'n', 'trials', 'top5 novel', 'top5 all', 'paper', 'paper', 'top1 novel', 'top1 all'))
for (setup, n, tag), rs in sorted(runs.items()):
    pn, pa = PAPER.get(n, ('', '')) if setup == 'test' else ('', '')
    f = [r['final'] for r in rs]
    print('%-5s %-22s %2d %6s | %-15s %-15s | %-6s %-6s | %-15s %-15s' % (
        setup, tag or '-', n, ','.join(str(r['expid']) for r in rs), ms([x['top5_novel'] for x in f]),
        ms([x['top5_all'] for x in f]), pn, pa, ms([x['top1_novel'] for x in f]), ms([x['top1_all'] for x in f])))
print('Final iteration (no test-set selection). Paper: TAFE-Net, Table 6, 5 trials; std not reported.')
