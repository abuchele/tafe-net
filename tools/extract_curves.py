"""Extract per-epoch / per-iteration curves from run logs into one JSON file for plotting (diagnostic charts).
usage: python3 tools/extract_curves.py <outputs-root> <out.json>      (standard library only)
Sources (all read-only):
  AWA2 ZSL / GZSL logs   <run>/s0*/awa2/tafenet_default/<cfg>/run_1/log_train.txt   ("Epoch [e] Val" summaries)
  AWA2 few-shot          awa2-fewshot/<tag>/.../results.json                           (history per epoch)
  GZSL calibration       gzsl_calibrate/*.json                                         (H vs gamma, val and test)
  ImageNet low-shot      lowshot/<run>/log_train.txt and results.json                  (train loss/acc, eval curve)
"""
import ast
import glob
import json
import re
import sys
from os.path import basename, dirname, join

root, out = sys.argv[1], sys.argv[2]
D = {'zsl': {}, 'gzsl': {}, 'fewshot': {}, 'calib': {}, 'lowshot_train': {}, 'lowshot_eval': {}, 'lowshot_final': {}}

EP = re.compile(r'Epoch \[(\d+)\] Val: \* Summary: \s*\n\* (ZSL @top1: ([0-9.]+)|GZSL @Unseen: ([0-9.]+)\s+@Seen: ([0-9.]+)\s+@mean_h: ([0-9.]+))')
for f in sorted(glob.glob(join(root, 'awa2-*', '*', 'awa2', 'tafenet_default', '*', 'run_1', 'log_train.txt'))):
    run = f[len(root):].strip('/').split('/')
    name = run[0] + ('' if run[1] == 's0' else '/' + run[1].replace('s0-', ''))
    if 'smoke' in name or 'timing' in name or name.startswith('awa2-fewshot'):
        continue
    txt = open(f).read()
    z, g = [], []
    for m in EP.finditer(txt):
        if m.group(3):
            z.append([int(m.group(1)), float(m.group(3))])
        else:
            g.append([int(m.group(1)), float(m.group(4)), float(m.group(5)), float(m.group(6))])
    if z:
        D['zsl'][name] = z
    if g:
        D['gzsl'][name] = g

for f in sorted(glob.glob(join(root, 'awa2-fewshot', '*', '**', 'results.json'), recursive=True)):
    tag = f[len(join(root, 'awa2-fewshot')):].strip('/').split('/')[0]
    if 'smoke' in tag:
        continue
    r = json.load(open(f))
    h = r['history'] if isinstance(r['history'], list) else ast.literal_eval(r['history'])
    D['fewshot'][tag] = dict(k=int(r['k']), balance=r['balance'], shot_seed=int(r['shot_seed']), seed=int(r['seed']),
                             history=[[e['epoch'], e['novel_only'], e['gen_novel'], e['gen_base'], e['H']] for e in h])

for f in sorted(glob.glob(join(root, 'gzsl_calibrate', '*.json'))):
    r = json.load(open(f))
    if 'gamma_plateau' not in r:          # v1 tool output (probability units, released model): not comparable, skipped
        continue
    D['calib'][basename(f)[:-5]] = dict(val=r['val']['rows'], test=r['test']['rows'], gamma_plateau=r['gamma_plateau'],
                                        test_at_plateau=r['test_at_plateau'], test_oracle=r['test_oracle'])

TR = re.compile(r'iter (\d+)/\d+ lr \S+ loss ([0-9.]+) \(cls ([0-9.]+) emb ([0-9.]+)\) train top1/\d+ ([0-9.]+)')
for f in sorted(glob.glob(join(root, 'lowshot', '*', 'log_train.txt'))):
    run = basename(dirname(f))
    D['lowshot_train'][run] = [[int(m.group(1)), float(m.group(2)), float(m.group(5))] for m in TR.finditer(open(f).read())]
    try:
        r = json.load(open(join(dirname(f), 'results.json')))
    except (OSError, ValueError):
        continue
    D['lowshot_final'][run] = dict(r['final'], iters=r['iters'])
    D['lowshot_eval'][run] = [[e['iter'], e['top5_novel'], e['top5_base'], e['top5_all']] for e in r['history']] + \
                             [[r['iters'], r['final']['top5_novel'], r['final']['top5_base'], r['final']['top5_all']]]

json.dump(D, open(out, 'w'))
print({k: len(v) for k, v in D.items()})
for k in ('zsl', 'gzsl'):
    print(k, {n: len(v) for n, v in D[k].items()})
