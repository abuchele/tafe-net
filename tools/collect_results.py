"""Summarise TAFE-Net runs under outputs/ against the numbers reported in the README / paper.

  python -I tools/collect_results.py [outputs]

Reads every outputs/<CFG>/<seed-dir>/**/log_train.txt and prints, per run, the metric at the FINAL epoch and at
the epoch the code itself selects as "best" (max AP for compositional, max top-1 / H for ZSL / GZSL). The best
epoch is chosen on the test split (the released code has no validation split), so the final-epoch number is the
honest one; both are shown. Runs that did not reach the configured number of epochs are marked INCOMPLETE.
Metrics are printed as logged; utils.py already multiplies them by 100 (percent).
Compositional runs print two numbers, `ap/top1`: `ap` is the code's per-class-averaged top-1 (what the code selects
on), `top1` is plain top-1 over test instances. Which one the README's "Top-1" column means is not stated; both are
shown so the comparison does not depend on a guess.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

PAPER = {  # README tables (Top-1 %, ZSL per-class top-1 %, GZSL u/s/H %)
    'mit-states-resnet-18': 15.1, 'mit-states-resnet-101': 17.2, 'mit-states-dla-34': 16.1, 'mit-states-dla-102': 17.0,
    'stanford-vrd-resnet-18': 10.4, 'stanford-vrd-resnet-101': 12.3, 'stanford-vrd-dla-34': 10.4,
    'stanford-vrd-dla-102': 12.7,
    'sun-zsl': 60.9, 'cub-zsl': 56.9, 'awa1-zsl': 70.8, 'awa2-zsl': 69.3, 'apy-zsl': 42.3,
    'sun-gzsl': (27.9, 40.2, 33.0), 'cub-gzsl': (41.0, 61.4, 49.2), 'awa1-gzsl': (50.5, 84.4, 63.2),
    'awa2-gzsl': (36.7, 90.6, 52.2), 'apy-gzsl': (24.3, 75.4, 36.8),
}
COMP = re.compile(r'Val: Epoch \[(\d+)\] \| ap = ([\d.]+) \| prec@1 = ([\d.]+)')
ZSL = re.compile(r'Epoch \[(\d+)\] Val: \* Summary: \s*\* ZSL @top1: ([\d.]+)')
GZSL = re.compile(r'Epoch \[(\d+)\] Val: \* Summary: \s*\* GZSL @Unseen: ([\d.]+)\s+@Seen: ([\d.]+)\s+@mean_h: ([\d.]+)')


def parse(log):
    t = log.read_text(errors='replace')
    if m := COMP.findall(t):  # (epoch, select=ap, report=top1)
        return [(int(e), float(ap), (float(ap), float(p1))) for e, ap, p1 in m]
    if m := GZSL.findall(t):
        return [(int(e), float(h), tuple(float(v) for v in (u, s, h))) for e, u, s, h in m]
    if m := ZSL.findall(t):
        return [(int(e), float(p), (float(p),)) for e, p in m]
    return []


def fmt(v):
    return '/'.join(f'{x:.1f}' for x in v)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else 'outputs')
    cfgs = json.load(open('configs.json'))
    rows = {}
    print(f'{"config":26} {"run":22} {"ep":>5} {"final":>16} {"best(ep)":>20} {"paper":>16}')
    for log in sorted(root.glob('*/*/**/log_train.txt')):
        cfg, run = log.relative_to(root).parts[:2]
        recs = parse(log)
        want = int(cfgs.get(cfg, {}).get('--epochs', 0))
        # extra args (e.g. --epochs 2 smoke tests) are recorded in the run's args file; trust the log length
        if not recs:
            print(f'{cfg:26} {run:22} no epochs logged ({log})'); continue
        final = recs[-1]
        best = max(recs, key=lambda r: r[1])
        done = final[0] + 1 >= want
        ref = PAPER.get(cfg)
        ref = fmt(ref if isinstance(ref, tuple) else (ref,)) if ref is not None else '-'
        print(f'{cfg:26} {run:22} {final[0] + 1:>5} {fmt(final[2]):>16} {fmt(best[2]) + f"({best[0]})":>20} {ref:>16}'
              + ('' if done else '  INCOMPLETE'))
        if done:
            rows.setdefault(cfg, []).append(final[2])
    if rows:
        print('\nmean ± sd over complete seeds (final epoch; compositional ap/top1, ZSL top1, GZSL u/s/H):')
        for cfg, vs in rows.items():
            cols = list(zip(*vs))
            txt = '  '.join(f'{st.mean(c):.2f} ± {st.stdev(c) if len(c) > 1 else float("nan"):.2f}' for c in cols)
            print(f'  {cfg:26} n={len(vs)}  {txt}')


if __name__ == '__main__':
    main()
