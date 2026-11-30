"""Pick the training setting for the low-shot ImageNet test runs from the VALIDATION runs, with a rule fixed before any
result was seen (2026-11-30, AGENT.md), then submit the 10 test runs (n = 1, 2 x trials 1-5) and a collector job.
Standard library only (runs with the system python3 on a CPU node: slurm/lowshot_decide.sbatch).

Validation runs: outputs/lowshot/val-n1-e1-s0-<setting>[-b256]/results.json (benchmark setup 1, n = 1, trial 1,
3000 iterations). score = (top-5 novel + top-5 all) / 2 at the final iteration; a run "trains" if it finished and
score >= 5 (chance top-5 is ~1%).
Rule:
  1. setting: the first of [paper, sgd-wd0-definit, adam] (closest to the paper first) that trains and whose best score
     over its two batch sizes is within 2.0 points of the best score of any setting; none trains -> submit nothing.
  2. batch: 256 if that setting trains at 256 (user choice 2026-11-30, option 1: the paper states no batch size and
     256 is ~4x faster); else 1000.
  3. time limit: 1.5 x (30,000 iterations x the measured s/iter of the chosen validation run) + 15 min, rounded up to
     whole minutes; partition gpu-short if that is <= 2 h, else gpu (8 h max). The speed is measured on a V100, the
     slowest GPU type allowed: test runs request any GPU except the T4 node (user choice 2026-11-30, option 2:
     --gres=gpu:1 --exclude=d1025,d1012), so A100 / H200 nodes can take them too.
Test runs: slurm/lowshot_train.sbatch <n> <trial> 0 <setting flags> --batch-size <B> (setup test, 30k iterations, lr
step 8k: the paper's schedule), TAG=<setting>-b<B>; then tools/collect_lowshot.py after all of them.
usage: python3 tools/lowshot_decide.py [--dry-run | --continue]
"""
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
from os.path import exists, join

ROOT = 'outputs/lowshot'
REPO = os.environ.get('TAFE_HOME', os.path.expanduser('~/tafe-net'))   # the repo on the cluster
SETTINGS = [('paper', []),
            ('sgd-wd0-definit', ['--wd', '0', '--init', 'default']),
            ('adam', ['--optim', 'adam', '--lr', '1e-4', '--elr', '1e-5', '--wd', '0'])]
MARGIN, TRAINS = 2.0, 5.0
EXCLUDE = 'd1025,d1012'          # d1025 = the T4 node (slower than V100); d1012 stalled twice on 2026-11-20
SUBMIT_CAP = 8                    # QOSMaxSubmitJobPerUserLimit on gpu / gpu-short (seen 2026-11-29)


def val_run(setting, batch):
    d = join(ROOT, 'val-n1-e1-s0-{}{}'.format(setting, '-b256' if batch == 256 else ''))
    r = dict(dir=d, score=None, s_per_iter=None)
    if exists(join(d, 'results.json')):
        f = json.load(open(join(d, 'results.json')))['final']
        r.update(score=(f['top5_novel'] + f['top5_all']) / 2, top5_novel=f['top5_novel'], top5_all=f['top5_all'])
    if exists(join(d, 'log_train.txt')):
        s = [float(m) for m in re.findall(r'([0-9.]+) s/iter', open(join(d, 'log_train.txt')).read())]
        if s:
            r['s_per_iter'] = statistics.median(s[1:] or s)          # skip the first window (warm-up)
    r['trains'] = r['score'] is not None and r['score'] >= TRAINS
    return r


def sbatch(args, env=None):
    out = subprocess.run(['sbatch', '--parsable'] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True, env=env)
    print('sbatch', ' '.join(args), '->', out.stdout.strip())
    if out.returncode != 0:
        raise SystemExit('sbatch failed')
    return out.stdout.strip().split(';')[0]


def main():
    dry = '--dry-run' in sys.argv
    if '--continue' in sys.argv:
        submit(json.load(open(join(ROOT, 'decision.json'))))
        return
    runs = {(s, b): val_run(s, b) for s, _ in SETTINGS for b in (1000, 256)}
    for (s, b), r in sorted(runs.items()):
        print('{:16s} b{:<4d} trains={!s:5s} score={} s/iter={}'.format(s, b, r['trains'], r['score'], r['s_per_iter']))
    best = {s: max([r['score'] for (s2, _), r in runs.items() if s2 == s and r['trains']] or [None], key=lambda v: -1 if v is None else v)
            for s, _ in SETTINGS}
    trained = [v for v in best.values() if v is not None]
    decision = dict(rule=__doc__.split('Rule:')[1].split('Test runs:')[0].strip(), runs={'{}-b{}'.format(*k): v for k, v in runs.items()})
    if not trained:
        decision['outcome'] = 'no setting trains on validation: nothing submitted'
        json.dump(decision, open(join(ROOT, 'decision.json'), 'w'), indent=1)
        raise SystemExit(decision['outcome'])
    setting = next(s for s, _ in SETTINGS if best[s] is not None and best[s] >= max(trained) - MARGIN)
    flags = dict(SETTINGS)[setting]
    r256 = runs[(setting, 256)]
    batch = 256 if r256['trains'] else 1000
    spi = runs[(setting, batch)]['s_per_iter']
    if spi is None:
        raise SystemExit('no s/iter measured for the chosen run')
    minutes = int(math.ceil(1.5 * 30000 * spi / 60 + 15))
    part = 'gpu-short' if minutes <= 120 else 'gpu'
    if minutes > 480:
        raise SystemExit('estimated {} min exceeds the 8 h gpu limit; not submitting'.format(minutes))
    tag = '{}-b{}'.format(setting, batch)            # run folder: outputs/lowshot/test-n<N>-e<E>-s0-<tag>
    decision.update(setting=setting, batch=batch, s_per_iter=spi, time_limit_min=minutes, partition=part, tag=tag)
    print('DECISION:', json.dumps({k: decision[k] for k in ('setting', 'batch', 's_per_iter', 'time_limit_min', 'partition', 'tag')}))
    plan = [(n, e, part if part == 'gpu' or i < 6 else 'gpu')      # gpu-short runs only 2 at a time: 4 of 10 on gpu
            for i, (n, e) in enumerate([(n, e) for n in (1, 2) for e in (1, 2, 3, 4, 5)])]
    decision.update(flags=flags, plan=plan, test_jobs=[])
    if dry:
        json.dump(decision, open(join(ROOT, 'decision.json'), 'w'), indent=1)
        print('dry run: nothing submitted; plan', plan)
        return
    submit(decision)


def submit(decision):
    """Submit the planned test runs, at most SUBMIT_CAP per partition per call (the per-user submit limit);
    if some are left, a CPU job submits them after the first two finish (lowshot_decide.py --continue).
    When all are submitted, a collector job runs after them."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SLURM_', 'SBATCH_')) or k == 'SBATCH_ACCOUNT'}   # not this job's (the account is kept)
    env['TAG'] = decision['tag']
    done = {(t['n'], t['e']) for t in decision['test_jobs']}
    count, left = {}, []
    for n, e, p in decision['plan']:
        if (n, e) in done:
            continue
        if count.get(p, 0) >= SUBMIT_CAP:
            left.append((n, e, p))
            continue
        count[p] = count.get(p, 0) + 1
        j = sbatch(['-p', p, '--time={}'.format(decision['time_limit_min']), '--gres=gpu:1', '--exclude=' + EXCLUDE,
                    '-J', 'tafe-lowshot-test-n{}-e{}'.format(n, e),
                    'slurm/lowshot_train.sbatch', str(n), str(e), '0'] + decision['flags'] +
                   ['--batch-size', str(decision['batch'])], env=env)
        decision['test_jobs'].append(dict(n=n, e=e, partition=p, job=j))
    ids = [t['job'] for t in decision['test_jobs']]
    common = ['-p', 'short', '--time=00:10:00', '--mem=2G', '-c', '1', '--output=' + join(REPO, 'logs', '%x-%j.out')]
    if left:
        decision['continue_job'] = sbatch(common + ['--dependency=afterany:' + ':'.join(ids[:2]), '-J', 'tafe-lowshot-continue',
                                                    '--wrap', 'cd ' + REPO + ' && python3 tools/lowshot_decide.py --continue'])
    else:
        decision['collect_job'] = sbatch(common + ['--dependency=afterany:' + ':'.join(ids), '-J', 'tafe-lowshot-collect',
                                                   '--wrap', 'cd ' + REPO + ' && python3 tools/collect_lowshot.py '
                                                             'outputs/lowshot | tee outputs/lowshot/summary.txt'])
    json.dump(decision, open(join(ROOT, 'decision.json'), 'w'), indent=1)
    print('wrote', join(ROOT, 'decision.json'), '| submitted', len(ids), 'of', len(decision['plan']), 'test runs')


if __name__ == '__main__':
    main()
