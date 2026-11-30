"""Checks for few-shot/train_lowshot.py that need no ImageNet (run on a GPU node: slurm/check_lowshot.sbatch).
1. pair_logits == TAFENet.forward: sigmoid(pair logits) equals the released forward pass on the expanded
   (image, task) pairs (eval mode), and the embedding similarities match.
2. pipeline: a short training run on SYNTHETIC features written in the real file layout (test setup: 196 base +
   311 novel classes, real label_idx.json and splitfile_1.json if present, else synthetic ones) must run, resume
   from its checkpoint, and evaluate; with class-separable synthetic data the training loss must fall.
   Episodes (v2 trainer): only base classes, support and query images distinct and from the right class.
3. speed / memory at the paper's sizes (100 classes x --batch-size images per iteration), to size the job.
usage: python -m tools.check_lowshot [--real-meta data/lowshot] [--batch-size 1000]
"""
import argparse
import importlib
import json
import os
import shutil
import tempfile
import time
from os.path import join

import numpy as np
import torch

import models

tl = importlib.import_module('few-shot.train_lowshot')


def check_equivalence(device):
    torch.manual_seed(0)
    m = models.tafenet_default(512, 2048, 512, 2048).to(device).eval()
    for p_ in m.parameters():                       # larger weights than the init so differences are visible
        p_.data.normal_(0, 0.05)
    B, K = 7, 5
    x, desc = torch.rand(B, 512, device=device), torch.rand(K, 512, device=device)
    with torch.no_grad():
        logits, dist = tl.pair_logits(m, x, tl.meta_outputs(m, desc))
        xr = x.unsqueeze(1).repeat(1, K, 1).reshape(-1, 512)       # image-major, as in train_zsl.py
        out, w = m(xr, desc.repeat(B, 1))
    e1 = (torch.sigmoid(logits) - out.view(B, K)).abs().max().item()
    e2 = (dist - w[-1].view(B, K)).abs().max().item()
    print('1. equivalence: max |sigmoid(pair_logits) - forward| = {:.2e}, max |dist diff| = {:.2e}'.format(e1, e2))
    assert e1 < 1e-5 and e2 < 1e-5, 'pair_logits does not match TAFENet.forward'


def make_synthetic(root, real_meta):
    os.makedirs(join(root, 'experiment_cfgs'))
    fd = join(root, 'features', 'ResNet10_sgm')
    os.makedirs(fd)
    rng = np.random.RandomState(0)
    if real_meta and os.path.exists(join(real_meta, 'label_idx.json')):
        shutil.copy(join(real_meta, 'label_idx.json'), root)
        meta = json.load(open(join(root, 'label_idx.json')))
        print('   using the real label_idx.json')
    else:
        perm = rng.permutation(1000)
        meta = dict(base_classes_1=sorted(perm[:193].tolist()), novel_classes_1=sorted(perm[193:493].tolist()),
                    base_classes_2=sorted(perm[493:689].tolist()), novel_classes_2=sorted(perm[689:].tolist()))
        json.dump(meta, open(join(root, 'label_idx.json'), 'w'))
    per_class = 30                                   # small stand-in for ~1300 train / 50 val images per class
    tr_lab = np.repeat(np.arange(1000), per_class)
    centres = rng.rand(1000, 512).astype(np.float32) * 2
    tr = np.maximum(centres[tr_lab] + rng.randn(len(tr_lab), 512).astype(np.float32), 0)
    va_lab = np.repeat(np.arange(1000), 5)
    va = np.maximum(centres[va_lab] + rng.randn(len(va_lab), 512).astype(np.float32), 0)
    for nm, a in (('train_feats', tr), ('train_labels', tr_lab), ('val_feats', va), ('val_labels', va_lab)):
        np.save(join(fd, nm + '.npy'), a)
    split = [rng.choice(np.nonzero(tr_lab == c)[0], 20, replace=False).tolist() for c in range(1000)]
    json.dump(split, open(join(root, 'experiment_cfgs', 'splitfile_1.json'), 'w'))


def check_pipeline(tmp, real_meta):
    root, out = join(tmp, 'data'), join(tmp, 'run')
    make_synthetic(root, real_meta)
    common = ['--data-root', root, '--n', '2', '--expid', '1', '--save-folder', out, '--queries-per-class', '2',
              '--optim', 'adam', '--lr', '1e-4', '--elr', '1e-5', '--wd', '0',   # the runs' optimiser (paper SGD diverges)
              '--log-every', '50', '--ckpt-every', '150', '--step', '200', '--eval-every', '100']
    tl.main(common + ['--iters', '150'])                       # stops at 150 with a checkpoint
    assert os.path.exists(join(out, 'checkpoint.pth.tar'))
    tl.main(common + ['--iters', '300'])                       # must resume at 150
    log = open(join(out, 'log_train.txt')).read()
    assert 'resumed from' in log and 'at iteration 150' in log, 'did not resume'
    losses = [float(l.split(' loss ')[1].split()[0]) for l in log.splitlines() if ' loss ' in l]
    r = json.load(open(join(out, 'results.json')))
    print('2. pipeline: losses every 50 iterations {}'.format(['{:.3f}'.format(v) for v in losses]))
    print('   final (synthetic data, meaningless as a number): {}'.format(
        {k: round(v, 2) for k, v in r['final'].items() if k.startswith('top')}))
    assert losses[-1] < losses[0], 'training loss did not fall'
    assert r['final']['n_test_all'] == 5 * 507 and r['n_support'] == 311 * 2
    check_episodes(root)


def check_episodes(root, trials=200):
    """v2 episodes: only base classes; support and query images of a class are distinct images of that class;
    descriptions are the mean of the support features; targets index the episode's classes."""
    a = tl.parse_args(['--data-root', root, '--n', '2', '--save-folder', '/dev/null', '--classes-per-iter', '50',
                       '--queries-per-class', '5'])
    data = tl.LowShotData(a, 'cpu')
    first_novel_row = int(data.start[data.n_base])          # train_x is grouped by class: base classes first
    for _ in range(trials):
        sel, rows = data.episode_rows(50, 2, 5)
        assert int(sel.max()) < data.n_base and len(set(sel.tolist())) == 50, 'non-base or repeated class'
        for c, r in zip(sel.tolist(), rows.tolist()):
            assert len(set(r)) == 7, 'support and query images overlap'
            s0 = int(data.start[c])
            assert all(s0 <= v < s0 + int(data.cnt[c]) for v in r), 'image from another class'
            assert max(r) < first_novel_row, 'a novel support image was sampled'
    torch.manual_seed(0)
    x, desc, tgt = data.sample_episode(50, 2, 5)
    torch.manual_seed(0)
    _, rows = data.episode_rows(50, 2, 5)
    assert torch.allclose(desc, data.train_x[rows[:, :2]].mean(1)) and torch.equal(x, data.train_x[rows[:, 2:].reshape(-1)])
    assert torch.equal(tgt, torch.arange(50).repeat_interleave(5))
    print('   episodes: {} sampled, base classes only, support/query distinct, no novel support image'.format(trials))


def check_speed(batch_size, device):
    m = models.tafenet_default(512, 2048, 512, 2048).to(device).train()
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
    x, desc = torch.rand(batch_size, 512, device=device), torch.rand(100, 512, device=device)
    tgt = torch.randint(100, (batch_size,), device=device)
    torch.cuda.reset_peak_memory_stats()
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize()
            t = time.time()
        logits, dist = tl.pair_logits(m, x, tl.meta_outputs(m, desc))
        loss = torch.nn.functional.cross_entropy(logits, tgt) + 0.1 * dist.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    s = (time.time() - t) / 20
    m.eval()
    with torch.no_grad():
        w = tl.meta_outputs(m, torch.rand(507, 512, device=device))
        torch.cuda.synchronize()
        t = time.time()
        for i in range(0, 2560, 128):
            tl.pair_logits(m, torch.rand(128, 512, device=device), w)
        torch.cuda.synchronize()
    ev = (time.time() - t) / 2560 * 25350
    print('3. speed: {} images x 100 classes: {:.3f} s/iter -> 30k iterations {:.2f} h; peak GPU memory {:.1f} GiB; '
          'test evaluation (25,350 images x 507 classes) ~{:.0f} s'.format(
              batch_size, s, s * 30000 / 3600, torch.cuda.max_memory_allocated() / 2 ** 30, ev))


def diagnose(tmp, real_meta, device, iters=3000):
    """Training-stability diagnostic on the synthetic features: per-iteration losses, the largest |logit| and the
    gradient norm of each module, for a few variants of the settings the paper does not pin down."""
    root = join(tmp, 'diag_data')
    make_synthetic(root, real_meta)
    feats = np.load(join(root, 'features', 'ResNet10_sgm', 'train_feats.npy'))
    print('   synthetic features: mean {:.3f}, mean L2 norm {:.2f}'.format(feats.mean(), np.linalg.norm(feats, axis=1).mean()))
    variants = [('Adam 1e-4 / 1e-5 (released ZSL optimiser), released init, wd 0',
                 ['--optim', 'adam', '--lr', '1e-4', '--elr', '1e-5', '--wd', '0']),
                ('Adam 1e-4 / 1e-5, default init, wd 0', ['--optim', 'adam', '--lr', '1e-4', '--elr', '1e-5', '--wd', '0',
                                                          '--init', 'default']),
                ('SGD paper lr, default init, no clip (long)', ['--init', 'default']),
                ('SGD paper lr, released init, clip 1 (long)', ['--clip-grad', '1'])]
    for name, extra in variants:
        a = tl.parse_args(['--data-root', root, '--n', '2', '--save-folder', join(tmp, 'diag_run'),
                           '--queries-per-class', '2'] + extra)
        torch.manual_seed(0)
        data = tl.LowShotData(a, device)
        m = models.tafenet_default(512, a.feat_dim, 512, a.hidden_dim).to(device).train()
        tl.reinit(m, a.init)
        emb = [q for n_, q in m.named_parameters() if n_.startswith('meta_learner.emb')]
        rest = [q for n_, q in m.named_parameters() if not n_.startswith('meta_learner.emb')]
        opt = tl.make_optimizer(a, emb, rest)
        print('-- variant: {}'.format(name))
        for it in range(iters):
            x, desc, tgt = data.sample_episode(a.classes_per_iter, a.n, a.queries_per_class)
            logits, dist = tl.pair_logits(m, x, tl.meta_outputs(m, desc))
            oh = torch.nn.functional.one_hot(tgt, a.classes_per_iter).float()
            wt = torch.ones_like(oh)
            wt[oh == 1] = a.classes_per_iter - 1
            lc = torch.nn.functional.cross_entropy(logits, tgt)
            le = tl.weighted_mse_loss(dist, oh, wt)
            opt.zero_grad()
            (lc + a.beta * le).backward()
            if a.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(m.parameters(), a.clip_grad)
            g = {}
            for n_, q in m.named_parameters():
                if q.grad is not None:
                    k = '.'.join(n_.split('.')[:2]) if n_.startswith('meta_learner') else n_.split('.')[0]
                    g[k] = g.get(k, 0.0) + q.grad.pow(2).sum().item()
            g = {k: v ** 0.5 for k, v in g.items()}
            top = sorted(g.items(), key=lambda kv: -kv[1])[:3]
            if it < 3 or it % 250 == 0 or it == iters - 1 or not torch.isfinite(lc):
                acc = (logits.argmax(1) == tgt).float().mean().item() * 100
                print('   it {:2d} cls {:.4f} emb {:.4f} acc/100 {:.1f} max|logit| {:.3g} grad {:.3g} | top: {}'.format(
                    it, lc.item(), le.item(), acc, logits.abs().max().item(), sum(v * v for v in g.values()) ** 0.5,
                    ', '.join('{} {:.3g}'.format(k, v) for k, v in top)))
            if not torch.isfinite(lc):
                print('   -> non-finite at iteration {}'.format(it))
                break
            opt.step()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--real-meta', default='data/lowshot')
    p.add_argument('--batch-size', type=int, default=1000)
    p.add_argument('--diagnose', action='store_true', help='run only the stability diagnostic (and speed)')
    a = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')
    check_equivalence(device)
    if device == 'cuda':
        check_speed(a.batch_size, device)
    tmp = tempfile.mkdtemp(prefix='check_lowshot_')
    try:
        if a.diagnose:
            diagnose(tmp, a.real_meta, device)
            return
        check_pipeline(tmp, a.real_meta)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
