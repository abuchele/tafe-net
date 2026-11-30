"""TAFE-Net few-shot ImageNet classification, set up to be comparable with the paper's Table 6
(Sec. 4.3, arXiv 1904.05967v1): the low-shot ImageNet benchmark of Hariharan & Girshick (ICCV 2017), top-5 accuracy on
novel classes and on all classes, n = 1 and 2 examples per novel class, five trials (splitfile_1..5).

v2 (2026-11-30): episodic meta-learning, as in weight-generator / metric few-shot methods (Matching / Prototypical
Networks, Gidaris & Komodakis 2018, imprinted weights). v1 (few-shot/train_lowshot_v1.py) also trained on the novel
support images, so at n = 1 a novel class's description was the very image to classify (a shortcut).
  training   episodes from the BASE classes only. Each iteration samples --classes-per-iter base classes; for each, n
             images form the support set (their mean feature = the class description, as a novel class at test time)
             and --queries-per-class OTHER images of the class are the queries. Support and query images are always
             distinct images (sampled without replacement within the class).
  test       novel classes are described by their n support images, which are never trained on ("At inference time,
             the model is provided with one or a few examples from the novel classes and hundreds of examples from the
             base classes", Sec. 4.3); base classes by the mean of all their training images (--base-test-desc all).

Stated in the paper, followed here:
  features        ResNet-10 trained with the SGM loss, provided by Hariharan & Girshick (512-d, frozen)
                  -> few-shot/extract_features.py writes them from their released checkpoint
  task description image features of the class ("one or few images of a certain category are used as the task
                  descriptions"); we average the features of the description images
  model           task-embedding network 3-layer FC, hidden 2048; weight generators 1 FC layer; feature network
                  3-layer FC, hidden 2048 (= models.tafenet_default with a 512-d description input)
  loss            classification + beta * embedding loss, beta = 0.1; the classification loss is a softmax cross-
                  entropy over the tasks (classes) of the minibatch (Sec. 3.3)
  optimiser       SGD, momentum 0.9, lr 0.1 (task-embedding network 0.01), divided by 10 every 8k iterations,
                  30k iterations, 100 classes sampled per iteration
  evaluation      top-5 (and top-1) on the novel classes' test images and on all test images, all classes of the
                  setup as candidates; averaged per image, as in the benchmark's low_shot.py. Final iteration only:
                  no test-set model selection.
  "Other hyper-parameters are set to the same as [17] if not mentioned."

NOT stated in the paper; our choices (all are flags, record them with the results):
  --queries-per-class 10 query images per class and episode: 100 classes x 10 = 1000 images per iteration (= the batch
                         size of the benchmark's low_shot.py)
  --wd 1e-3              weight decay (= the benchmark's low_shot.py default and its README example)
  --desc-n 0             support images averaged into a class description during training; 0 = n (matches test time)
  --base-test-desc all   test-time description of a base class: mean of all its training images ('all') or of n
                         random ones ('n'); novel classes always use their n support images
  class sampling         the classes of an episode are drawn uniformly from the base classes, without replacement
  --feat-norm none       no feature normalisation (the benchmark uses raw features)
  --init released        the released code's weight init (tiny: N(0, 0.001)); 'default' = PyTorch's
  --clip-grad 0          no gradient clipping (paper states none); see the flag's help
  embedding loss         the released code's weighted MSE between the cosine similarity and the one-hot label
  candidates             the setup's classes only (test: 196 base + 311 novel = 507); low_shot.py trains a 1000-way
                         classifier whose other 493 classes never see training data

Data (from few-shot/fetch_lowshot.sh and few-shot/extract_features.py), under --data-root:
  label_idx.json, experiment_cfgs/splitfile_<expid>.json,
  features/ResNet10_sgm/{train,val}_feats.npy (float32, rows in train.json / val.json order) and _labels.npy

Run folder (--save-folder) gets: log_train.txt, args.json, checkpoint.pth.tar (every --ckpt-every iterations;
a rerun with the same folder resumes from it), results.json (final metrics, in %).
usage: python -m few-shot.train_lowshot --n 1 --expid 1 --save-folder outputs/lowshot/test-n1-e1-s0 --seed 0
"""
import argparse
import json
import logging
import os
import time
from os.path import join

import numpy as np
import torch
import torch.nn.functional as F

import models
from utils import set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--config-name', '-cfg', type=str, default='')
    p.add_argument('--arch', '-a', default='tafenet_default')
    p.add_argument('--data-root', default='data/lowshot')
    p.add_argument('--feat-subdir', default='features/ResNet10_sgm')
    p.add_argument('--setup', default='test', choices=['test', 'val'],
                   help='test = base_classes_2 / novel_classes_2 (reported); val = *_1 (for tuning)')
    p.add_argument('--n', type=int, default=1, help='examples per novel class (benchmark: 1, 2, 5, 10, 20)')
    p.add_argument('--expid', type=int, default=1, choices=[1, 2, 3, 4, 5], help='trial = splitfile_<expid>.json')
    p.add_argument('--iters', type=int, default=30000)
    p.add_argument('--step', type=int, default=8000, help='lr x0.1 every this many iterations')
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--elr', type=float, default=0.01, help='lr of the task-embedding network')
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--optim', default='sgd', choices=['sgd', 'adam'], help='sgd = the paper; adam = the released '
                   'TAFE-Net code\'s optimiser for zero-shot (diagnostic / fallback)')
    p.add_argument('--wd', type=float, default=1e-3)
    p.add_argument('--classes-per-iter', type=int, default=100)
    p.add_argument('--queries-per-class', type=int, default=10,
                   help='query images per class per episode, distinct from its support images')
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--init', default='released', choices=['released', 'default'],
                   help='released = the TAFE-Net code\'s N(0, 0.001) / N(0, 0.01) Linear init; default = PyTorch\'s default '
                   'Linear/BatchNorm init (the paper states no init for this experiment)')
    p.add_argument('--clip-grad', type=float, default=0, help='clip the total gradient norm to this value (0 = off, '
                   'the paper states none); with the paper lr the released init diverges (tools/check_lowshot.py --diagnose)')
    p.add_argument('--desc-n', type=int, default=0, help='support images per class in a training episode (0 = n)')
    p.add_argument('--base-test-desc', default='all', choices=['all', 'n'])
    p.add_argument('--feat-norm', default='none', choices=['none', 'l2'])
    p.add_argument('--hidden-dim', type=int, default=2048)
    p.add_argument('--feat-dim', type=int, default=2048)
    p.add_argument('--eval-chunk', type=int, default=128, help='test images per forward pass')
    p.add_argument('--eval-every', type=int, default=0, help='also evaluate every k iterations (0 = final only); '
                   'logged for curves only, never used to pick the reported number')
    p.add_argument('--ckpt-every', type=int, default=2000)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--save-folder', required=True)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args(argv)


def weighted_mse_loss(input, target, weight):
    """the released TAFE-Net embedding loss (zero-shot/train_zsl.py)"""
    return (torch.sum(weight * (input - target) ** 2, 1) / weight.sum(1)).mean()


# ------------------------------------------------------------------------------------------------------------- model
def meta_outputs(m, desc):
    """task descriptions [K, E] -> the meta-learner's outputs (one gate per feature layer + the task embedding)"""
    return m.meta_learner(desc)


def pair_logits(m, x, w):
    """Every image against every task, with the modules of models.TAFENet and the arithmetic of TAFENet.forward,
    but without materialising B*K copies of the description (the meta-learner runs once per task) and without the
    final sigmoid. x [B, D]; w = meta_outputs(...) for K tasks -> logits [B, K], embedding similarity [B, K].
    tools/check_lowshot.py verifies sigmoid(logits) == TAFENet.forward on the expanded pairs."""
    h = None
    n_layers = len(m.config)
    for i in range(n_layers):
        lin = getattr(m, 'linear_{}'.format(i))
        h = lin(x).unsqueeze(1) * w[i].unsqueeze(0) if i == 0 else lin(h) * w[i].unsqueeze(0)
        if i != n_layers - 1:
            h = F.relu(h)
    dist = F.relu(F.cosine_similarity(w[-1].unsqueeze(0), h, dim=-1))
    h = F.dropout(h, 0.5, m.training)
    return m.classifier(h).squeeze(-1), dist


def make_optimizer(args, emb, rest):
    groups = [{'params': emb, 'base_lr': args.elr, 'lr': args.elr}, {'params': rest, 'base_lr': args.lr, 'lr': args.lr}]
    if args.optim == 'adam':
        return torch.optim.Adam(groups, lr=args.lr, weight_decay=args.wd)
    return torch.optim.SGD(groups, lr=args.lr, momentum=args.momentum, weight_decay=args.wd)


def reinit(m, mode):
    if mode == 'default':
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.BatchNorm1d)):
                mod.reset_parameters()


# -------------------------------------------------------------------------------------------------------------- data
class LowShotData(object):
    """Base-class training images + the n support images of each novel class (from the benchmark's split file),
    grouped by class on the GPU; and the test images (ImageNet val) of the setup's classes."""

    def __init__(self, args, device):
        meta = json.load(open(join(args.data_root, 'label_idx.json')))
        sfx = '2' if args.setup == 'test' else '1'
        base = np.array(sorted(meta['base_classes_' + sfx]))
        novel = np.array(sorted(meta['novel_classes_' + sfx]))
        self.classes = np.concatenate([base, novel])            # class index c -> ImageNet label
        self.n_base, self.n_novel = len(base), len(novel)
        lab2c = -np.ones(1000, dtype=np.int64)
        lab2c[self.classes] = np.arange(len(self.classes))

        split = np.array(json.load(open(join(args.data_root, 'experiment_cfgs', 'splitfile_{}.json'.format(args.expid)))))
        if args.n > split.shape[1]:
            raise ValueError('n={} > {} candidates per class in the split file'.format(args.n, split.shape[1]))
        support = np.sort(split[novel, :args.n].reshape(-1))     # rows of train_feats.npy, as in low_shot.py

        fd = join(args.data_root, args.feat_subdir)
        tr_lab = np.load(join(fd, 'train_labels.npy'))
        if not np.all(np.isin(tr_lab[support], novel)):
            raise ValueError('split-file rows do not point at novel-class images: feature rows are not in train.json order')
        rows = np.sort(np.concatenate([np.nonzero(np.isin(tr_lab, base))[0], support]))   # sorted: fast mmap reads
        used_f = join(fd, 'train_used.npy')                      # written by extract_features.py
        if os.path.exists(used_f) and not np.load(used_f)[rows].all():
            raise ValueError('some training rows were not extracted (see train_used.npy); re-extract with --all-images')
        tr_feat = np.load(join(fd, 'train_feats.npy'), mmap_mode='r')
        x = np.ascontiguousarray(tr_feat[rows])
        c = lab2c[tr_lab[rows]]
        order = np.argsort(c, kind='stable')                    # group the images by class
        x, c = x[order], c[order]
        self.train_x = self._norm(torch.from_numpy(x).float(), args.feat_norm).to(device)
        cnt = np.bincount(c, minlength=len(self.classes))
        self.cnt = torch.as_tensor(cnt, device=device)
        self.start = torch.as_tensor(np.concatenate([[0], np.cumsum(cnt)[:-1]]), device=device)
        self.support_rows = support
        assert (cnt[self.n_base:] == args.n).all(), 'every novel class must have exactly n support images'

        te_lab = np.load(join(fd, 'val_labels.npy'))
        keep = np.nonzero(lab2c[te_lab] >= 0)[0]
        te_feat = np.load(join(fd, 'val_feats.npy'), mmap_mode='r')
        self.test_x = self._norm(torch.from_numpy(np.ascontiguousarray(te_feat[keep])).float(), args.feat_norm).to(device)
        self.test_c = torch.as_tensor(lab2c[te_lab[keep]], device=device)
        self.device = device

    @staticmethod
    def _norm(x, mode):
        return F.normalize(x, dim=1) if mode == 'l2' else x

    def descriptions(self, cls, k, gen=None):
        """mean feature of k images per class in `cls`: all images if a class has <= k (novel classes: their n
        support images), else k drawn at random with replacement (base classes, ~1300 images: duplicates are rare)"""
        cnt, start = self.cnt[cls].unsqueeze(1), self.start[cls].unsqueeze(1)
        offs = torch.arange(k, device=self.device).unsqueeze(0)
        rnd = (torch.rand(len(cls), k, device=self.device, generator=gen) * cnt).long()
        idx = start + torch.where(cnt <= k, torch.minimum(offs, cnt - 1), rnd)
        return self.train_x[idx].mean(1)

    def class_means(self):
        """mean of all training images of every class (base: all; novel: the n support images)"""
        sums = torch.zeros(len(self.classes), self.train_x.size(1), device=self.device)
        cid = torch.repeat_interleave(torch.arange(len(self.classes), device=self.device), self.cnt)
        sums.index_add_(0, cid, self.train_x)
        return sums / self.cnt.unsqueeze(1).float()

    def episode_rows(self, k_classes, n_support, n_query):
        """one training episode: k_classes base classes drawn without replacement; for each, n_support + n_query
        DISTINCT images drawn without replacement (the first n_support are the support set). Returns the classes
        [k] and the rows of train_x [k, n_support + n_query]."""
        if k_classes > self.n_base:
            raise ValueError('{} classes per episode > {} base classes'.format(k_classes, self.n_base))
        sel = torch.randperm(self.n_base, device=self.device)[:k_classes]
        cnt = self.cnt[sel]
        m = n_support + n_query
        if int(cnt.min()) < m:
            raise ValueError('a base class has {} images < {} support + query'.format(int(cnt.min()), m))
        # random keys; positions past a class's count get key 2 (> any rand), so the m smallest are distinct valid offsets
        keys = torch.rand(k_classes, int(cnt.max()), device=self.device)
        keys[torch.arange(keys.size(1), device=self.device).unsqueeze(0) >= cnt.unsqueeze(1)] = 2.0
        offs = keys.topk(m, dim=1, largest=False).indices
        return sel, self.start[sel].unsqueeze(1) + offs

    def sample_episode(self, k_classes, n_support, n_query):
        """-> query features [k * n_query, D], class descriptions [k, D] (mean of the support features), targets"""
        _, rows = self.episode_rows(k_classes, n_support, n_query)
        desc = self.train_x[rows[:, :n_support]].mean(1)
        x = self.train_x[rows[:, n_support:].reshape(-1)]
        tgt = torch.arange(k_classes, device=self.device).repeat_interleave(n_query)
        return x, desc, tgt


# -------------------------------------------------------------------------------------------------------- train/test
@torch.no_grad()
def evaluate(m, data, args):
    m.eval()
    desc = data.class_means()
    if args.base_test_desc == 'n':
        g = torch.Generator(device=data.device).manual_seed(1000 + args.expid)
        desc[:data.n_base] = data.descriptions(torch.arange(data.n_base, device=data.device), args.n, gen=g)
    w = meta_outputs(m, desc)
    c1, c5 = [], []
    for i in range(0, len(data.test_x), args.eval_chunk):
        logits, _ = pair_logits(m, data.test_x[i:i + args.eval_chunk], w)
        top = logits.topk(5, 1).indices
        y = data.test_c[i:i + args.eval_chunk].unsqueeze(1)
        c1.append(top[:, :1] == y)
        c5.append((top == y).any(1, keepdim=True))
    c1, c5 = torch.cat(c1).squeeze(1).float(), torch.cat(c5).squeeze(1).float()
    nov = data.test_c >= data.n_base
    res = {}
    for name, mask in (('novel', nov), ('base', ~nov), ('all', torch.ones_like(nov))):
        res['top1_' + name] = 100 * c1[mask].mean().item()
        res['top5_' + name] = 100 * c5[mask].mean().item()
    res['n_test_novel'], res['n_test_all'] = int(nov.sum()), int(len(nov))
    m.train()
    return res


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.save_folder, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%m-%d %H:%M:%S',
                        handlers=[logging.FileHandler(join(args.save_folder, 'log_train.txt')), logging.StreamHandler()])
    json.dump(vars(args), open(join(args.save_folder, 'args.json'), 'w'), indent=1)
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    desc_n = args.desc_n or args.n

    data = LowShotData(args, device)
    data.episode_rows(args.classes_per_iter, desc_n, args.queries_per_class)      # fail fast on impossible sizes
    logging.info('setup={} n={} expid={}: {} base + {} novel classes; {} training images ({} support); '
                 '{} test images'.format(args.setup, args.n, args.expid, data.n_base, data.n_novel, len(data.train_x),
                                         len(data.support_rows), len(data.test_x)))
    logging.info('episodes (v2): {} base classes x ({} support + {} query) images; novel support images are used only '
                 'as test-time descriptions'.format(args.classes_per_iter, desc_n, args.queries_per_class))

    d = data.train_x.size(1)
    m = models.__dict__[args.arch](d, args.feat_dim, d, args.hidden_dim).to(device)
    reinit(m, args.init)
    emb = [p for n_, p in m.named_parameters() if n_.startswith('meta_learner.emb')]
    rest = [p for n_, p in m.named_parameters() if not n_.startswith('meta_learner.emb')]
    opt = make_optimizer(args, emb, rest)

    ck_path = join(args.save_folder, 'checkpoint.pth.tar')
    it0, history = 0, []
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        m.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        it0, history = ck['iter'], ck.get('history', [])
        torch.set_rng_state(ck['rng_cpu'].cpu())          # map_location moved them to the GPU; RNG states must be CPU
        if device == 'cuda' and ck.get('rng_cuda') is not None:
            torch.cuda.set_rng_state(ck['rng_cuda'].cpu())
        logging.info('resumed from {} at iteration {}'.format(ck_path, it0))

    def save(it):
        st = dict(iter=it, model=m.state_dict(), opt=opt.state_dict(), history=history, rng_cpu=torch.get_rng_state(),
                  rng_cuda=torch.cuda.get_rng_state() if device == 'cuda' else None, args=vars(args))
        torch.save(st, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)

    m.train()
    t0, run_loss, run_acc = time.time(), 0.0, 0.0
    for it in range(it0, args.iters):
        for g in opt.param_groups:
            g['lr'] = g['base_lr'] * (0.1 ** (it // args.step))
        x, desc, tgt = data.sample_episode(args.classes_per_iter, desc_n, args.queries_per_class)
        logits, dist = pair_logits(m, x, meta_outputs(m, desc))
        onehot = F.one_hot(tgt, args.classes_per_iter).float()
        weight = torch.ones_like(onehot)
        weight[onehot == 1] = args.classes_per_iter - 1
        loss_cls = F.cross_entropy(logits, tgt)
        loss_emb = weighted_mse_loss(dist, onehot, weight)
        loss = loss_cls + args.beta * loss_emb
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), args.clip_grad)
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss at iteration {}'.format(it))
        run_loss += loss.item()
        run_acc += (logits.argmax(1) == tgt).float().mean().item()
        done = it + 1
        if done % args.log_every == 0:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else 0
            logging.info('iter {}/{} lr {:.4g} loss {:.4f} (cls {:.4f} emb {:.4f}) train top1/{} {:.2f} | '
                         '{:.3f} s/iter, peak GPU mem {:.1f} GiB'.format(
                             done, args.iters, opt.param_groups[1]['lr'], run_loss / args.log_every, loss_cls.item(),
                             loss_emb.item(), args.classes_per_iter, 100 * run_acc / args.log_every,
                             (time.time() - t0) / args.log_every, mem))
            t0, run_loss, run_acc = time.time(), 0.0, 0.0
        if args.eval_every and done % args.eval_every == 0 and done != args.iters:
            r = evaluate(m, data, args)
            history.append(dict(iter=done, **r))
            logging.info('iter {} (curve only) top5 novel {:.2f} all {:.2f}'.format(done, r['top5_novel'], r['top5_all']))
        if done % args.ckpt_every == 0 or done == args.iters:
            save(done)

    t = time.time()
    res = evaluate(m, data, args)
    logging.info('evaluation took {:.0f} s'.format(time.time() - t))
    out = dict(method='episodic-base-v2', setup=args.setup, n=args.n, expid=args.expid, seed=args.seed, iters=args.iters, final=res,
               history=history, n_train=len(data.train_x), n_support=len(data.support_rows), args=vars(args))
    json.dump(out, open(join(args.save_folder, 'results.json'), 'w'), indent=1)
    logging.info('** final (iteration {}): top-5 novel {:.2f} | all {:.2f} || top-1 novel {:.2f} | all {:.2f} | '
                 'top-5 base {:.2f}'.format(args.iters, res['top5_novel'], res['top5_all'], res['top1_novel'],
                                            res['top1_all'], res['top5_base']))


if __name__ == '__main__':
    main()
