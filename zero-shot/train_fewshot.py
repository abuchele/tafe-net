"""Few-shot (low-shot) training of TAFE-Net on precomputed features: K labelled samples of every novel class are added to
the training set of the base classes, and the class description (attributes, optionally + GloVe class names) is the task
description, exactly as in zero-shot training. K = 0 reproduces (G)ZSL.

This is NOT the paper's ImageNet low-shot protocol (Sec. 4.3: ResNet-10 features, SGM loss, SGD, 100 classes per iteration;
needs ImageNet). It reuses the verified xlsa17 pipeline, so the same fixes apply (--loss bce --feat-norm l2 --att-key att).

usage (same arguments as train_zsl, plus the few-shot ones; slurm/train.sbatch works unchanged):
  TAG=k5-ss0 sbatch -J tafe-awa2-fewshot-k5-ss0 slurm/train.sbatch awa2-fewshot 0 --k 5 --shot-seed 0
    --seed       model initialisation / training randomness
    --shot-seed  which K samples of each novel class are the support set (vary it to measure the sampling variance)
Writes results.json in the run folder: final-epoch metrics (honest) and best-epoch metrics (chosen on the query set).
Metrics are the released code's batch-averaged per-class top-1 (%), so they are comparable with the train_zsl runs:
  novel_only = accuracy on novel classes with only the novel classes as candidates;
  gen_novel / gen_base / H = generalized setting, all classes are candidates.
"""
import argparse
import json
import logging
import os
from os.path import join

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.utils.data

import models
from utils import adjust_learning_rate_epoch, save_args, set_seed
from .fewshot_data import FewShotData
from .train_zsl import train, validate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', '-a', default='tafenet_default')
    p.add_argument('--config-name', '-cfg', type=str, default='')
    p.add_argument('--cmd', choices=['train'], type=str, default='train')
    p.add_argument('--save-folder', default='zero-shot/checkpoints', type=str)
    p.add_argument('--dataset', default='awa2', choices=['awa2', 'cub', 'sun', 'awa1', 'apy'])
    p.add_argument('--data-root', default='data/zero-shot', type=str)
    p.add_argument('--batch-size', '-b', default=32, type=int)
    p.add_argument('--num-workers', default=16, type=int)
    p.add_argument('--emb-dim', type=int, default=85)
    p.add_argument('--input-dim', type=int, default=2048)
    p.add_argument('--feat-dim', type=int, default=2048)
    p.add_argument('--hidden-dim', type=int, default=2048)
    p.add_argument('--lr', default=1e-4, type=float)
    p.add_argument('--elr', default=1e-5, type=float)
    p.add_argument('--blr', default=1e-4, type=float)
    p.add_argument('--epochs', default=60, type=int)
    p.add_argument('--step-ratio', default=0.1, type=float)
    p.add_argument('--low', type=int, default=30)
    p.add_argument('--high', type=int, default=60)
    p.add_argument('--beta', type=float, default=1)
    p.add_argument('--att-key', default='auto', choices=['auto', 'att', 'original_att'])
    p.add_argument('--loss', default='logits', choices=['logits', 'bce'])
    p.add_argument('--feat-norm', default='none', choices=['none', 'l2'])
    p.add_argument('--class-desc', default='att', choices=['att', 'att+glove'])
    p.add_argument('--glove-path', default='data/raw/glove/glove.6B.300d.txt', type=str)
    p.add_argument('--k', type=int, default=1, help='labelled samples per novel class (0 = zero-shot)')
    p.add_argument('--shot-seed', type=int, default=0, help='which k samples per novel class form the support set')
    p.add_argument('--balance', default='class', choices=['class', 'none'],
                   help='class = class-balanced sampling (every class equally likely per draw; novel samples repeat), '
                        'none = uniform over samples (novel classes are then rare)')
    p.add_argument('--lite-data', action='store_true', help='fast data path, see train_zsl.py')
    p.add_argument('--eval-every', type=int, default=1)
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()
    if args.seed is not None:
        set_seed(args.seed)
    args.save_path = join(args.save_folder, args.dataset, args.arch, args.config_name)
    os.makedirs(args.save_path, exist_ok=True)
    args.run_id = len(os.listdir(args.save_path)) + 1
    args.save_path = join(args.save_path, 'run_{}'.format(args.run_id))
    os.makedirs(args.save_path, exist_ok=True)
    args.logger_file = join(args.save_path, 'log_train.txt')
    save_args(args)
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, datefmt='%m-%d-%y %H:%M',
                        format="[%(asctime)-15s %(filename)s:%(lineno)d %(funcName)s] %(message)s",
                        handlers=[logging.FileHandler(args.logger_file, mode='w'), logging.StreamHandler()])
    logging.info('few-shot training: dataset={} k={} shot_seed={} balance={}'.format(
        args.dataset, args.k, args.shot_seed, args.balance))
    run(args)


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = models.__dict__[args.arch](args.emb_dim, args.feat_dim, args.input_dim, args.hidden_dim).to(device)
    if device == 'cuda':
        model = torch.nn.DataParallel(model)
        cudnn.benchmark = True

    feat_params, classifier_params, gate_params, emb_params = [], [], [], []
    for n, prm in model.named_parameters():
        if 'emb' in n:
            emb_params.append(prm)
        elif 'gate' in n:
            gate_params.append(prm)
        elif 'classifier' in n:
            classifier_params.append(prm)
        else:
            feat_params.append(prm)
    optimizer = torch.optim.Adam([
        {'params': emb_params, 'name': 'embedding'}, {'params': gate_params, 'name': 'gate'},
        {'params': classifier_params, 'name': 'classifier'}, {'params': feat_params, 'name': 'feature'}], args.lr)
    criterion = (nn.BCELoss() if args.loss == 'bce' else nn.BCEWithLogitsLoss()).to(device)

    fk = dict(root=join(args.data_root, args.dataset), k=args.k, shot_seed=args.shot_seed, att_key=args.att_key,
              feat_norm=args.feat_norm, class_desc=args.class_desc, glove_path=args.glove_path,
              lite=args.lite_data)
    trainset = FewShotData(subset='train', **fk)
    novel_set = FewShotData(subset='test', gzsl=False, **fk)
    gen_novel_set = FewShotData(subset='test', gzsl=True, seen=False, **fk)
    gen_base_set = FewShotData(subset='test', gzsl=True, seen=True, **fk)
    n_novel = len(np.unique(novel_set.subset_labels))
    logging.info('train {} samples / {} classes (support samples: {}); novel classes {}; query {} samples; base test {} samples'.format(
        len(trainset), len(trainset.task_list), len(trainset.support_loc), n_novel, len(novel_set), len(gen_base_set)))

    if args.balance == 'class':
        cnt = np.bincount(trainset.subset_labels)
        w = 1.0 / cnt[trainset.subset_labels]
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                                         num_samples=len(trainset), replacement=True)
        train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, sampler=sampler,
                                                   num_workers=args.num_workers, pin_memory=True)
    else:
        train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                                                   num_workers=args.num_workers, pin_memory=True)
    novel_loader = torch.utils.data.DataLoader(novel_set, batch_size=args.batch_size, shuffle=False,
                                               num_workers=args.num_workers, pin_memory=True)
    gen_novel_loader = torch.utils.data.DataLoader(gen_novel_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    gen_base_loader = torch.utils.data.DataLoader(gen_base_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    history = []
    for epoch in range(args.epochs):
        adjust_learning_rate_epoch(args, optimizer, epoch)
        train(args, train_loader, model, criterion, optimizer, epoch)
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            nov = validate(args, novel_loader, model)
            u = validate(args, gen_novel_loader, model)
            s = validate(args, gen_base_loader, model)
            h = 2 * u * s / (u + s) if u + s > 0 else 0.0
            history.append(dict(epoch=epoch, novel_only=nov, gen_novel=u, gen_base=s, H=h))
            logging.info('Epoch [{}] Val: * FewShot k={} | novel-only top1: {:.4f} | generalized novel: {:.4f} '
                         'base: {:.4f} H: {:.4f}'.format(epoch, args.k, nov, u, s, h))

    torch.save({'epoch': args.epochs, 'arch': args.arch, 'state_dict': model.state_dict()},
               join(args.save_path, 'checkpoint_latest.pth.tar'))
    best_nov = max(history, key=lambda r: r['novel_only'])
    best_h = max(history, key=lambda r: r['H'])
    res = dict(dataset=args.dataset, k=args.k, shot_seed=args.shot_seed, seed=args.seed, balance=args.balance,
               config=args.config_name, final=history[-1], best_novel_only=best_nov, best_H=best_h,
               n_train=len(trainset), n_support=int(len(trainset.support_loc)), n_novel_classes=n_novel,
               support_loc=trainset.support_loc.tolist(), history=history)
    json.dump(res, open(join(args.save_path, 'results.json'), 'w'))
    logging.info('** final: novel-only {:.4f} | generalized novel {:.4f} base {:.4f} H {:.4f}'.format(
        history[-1]['novel_only'], history[-1]['gen_novel'], history[-1]['gen_base'], history[-1]['H']))
    logging.info('** best epoch (chosen on the query set, optimistic): novel-only {:.4f} (ep {}), H {:.4f} (ep {})'.format(
        best_nov['novel_only'], best_nov['epoch'], best_h['H'], best_h['epoch']))


if __name__ == '__main__':
    main()
