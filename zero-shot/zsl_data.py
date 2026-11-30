from scipy.io import loadmat
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from torchvision.datasets.folder import default_loader
from PIL import Image
import numpy as np
import os
from os.path import join, exists
import pickle
import pdb
import re


def glove_class_embeddings(att_splits, glove_path):
    """One L2-normalised GloVe vector per class: the mean of the vectors of the words in the class name
    (xlsa17 'allclasses_names', e.g. 'killer+whale'). Row order = class index = column order of 'att'."""
    if 'allclasses_names' not in att_splits:
        raise KeyError("att_splits.mat has no 'allclasses_names'; cannot build class-name embeddings")
    names = [str(np.asarray(n).squeeze()) for n in att_splits['allclasses_names'].squeeze()]
    toks = [[w for w in re.split(r'[+_\s\-]+', n.lower()) if w] for n in names]
    need = {w for t in toks for w in t}
    vecs = {}
    with open(glove_path, encoding='utf8') as f:
        for line in f:
            w, rest = line.split(' ', 1)
            if w in need:
                vecs[w] = np.asarray(rest.split(), dtype=np.float32)
    out = []
    for n, t in zip(names, toks):
        got = [vecs[w] for w in t if w in vecs]
        missing = [w for w in t if w not in vecs]
        if missing:
            print('class-name words without a GloVe vector: {} -> {}'.format(n, missing))
        if not got:
            raise ValueError('no GloVe vector for any word of class name {!r}'.format(n))
        v = np.mean(got, 0)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


class ZSData(data.Dataset):
    def __init__(self, root, subset='train', gzsl=False, seen=False,
                 target_transform=None, att_key='auto', feat_norm='none',
                 class_desc='att', glove_path=None, protocol='test', lite=False):
        super(ZSData, self).__init__()
        self.root = os.path.expanduser(root)
        self.target_transform = target_transform
        self.subset = subset
        # lite=True: __getitem__ returns only (feature, class index); the trainer reads the class-attribute table
        # `att[task_list]` once instead of getting a list of per-class arrays with every sample (same values)
        self.lite = lite
        self.gzsl = gzsl
        self.seen = seen

        # load mat
        self.att_splits = loadmat(join(root, 'att_splits.mat'))

        # att_key='auto' is the released behaviour (prefer the raw 'original_att');
        # 'att' / 'original_att' force one (xlsa17 'att' = per-class L2-normalised)
        if att_key != 'auto':
            self.att = self.att_splits[att_key].T
        elif 'original_att' in self.att_splits:
            self.att = self.att_splits['original_att'].T
        else:
            print('using att instead of original_att')
            self.att = self.att_splits['att'].T

        # class_desc='att+glove': append the GloVe class-name embedding to the attribute vector (richer description)
        if class_desc == 'att+glove':
            self.att = np.concatenate(
                [self.att, glove_class_embeddings(self.att_splits, glove_path)], axis=1)
        elif class_desc != 'att':
            raise ValueError(class_desc)

        # load features, label or raw images
        self.feats_labels = loadmat(join(root, 'res101.mat'))
        self.feats = self.feats_labels['features'].T
        if feat_norm == 'l2':
            self.feats = self.feats / np.linalg.norm(self.feats, axis=1, keepdims=True)
        elif feat_norm != 'none':
            raise ValueError(feat_norm)
        self.labels = self.feats_labels['labels'].astype(int).squeeze() - 1

        if protocol == 'val':
            # validation protocol (to choose GZSL calibration without touching test classes): train on 80% of the
            # samples of every `train_loc` class; the other 20% are the held-out *seen* set; `val_loc` classes
            # (disjoint from train_loc) are the pseudo-*unseen* set. Candidates = train_loc + val_loc classes only.
            tr = self.att_splits['train_loc'].squeeze() - 1
            va = self.att_splits['val_loc'].squeeze() - 1
            rng = np.random.RandomState(0)
            fit, held = [], []
            for c in np.unique(self.labels[tr]):
                idx = rng.permutation(tr[self.labels[tr] == c])
                k = int(round(0.8 * len(idx)))
                fit.append(idx[:k]); held.append(idx[k:])
            fit, held = np.concatenate(fit), np.concatenate(held)
            assert not set(self.labels[tr]) & set(self.labels[va]), 'train_loc / val_loc classes overlap'
            if self.subset == 'train':
                self.loc = fit
            elif self.gzsl and self.seen:
                self.loc = held
            else:
                self.loc = va
            self.cand_loc = np.concatenate([tr, va])
        elif protocol != 'test':
            raise ValueError(protocol)
        elif self.subset == 'train':
            self.loc = self.att_splits['trainval_loc'].squeeze() - 1
        elif self.subset == 'val':
            self.loc = self.att_splits['test_unseen_loc'].squeeze() - 1
        else:
            if self.gzsl:
                if self.seen:
                    self.loc = self.att_splits['test_seen_loc'].squeeze() - 1
                else:
                    self.loc = self.att_splits['test_unseen_loc'].squeeze() - 1
            else:
                self.loc = self.att_splits['test_unseen_loc'].squeeze() - 1

        self.subset_labels = self.labels[self.loc]
        if self.gzsl:
            self.task_list = np.unique(self.labels[self.cand_loc]) if protocol == 'val' \
                else np.unique(self.labels)
        else:
            self.task_list = np.unique(self.subset_labels)

        self.subset_feats = self.feats[self.loc]

    def __getitem__(self, index):
        img, target = self.subset_feats[index], self.subset_labels[index]
        if self.target_transform is not None:
            target = self.target_transform(target)

        # task_list is np.unique output (sorted, unique), so searchsorted == task_list.tolist().index(target)
        new_target = int(np.searchsorted(self.task_list, target))
        if self.lite:
            return img, 0, 0, new_target

        # provide a list of task
        labels, att_embs = [], []
        for t in self.task_list:
            label = int(target == t)
            att_emb = self.att[t]
            labels.append(label)
            att_embs.append(att_emb)
        return img, labels, att_embs, new_target

    def __len__(self):
        return len(self.subset_labels)
