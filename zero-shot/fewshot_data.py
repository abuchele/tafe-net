import numpy as np

from .zsl_data import ZSData


class FewShotData(ZSData):
    """Low-shot extension of the xlsa17 zero-shot setting.

    BASE classes = the seen classes (`trainval_loc`: all their training samples are used).
    NOVEL classes = the unseen test classes (`test_unseen_loc`). For every novel class, `k` labelled samples
    (the SUPPORT set, drawn with `shot_seed`) join the training set; the remaining samples of the novel classes
    (the QUERY set) are what novel accuracy is measured on. k = 0 is plain (G)ZSL.

    subset='train'                 -> trainval samples + the support samples of the novel classes
    subset='test', gzsl=False      -> query samples; candidate classes = the novel classes only ("novel-only")
    subset='test', gzsl=True,
        seen=False                 -> query samples; candidates = ALL classes ("generalized", novel side)
        seen=True                  -> `test_seen_loc` samples (held-out samples of the base classes); candidates = ALL classes

    Class descriptions (attributes, optionally + GloVe class names) and feature options are those of ZSData.
    """

    def __init__(self, root, subset='train', k=1, shot_seed=0, gzsl=False, seen=False, **kwargs):
        if kwargs.get('protocol', 'test') != 'test':
            raise ValueError('FewShotData only supports protocol=test')
        super(FewShotData, self).__init__(root, subset=subset, gzsl=gzsl, seen=seen, **kwargs)
        self.k, self.shot_seed = k, shot_seed
        self.support_loc, self.query_loc = self._split_novel(k, shot_seed)

        if subset == 'train':
            base = self.att_splits['trainval_loc'].squeeze() - 1
            self.loc = np.concatenate([base, self.support_loc])
        elif gzsl and seen:
            pass                                    # base-class test samples: unchanged (test_seen_loc)
        else:
            self.loc = self.query_loc
        self.subset_labels = self.labels[self.loc]
        self.subset_feats = self.feats[self.loc]
        self.task_list = np.unique(self.labels) if gzsl else np.unique(self.subset_labels)

    def _split_novel(self, k, shot_seed):
        un = self.att_splits['test_unseen_loc'].squeeze() - 1
        support, query = [], []
        for c in np.unique(self.labels[un]):
            idx = un[self.labels[un] == c]
            if len(idx) <= k:
                raise ValueError('novel class {} has only {} samples, k={}'.format(c, len(idx), k))
            # one independent, reproducible stream per (shot_seed, class)
            idx = np.random.RandomState([shot_seed, int(c)]).permutation(idx)
            support.append(idx[:k])
            query.append(idx[k:])
        return np.concatenate(support).astype(int), np.concatenate(query).astype(int)
