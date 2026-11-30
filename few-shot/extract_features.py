"""Extract the 512-d ResNet-10 (SGM) features of the low-shot ImageNet benchmark (Hariharan & Girshick, ICCV 2017)
with their released checkpoint, in the row order of their train.json / val.json, so their split files index them.

Equivalent of their save_features.py (same model code, imported from the downloaded repo files; same preprocessing:
Scale 256 -> CenterCrop 224 -> ToTensor -> Normalize ImageNet mean/std; features = the pooled trunk output), but:
  - writes .npy instead of HDF5 (h5py is not in our env): <out-dir>/<split>_feats.npy float32 [N, 512] and
    <split>_labels.npy int64 [N], row i = image i of <split>.json; every row is checked to be filled exactly once
  - reads ImageNet straight from an archive (no 1.3M small files on shared storage): the official tars, or the
    Kaggle imagenet-object-localization-challenge zip (--zip; same ILSVRC-2012 CLS-LOC images, read in place), or
      train: ILSVRC2012_img_train.tar (a tar of 1000 per-class tars <wnid>.tar)
      val:   ILSVRC2012_img_val.tar (flat ILSVRC2012_val_*.JPEG)
    or from a directory laid out as in the json (<root>/train/<wnid>/<file>, <root>/val/<wnid>/<file>)
  - train: by default only the rows the low-shot runs can use are extracted (all base-class images + the 20 listed
    candidates per novel class in the 5 split files: 556,610 of 1,281,167); the other rows stay zero and
    <split>_used.npy marks the filled rows (train_lowshot.py refuses to use an unfilled row). --all-images: all rows
  - images are matched to rows by file name (unique in both lists); the class of every train image is checked
    against the per-class tar it came from, and the checkpoint is checked by its own classifier's accuracy on the
    val images of the classes it was trained on (printed; should be far above chance)

usage: python -m few-shot.extract_features --split val --tar /path/ILSVRC2012_img_val.tar \
         --code-dir data/lowshot/code --modelfile data/lowshot/models/<...>/ResNet10_sgm/89.tar
"""
import argparse
import glob
import io
import json
import os
import sys
import tarfile
import time
import zipfile
from os.path import basename, join

import numpy as np
import torch
import torch.utils.data as tud
from PIL import Image
from torchvision import transforms

TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def decode(b):
    return TF(Image.open(io.BytesIO(b)).convert('RGB'))


class TarImages(tud.IterableDataset):
    """Yields (row, image tensor, check) from an official ILSVRC2012 archive; worker w reads members i % W == w.
    check = row's class index as implied by the per-class tar (train) or -1 (val, nothing to check against)."""

    def __init__(self, tar_path, split, name2row, wnid2label):
        self.tar_path, self.split, self.name2row, self.wnid2label = tar_path, split, name2row, wnid2label

    def __iter__(self):
        wi = tud.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        with tarfile.open(self.tar_path, 'r:') as outer:
            members = [m for m in outer.getmembers() if m.isfile()]
            for i, m in enumerate(members):
                if i % nw != wid:
                    continue
                if self.split == 'train':
                    lab = self.wnid2label[basename(m.name).split('.')[0]]
                    with tarfile.open(fileobj=outer.extractfile(m), mode='r|') as inner:
                        for im in inner:
                            row = self.name2row.get(basename(im.name), -1)
                            if im.isfile() and row >= 0:          # images not needed are skipped, not decoded
                                yield row, decode(inner.extractfile(im).read()), lab
                else:
                    row = self.name2row.get(basename(m.name), -1)
                    if row >= 0:
                        yield row, decode(outer.extractfile(m).read()), -1


class ZipImages(tud.IterableDataset):
    """Yields (row, image tensor, check) from the Kaggle 'imagenet-object-localization-challenge' zip, read in place.
    Only members under .../Data/CLS-LOC/<split>/ are used (the zip also holds annotations and the unlabelled test
    set); worker w reads members i % W == w. check = class index implied by the train folder <wnid>, else -1."""

    def __init__(self, zip_path, split, name2row, wnid2label):
        self.zip_path, self.split, self.name2row, self.wnid2label = zip_path, split, name2row, wnid2label

    def __iter__(self):
        wi = tud.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        key = 'Data/CLS-LOC/{}/'.format(self.split)
        with zipfile.ZipFile(self.zip_path) as z:
            members = [m for m in z.infolist() if key in m.filename and basename(m.filename) in self.name2row]
            for i, m in enumerate(members):
                if i % nw != wid:
                    continue
                lab = self.wnid2label[m.filename.split('/')[-2]] if self.split == 'train' else -1
                yield self.name2row[basename(m.filename)], decode(z.read(m)), lab


class DirImages(tud.Dataset):
    def __init__(self, root, names, rows):
        self.root, self.names, self.rows = root, names, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        with open(join(self.root, self.names[r]), 'rb') as f:
            return r, decode(f.read()), -1


def used_rows(split, labels, data_root, all_images):
    """Rows the low-shot runs can use. val: all (they are the test images). train: every image of the 389 base
    classes (both setups) + the 20 candidate support images per novel class listed in each of the 5 split files
    (556,610 of 1,281,167); the other novel-class images are never read by train_lowshot.py."""
    if split != 'train' or all_images:
        return np.ones(len(labels), bool)
    meta = json.load(open(join(data_root, 'label_idx.json')))
    used = np.isin(labels, meta['base_classes_1'] + meta['base_classes_2'])
    files = sorted(glob.glob(join(data_root, 'experiment_cfgs', 'splitfile_*.json')))
    if len(files) != 5:
        raise SystemExit('expected 5 split files, found {}'.format(files))
    novel = meta['novel_classes_1'] + meta['novel_classes_2']
    for f in files:
        used[np.array(json.load(open(f)))[novel].reshape(-1)] = True
    return used


def load_model(code_dir, modelfile, unsafe_load):
    sys.path.insert(0, os.path.abspath(code_dir))
    import ResNetFeat  # the benchmark's own model definition (downloaded, not vendored: CC BY-NC 4.0)
    try:
        ck = torch.load(modelfile, map_location='cpu', weights_only=not unsafe_load)
    except Exception as e:
        raise SystemExit('could not load {} with weights_only={}: {}\n(re-run with --unsafe-load only if you trust the '
                         'file)'.format(modelfile, not unsafe_load, e))
    sd = ck
    if isinstance(ck, dict):
        for k in ('state', 'state_dict', 'model'):
            if k in ck and isinstance(ck[k], dict):
                sd = ck[k]
                break
    print('checkpoint top-level keys:', list(ck.keys())[:10] if isinstance(ck, dict) else type(ck))
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    ncls = sd['classifier.weight'].shape[0]
    model = ResNetFeat.ResNet10(num_classes=ncls)
    model.load_state_dict(sd, strict=True)
    print('loaded ResNet-10 ({} classifier outputs, feature dim {})'.format(ncls, model.final_feat_dim))
    return model.eval(), ncls


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', required=True, choices=['train', 'val'])
    p.add_argument('--data-root', default='data/lowshot', help='holds train.json, val.json, label_idx.json')
    p.add_argument('--code-dir', default='data/lowshot/code')
    p.add_argument('--modelfile', required=True)
    p.add_argument('--tar', help='official ILSVRC2012_img_<split>.tar')
    p.add_argument('--zip', help='Kaggle imagenet-object-localization-challenge.zip (read in place)')
    p.add_argument('--image-root', help='directory with train/<wnid>/... and val/<wnid>/... (instead of --tar)')
    p.add_argument('--out-dir', default='data/lowshot/features/ResNet10_sgm')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='stop after this many images (smoke test; output not saved)')
    p.add_argument('--unsafe-load', action='store_true', help='torch.load with weights_only=False (pickle)')
    p.add_argument('--all-images', action='store_true', help='train: extract every image, not only the rows the '
                   'low-shot runs use (default: base-class images + the split files\' novel candidates)')
    args = p.parse_args()
    if sum(map(bool, (args.tar, args.zip, args.image_root))) != 1:
        raise SystemExit('give exactly one of --tar / --zip / --image-root')

    meta = json.load(open(join(args.data_root, args.split + '.json')))
    names, labels = meta['image_names'], np.asarray(meta['image_labels'], dtype=np.int64)
    assert len({basename(n) for n in names}) == len(names), 'file names are not unique'
    used = used_rows(args.split, labels, args.data_root, args.all_images)
    name2row = {basename(names[i]): int(i) for i in np.nonzero(used)[0]}
    print('{}: extracting {} of {} images'.format(args.split, len(name2row), len(names)))
    wnid2label = {w: i for i, w in enumerate(meta['label_names'])}
    lowshot = json.load(open(join(args.data_root, 'label_idx.json')))
    trained = np.zeros(1000, bool)
    trained[lowshot['base_classes_1'] + lowshot['base_classes_2']] = True     # the 389 classes the ConvNet saw

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, ncls = load_model(args.code_dir, args.modelfile, args.unsafe_load)
    model = model.to(device)

    if args.tar:
        ds = TarImages(args.tar, args.split, name2row, wnid2label)
    elif args.zip:
        ds = ZipImages(args.zip, args.split, name2row, wnid2label)
    else:
        ds = DirImages(args.image_root, names, np.nonzero(used)[0])
    dl = tud.DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    feats = np.zeros((len(names), model.final_feat_dim), np.float32)
    filled = np.zeros(len(names), np.int32)
    n_wrongclass = n_seen = n_cls_ok = n_cls_eval = 0
    t0 = time.time()
    with torch.no_grad():
        for rows, x, chk in dl:
            rows, chk = rows.numpy(), chk.numpy()
            n_wrongclass += int(((chk >= 0) & (chk != labels[rows])).sum())
            scores, f = model(x.to(device, non_blocking=True))
            feats[rows] = f.cpu().numpy()
            filled[rows] += 1
            if args.split == 'val' and ncls == 1000:
                tr = trained[labels[rows]]
                n_cls_eval += int(tr.sum())
                n_cls_ok += int((scores.argmax(1).cpu().numpy() == labels[rows])[tr].sum())
            n_seen += len(rows)
            if n_seen // args.batch_size % 50 == 0:
                print('{} / {} images, {:.0f} img/s'.format(n_seen, len(name2row), n_seen / (time.time() - t0)), flush=True)
            if args.limit and n_seen >= args.limit:
                break
    print('done: {} images in {:.0f} s; {} class mismatches'.format(n_seen, time.time() - t0, n_wrongclass))
    if n_cls_eval:
        print('checkpoint sanity: its own classifier, top-1 on val images of its 389 training classes: {:.2f}% '
              '(chance among 1000: 0.1%)'.format(100.0 * n_cls_ok / n_cls_eval))
    if n_wrongclass:
        raise SystemExit('ERROR: images found in a different class tar than train.json says')
    if args.limit:
        print('--limit given: smoke test only, nothing saved')
        return
    if not ((filled[used] == 1).all() and (filled[~used] == 0).all()):
        raise SystemExit('ERROR: {} needed rows missing, {} filled more than once'.format(
            int((filled[used] == 0).sum()), int((filled > 1).sum())))
    os.makedirs(args.out_dir, exist_ok=True)
    for nm, arr in (('feats', feats), ('labels', labels), ('used', used)):   # unused rows stay all-zero
        tmp = join(args.out_dir, '{}_{}.tmp.npy'.format(args.split, nm))
        np.save(tmp, arr)
        os.replace(tmp, join(args.out_dir, '{}_{}.npy'.format(args.split, nm)))
    print('wrote {}/{}_feats.npy {}, {}_labels.npy and {}_used.npy ({} rows filled)'.format(
        args.out_dir, args.split, feats.shape, args.split, args.split, int(used.sum())))


if __name__ == '__main__':
    main()
