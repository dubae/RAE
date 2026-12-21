"""Decode ImageNet parquet shards -> ADM center-crop 256 -> uint8 array (N,256,256,3) on NVMe."""
import argparse, glob, io, os, sys
import numpy as np, pyarrow.parquet as pq
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.train_utils import center_crop_arr

def load(b):
    return np.asarray(center_crop_arr(Image.open(io.BytesIO(b)).convert('RGB'), 256), dtype=np.uint8)

def shard_rows(path):
    t = pq.read_table(path, columns=['image', 'label'])
    return [r['bytes'] for r in t.column('image').to_pylist()], t.column('label').to_numpy()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=-1, help='random subset size (-1 = all)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    bs, ls = [], []
    for s in sorted(sum([glob.glob(x) for x in a.shards], [])):
        b, l = shard_rows(s); bs += b; ls.append(l); print(s, len(b), flush=True)
    ls = np.concatenate(ls)
    idx = np.arange(len(bs))
    if a.n > 0:
        idx = np.sort(np.random.RandomState(a.seed).choice(len(bs), a.n, replace=False))
    arr = np.lib.format.open_memmap(a.out + '.npy', mode='w+', dtype=np.uint8, shape=(len(idx), 256, 256, 3))
    with Pool(64) as p:
        for i, im in enumerate(p.imap(load, (bs[j] for j in idx), chunksize=64)):
            arr[i] = im
    arr.flush(); np.save(a.out + '_labels.npy', ls[idx])
    print('saved', arr.shape)
