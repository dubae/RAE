"""Per-position latent variance (official DINOv2 RAE stat format: mean=None, var (768,16,16))."""
import argparse, sys, numpy as np, torch
from common import load_rae, load_images
ap = argparse.ArgumentParser()
ap.add_argument('--encoder_dir', default=None)
ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=20000)
a = ap.parse_args()
rae = load_rae('dinov2', encoder_dir=a.encoder_dir)
rae.do_normalization = False
data = np.load('/mnt/nvme/duhoekim/rae/data/proc/train.npy', mmap_mode='r')
idx = np.sort(np.random.RandomState(0).choice(len(data), a.n, replace=False))
s1 = s2 = 0
with torch.no_grad():
    for i in range(0, a.n, 250):
        x = torch.from_numpy(np.ascontiguousarray(data[idx[i:i+250]])).cuda().permute(0, 3, 1, 2).float() / 255
        z = rae.encode(x).double()
        s1 = s1 + z.sum(0); s2 = s2 + (z * z).sum(0)
mean = s1 / a.n; var = (s2 / a.n - mean ** 2).float().cpu()
torch.save({'mean': None, 'var': var}, a.out)
off = torch.load('/mnt/nvme/duhoekim/rae/RAE/models/stats/dinov2/wReg_base/imagenet1k/stat.pt')['var']
print(a.out, 'var mean %.4f | official %.4f | median ratio to official %.4f' % (var.mean(), off.mean(), (var / off).median()))
