"""Shared utilities for the RAE high-frequency dependence study.

All latent-frequency operations act on the *normalized* RAE latent (the space the
diffusion model sees), shape (B, C, 16, 16).
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ROOT = os.path.join(SRC, '..')
sys.path.insert(0, SRC)

CONFIGS = {
    'dinov2': 'configs/stage1/pretrained/DINOv2-B.yaml',
    'mae': 'configs/stage1/pretrained/MAE.yaml',
    'siglip2': 'configs/stage1/pretrained/SigLIP2.yaml',
}


def load_rae(name, decoder_ckpt=None, device='cuda', encoder_dir=None, stat_path=None):
    """Load the official pretrained RAE. Optionally override decoder weights
    (a state_dict of rae.decoder or a fine-tune checkpoint with key 'decoder')."""
    from utils.model_utils import instantiate_from_config
    cwd = os.getcwd()
    os.chdir(ROOT)  # configs use repo-relative paths
    try:
        cfg = OmegaConf.load(CONFIGS[name])
        if encoder_dir is not None:
            cfg.stage_1.params.encoder_params.dinov2_path = encoder_dir
        if stat_path is not None:
            cfg.stage_1.params.normalization_stat_path = stat_path
        rae = instantiate_from_config(cfg.stage_1)
    finally:
        os.chdir(cwd)
    if decoder_ckpt is not None:
        sd = torch.load(decoder_ckpt, map_location='cpu')
        sd = sd.get('decoder', sd)
        missing = rae.decoder.load_state_dict(sd, strict=True)
        print('loaded decoder', decoder_ckpt, missing)
    return rae.to(device).eval().requires_grad_(False)


# ---------------------------------------------------------------- DCT / bands
def dct_matrix(n, device=None, dtype=torch.float32):
    """Orthonormal DCT-II matrix D, so coeffs = D @ X @ D.T and X = D.T @ C @ D."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    D = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    D[0] /= math.sqrt(2.0)
    return D.to(device=device, dtype=dtype)


def dct2(x):
    D = dct_matrix(x.shape[-1], x.device, x.dtype)
    return D @ x @ D.T


def idct2(c):
    D = dct_matrix(c.shape[-1], c.device, c.dtype)
    return D.T @ c @ D


def band_masks(n=16, nbands=3):
    """Non-DC coefficients sorted by radial frequency sqrt(u^2+v^2) (ties by u+v, then u),
    split into `nbands` groups with equal coefficient count. Returns (nbands, n, n) bool."""
    coords = [(u, v) for u in range(n) for v in range(n) if (u, v) != (0, 0)]
    coords.sort(key=lambda p: (math.hypot(*p), p[0] + p[1], p[0]))
    masks = torch.zeros(nbands, n, n, dtype=torch.bool)
    for b, chunk in enumerate(np.array_split(np.arange(len(coords)), nbands)):
        for j in chunk:
            masks[b, coords[j][0], coords[j][1]] = True
    return masks


def attenuate(z, mask, alpha):
    """Scale DCT coefficients inside `mask` by (1 - alpha). alpha=1 removes the band."""
    if alpha == 0:
        return z
    c = dct2(z.float())
    c = c * (1 - alpha * mask.to(c.device, c.dtype))
    return idct2(c).to(z.dtype)


def band_energy(z, masks):
    """Per-image energy in each band (sum of squared DCT coeffs over channels). (B, nbands)"""
    c2 = dct2(z.float()).pow(2)
    return torch.stack([(c2 * m.to(c2.device)).sum(dim=(1, 2, 3)) for m in masks], 1)


# ---------------------------------------------------------------- image metrics
def down2(x):
    """Anti-aliased 2x downsample."""
    return F.interpolate(x, scale_factor=0.5, mode='bilinear', antialias=True, align_corners=False)


def up2(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)


def detail(x):
    return x - up2(down2(x))


def rmse(a, b):
    """Per-image RMSE in 0-255 units."""
    return (a - b).pow(2).flatten(1).mean(1).sqrt() * 255.0


def psnr(a, b):
    mse = (a.clamp(0, 1) - b).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse)


def coarse_detail_rmse(rec, img):
    rec = rec.clamp(0, 1)
    return rmse(down2(rec), down2(img)), rmse(detail(rec), detail(img))


def bootstrap_ci(x, n_boot=10000, seed=0):
    """Mean and 95% percentile CI of per-image values x (np.ndarray, shape (N,))."""
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(x), (n_boot, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_images(path, idx=None):
    arr = np.load(path, mmap_mode='r')
    if idx is not None:
        arr = arr[idx]
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
