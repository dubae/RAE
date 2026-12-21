"""Figures in the exact layout of Skorokhodov et al. 2025 (arXiv 2502.14831).

fig2: latent frequency profile (8x8 blockwise DCT, A_uv=|D_uv/D_00|, zigzag 0..63), RGB vs RAE encoders.
fig4: same, log-y, DINOv2-B RAE vanilla vs encoder-side FT vs FT+SE.
fig1: FID vs DiT iteration (dashed = vanilla, solid = +SE).
Line = median over (images, channels, blocks); band = interquartile range. (RAE latents have
near-zero-DC blocks, so the per-block mean of |D/D00| is outlier-dominated; the median is robust.)
Latents are the normalized RAE latents the DiT is trained on.
"""
import argparse, glob, json, os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from common import dct2, load_images, load_rae
from zigzag import zigzag_order

R = '/mnt/nvme/duhoekim/rae/results/report'
C = ['#257de0', '#f47230', '#00b894']


def profile(x):
    """x (B,C,16,16) -> (median, q25, q75) over 64 zigzag indices of |D_uv/D_00| on 8x8 blocks."""
    B, Ch, H, W = x.shape
    b = x.double().reshape(B, Ch, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5).reshape(B, Ch, -1, 8, 8)
    D = dct2(b)
    A = (D / D[..., :1, :1]).abs()
    zz = zigzag_order(8)
    A = torch.stack([A[..., u, v] for u, v in zz], -1).reshape(-1, 64).float()
    q = torch.quantile(A[torch.randperm(len(A))[:200000]], torch.tensor([0.25, 0.5, 0.75]), dim=0)
    return q[1].numpy(), q[0].numpy(), q[2].numpy()


@torch.no_grad()
def latents(m, imgs, **kw):
    rae = load_rae(m, **kw)
    z = torch.cat([rae.encode(imgs[s:s + 50].cuda()) for s in range(0, len(imgs), 50)]).cpu()
    del rae; torch.cuda.empty_cache()
    return z


def style(ax):
    ax.grid(color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)
    ax.set_xlabel('Zigzag Frequency Index', fontsize=9); ax.set_ylabel('Normalized Amplitude', fontsize=9)
    ax.set_xticks(range(0, 64, 10)); ax.set_xlim(-2, 65)
    if not ax.get_yscale() == "log": ax.set_ylim(-0.02, 1.05)


def plot_profiles(curves, out, logy=False, ncol=2):
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for name, (med, lo, hi), col, ls in curves:
        x = np.arange(64)
        ax.plot(x, med, ls, color=col, lw=1.6, label=name)
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
    if logy:
        ax.set_yscale('log')
    style(ax)
    ax.legend(fontsize=7.5, ncol=ncol, frameon=True, framealpha=0.9, loc='upper right', handlelength=1.6)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def fig2(imgs):
    rgb = F.interpolate(imgs, size=16, mode='bilinear', antialias=True, align_corners=False)
    curves = [('RGB', profile(rgb), 'black', '-')]
    for (m, n), c in zip([('dinov2', 'RAE DINOv2-B'), ('mae', 'RAE MAE-B'), ('siglip2', 'RAE SigLIP2-B')], C):
        curves.append((n, profile(latents(m, imgs)), c, '-'))
    plot_profiles(curves, f'{R}/fig2_paper.png', logy=False, ncol=1)
    return {n: dict(zip(['median', 'q25', 'q75'], [v.tolist() for v in p])) for n, p, _, _ in curves}


def fig4(imgs, ck):
    rgb = F.interpolate(imgs, size=16, mode='bilinear', antialias=True, align_corners=False)
    curves = [('RGB', profile(rgb), 'black', '-'),
              ('RAE DINOv2-B (vanilla)', profile(latents('dinov2', imgs)), '#6b6b6b', '--'),
              ('RAE + FT', profile(latents('dinov2', imgs, encoder_dir=f'{ck}/ft/encoder', stat_path=f'{ck}/ft/stat.pt')), C[0], '-'),
              ('RAE + FT-SE', profile(latents('dinov2', imgs, encoder_dir=f'{ck}/ftse/encoder', stat_path=f'{ck}/ftse/stat.pt')), C[1], '-')]
    plot_profiles(curves, f'{R}/fig4_paper.png', logy=True, ncol=1)
    return {n: dict(zip(['median', 'q25', 'q75'], [v.tolist() for v in p])) for n, p, _, _ in curves}


def parse_fid(run_dir):
    """FID points from the repo's train.py stdout log (lines '[Eval] Step N Metrics:' then '  fid: x')."""
    out, step = [], None
    for line in open(run_dir):
        m = re.search(r'\[Eval\] Step (\d+) Metrics', line)
        if m:
            step = int(m.group(1))
        m = re.match(r'\s+fid: ([\d.]+)', line)
        if m and step is not None:
            out.append((step, float(m.group(1)))); step = None
    return out


def fig1(logs):
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    style_map = {'vanilla': ('DiT$^{DH}$-S + RAE (vanilla)', C[0], '--'),
                 'ft': ('DiT$^{DH}$-S + RAE FT (no SE)', '#6b6b6b', ':'),
                 'ftse': ('DiT$^{DH}$-S + RAE FT-SE', C[0], '-')}
    res = {}
    for k, path in logs.items():
        pts = parse_fid(path)
        if not pts:
            continue
        s, f = zip(*pts); res[k] = pts
        n, c, ls = style_map[k]
        ax.plot(s, f, ls, color=c, marker='o', ms=3.5, lw=1.4, label=n)
    ax.grid(color='#e6e6e6', lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
    ax.set_xlabel('Iteration', fontsize=9); ax.set_ylabel('FID (10K)', fontsize=9)
    ax.legend(fontsize=7.5, frameon=True, framealpha=0.9)
    fig.tight_layout(); fig.savefig(f'{R}/fig1_paper.png', dpi=200); plt.close(fig)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', nargs='+', default=['2'])
    ap.add_argument('--ckpt', default='/mnt/nvme/duhoekim/rae/ckpt/encse6k_p0')
    ap.add_argument('--logs', default='/mnt/nvme/duhoekim/rae/logs')
    a = ap.parse_args()
    imgs = load_images('/mnt/nvme/duhoekim/rae/data/proc/eval200.npy')
    S = {}
    if '2' in a.which: S['fig2'] = fig2(imgs)
    if '4' in a.which: S['fig4'] = fig4(imgs, a.ckpt)
    if '1' in a.which: S['fig1'] = fig1({'vanilla': f'{a.logs}/dit_vanilla.log', 'ft': f'{a.logs}/dit_ft-p0.log',
                                         'ftse': f'{a.logs}/dit_ftse-p0.log'})
    for k, v in S.items():
        json.dump(v, open(f'{R}/{k}_paper.json', 'w'), indent=1)
    if 'fig2' in S or 'fig4' in S:
        for k in [x for x in ['fig2', 'fig4'] if x in S]:
            for n, p in S[k].items():
                print(k, n, 'A@1 %.3f  A@32 %.3f  A@63 %.3f' % (p['median'][1], p['median'][32], p['median'][63]))
    if 'fig1' in S: print(S['fig1'])
