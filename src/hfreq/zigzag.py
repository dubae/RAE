"""Zigzag-order DCT figures in the style of Skorokhodov et al. 2025 (Fig. 2 / Fig. 4).

(a) Latent frequency profile: per-channel 16x16 DCT, |D_uv| in zigzag order, averaged over
    images & channels, normalized by the non-DC RMS amplitude (RAE latents are ~zero-mean per
    channel, so the paper's |D_uv/D_00| is ill-conditioned). RGB is anti-alias-downsampled to
    the same 16x16 grid, as in the paper.
(b) Decoder dependence profile (DINOv2-B): zero one zigzag bin (16 consecutive indices) of
    the latent before decoding -> coarse-structure RMSE increase. Pretrained / FT-base / FT-seq.
    (The encoder is frozen, so the latent spectrum of (a) is identical for all decoders;
    the improvement lives in the decoder's dependence on each frequency.)
(c) Low-pass cutoff: keep zigzag indices < k only -> coarse RMSE increase.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import bootstrap_ci, coarse_detail_rmse, dct2, idct2, load_images, load_rae

C = ['#257de0', '#f47230', '#00b894']
GRAY = '#6b6b6b'
INK = '#222222'


def zigzag_order(n):
    """JPEG zigzag: list of (u,v) of length n*n, ascending frequency."""
    out = []
    for s in range(2 * n - 1):
        diag = [(u, s - u) for u in range(n) if 0 <= s - u < n]
        out += diag if s % 2 else diag[::-1]
    return out


def style(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#bbbbbb')
    ax.tick_params(colors='#444444', labelsize=9)
    ax.grid(axis='y', color='#eeeeee', lw=0.8); ax.set_axisbelow(True)


def profile(x16):
    """x16: (B, C, 16, 16) -> per-image zigzag profile (B, 256) normalized by non-DC RMS."""
    zz = zigzag_order(16)
    A = dct2(x16.double()).abs()  # (B,C,16,16)
    A = A / A.pow(2).sum((-2, -1), keepdim=True).sub(A[..., :1, :1].pow(2)).div(255).sqrt().clamp_min(1e-12)
    prof = torch.stack([A[..., u, v] for u, v in zz], -1)  # (B,C,256)
    return prof.mean(1).float().cpu().numpy()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval_npy', default='/mnt/nvme/duhoekim/rae/data/proc/eval200.npy')
    ap.add_argument('--ckpt', default='/mnt/nvme/duhoekim/rae/ckpt/ft8k')
    ap.add_argument('--out', default='/mnt/nvme/duhoekim/rae/results/report')
    ap.add_argument('--nbins', type=int, default=16)
    a = ap.parse_args()
    dev = 'cuda'
    imgs = load_images(a.eval_npy)
    zz = zigzag_order(16)

    # ---------------- (a) spectra
    rgb16 = F.interpolate(imgs, size=16, mode='bilinear', antialias=True, align_corners=False)
    prof = {'RGB (16×16)': profile(rgb16)}
    lat = {}
    for m, name in [('dinov2', 'DINOv2-B'), ('mae', 'MAE-B'), ('siglip2', 'SigLIP2-B')]:
        rae = load_rae(m)
        z = torch.cat([rae.encode(imgs[s:s + 50].to(dev)) for s in range(0, len(imgs), 50)])
        prof[name] = profile(z)
        if m == 'dinov2':
            lat['dinov2'] = z.cpu()
        del rae; torch.cuda.empty_cache()

    # ---------------- (b),(c) decoder dependence on zigzag bins (DINOv2-B)
    bins = np.array_split(np.arange(1, 256), a.nbins)
    cutoffs = [8, 16, 32, 64, 96, 128, 160, 192, 224, 255]
    decs = [('pretrained', None), ('FT base (L1+LPIPS)', f'{a.ckpt}/base.pt'), ('FT + scale-equiv.', f'{a.ckpt}/seq.pt')]
    dep, lp = {}, {}
    z_all = lat['dinov2']
    for name, ck in decs:
        rae = load_rae('dinov2', ck)
        db, dl = [[] for _ in bins], [[] for _ in cutoffs]
        for s in range(0, len(imgs), 50):
            x = imgs[s:s + 50].to(dev); z = z_all[s:s + 50].to(dev)
            c0, _ = coarse_detail_rmse(rae.decode(z), x)
            cz = dct2(z.float())
            for i, b in enumerate(bins):
                m = torch.ones(16, 16, device=dev)
                for j in b:
                    m[zz[j]] = 0
                c, _ = coarse_detail_rmse(rae.decode(idct2(cz * m)), x)
                db[i].append((c - c0).cpu())
            for i, k in enumerate(cutoffs):
                m = torch.zeros(16, 16, device=dev)
                for j in range(k):
                    m[zz[j]] = 1
                c, _ = coarse_detail_rmse(rae.decode(idct2(cz * m)), x)
                dl[i].append((c - c0).cpu())
        dep[name] = np.stack([torch.cat(v).numpy() for v in db], 1)  # (N, nbins)
        lp[name] = np.stack([torch.cat(v).numpy() for v in dl], 1)
        del rae; torch.cuda.empty_cache()
    np.savez(f'{a.out}/zigzag_data.npz', bins_center=[b.mean() for b in bins], cutoffs=cutoffs,
             **{f'prof_{k}': v for k, v in prof.items()}, **{f'dep_{k}': v for k, v in dep.items()},
             **{f'lp_{k}': v for k, v in lp.items()})

    # ---------------- plot
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axs[0]
    idx = np.arange(1, 256)
    for (name, p), col in zip(prof.items(), [INK] + C):
        mu = p.mean(0)[1:]
        ls = '--' if name.startswith('RGB') else '-'
        ax.plot(idx, mu, ls, color=col, lw=1.6, label=name)
        ax.text(257, mu[-1], name.split(' ')[0], color=INK, fontsize=8, va='center')
    ax.set_yscale('log'); ax.set_xlim(0, 285)
    ax.set_xlabel('zigzag frequency index (16×16 DCT, DC excluded)')
    ax.set_ylabel('normalized amplitude |D| / RMS$_{non-DC}$')
    ax.set_title('(a) Latent frequency profile vs RGB', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=8.5, loc='lower left'); style(ax)

    centers = np.array([b.mean() for b in bins])
    S = {'dep': {}, 'lowpass': {}}
    for ax, D, xs, title, xl in [
            (axs[1], dep, centers, '(b) DINOv2-B decoder: zero one zigzag bin (16 coeffs)', 'zigzag index (bin center)'),
            (axs[2], lp, np.array(cutoffs), '(c) DINOv2-B decoder: keep zigzag index < k', 'low-pass cutoff k')]:
        for (name, _), col, ls in zip(decs, [GRAY, C[0], C[1]], ['--', '-', '-']):
            cis = [bootstrap_ci(D[name][:, i]) for i in range(len(xs))]
            mu = np.array([c[0] for c in cis])
            ax.plot(xs, mu, ls, color=col, lw=2, marker='o', ms=4.5, label=name)
            ax.fill_between(xs, [c[1] for c in cis], [c[2] for c in cis], color=col, alpha=0.15, lw=0)
            S['dep' if D is dep else 'lowpass'][name] = cis
        ax.set_xlabel(xl); ax.set_ylabel('Δ coarse RMSE vs clean (0-255)')
        ax.set_title(title, fontsize=10, loc='left'); ax.legend(frameon=False, fontsize=8.5); style(ax)
    axs[2].set_yscale('log')
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_zigzag.png', dpi=160); plt.close(fig)

    # paired differences seq - base
    b, s_ = dep['FT base (L1+LPIPS)'], dep['FT + scale-equiv.']
    S['paired_dep'] = [bootstrap_ci(s_[:, i] - b[:, i]) for i in range(len(bins))]
    b, s_ = lp['FT base (L1+LPIPS)'], lp['FT + scale-equiv.']
    S['paired_lowpass'] = [bootstrap_ci(s_[:, i] - b[:, i]) for i in range(len(cutoffs))]
    S['bins'] = [[int(x[0]), int(x[-1])] for x in bins]; S['cutoffs'] = cutoffs
    S['high_low_ratio'] = {k: float(v.mean(0)[192:].mean() / v.mean(0)[1:64].mean()) for k, v in prof.items()}
    json.dump(S, open(f'{a.out}/zigzag_summary.json', 'w'), indent=1)
    print('amp ratio (idx>=192)/(idx 1-63):', {k: round(v, 3) for k, v in S['high_low_ratio'].items()})
    for i, (bb, ci) in enumerate(zip(S['bins'], S['paired_dep'])):
        print(f'bin {bb}: base {dep["FT base (L1+LPIPS)"][:, i].mean():.3f} seq {dep["FT + scale-equiv."][:, i].mean():.3f}'
              f'  diff {ci[0]:+.3f} [{ci[1]:+.3f},{ci[2]:+.3f}]')
    for k, ci in zip(cutoffs, S['paired_lowpass']):
        print(f'lowpass k={k}: diff {ci[0]:+.3f} [{ci[1]:+.3f},{ci[2]:+.3f}]')


if __name__ == '__main__':
    main()
