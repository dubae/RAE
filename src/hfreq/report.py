"""Figures + tables for the RAE high-frequency study.

  fig_a_energy.png     : non-DC latent energy fraction per band (DINOv2-B, MAE-B, SigLIP2-B)
  fig_b_highatt.png    : DINOv2-B coarse RMSE increase vs high-band attenuation (pretrained / FT-base / FT-seq)
  fig_c_bands.png      : per-band removal (alpha=1) -> coarse / detail RMSE increase, per encoder
  summary.md / summary.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import bootstrap_ci

BANDS = ['low', 'mid', 'high']
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
C = ['#257de0', '#f47230', '#00b894']  # validated categorical slots 1-3
GRAY = '#6b6b6b'
ENC = {'dinov2': 'DINOv2-B', 'mae': 'MAE-B', 'siglip2': 'SigLIP2-B'}


def style(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color('#bbbbbb'); ax.spines['bottom'].set_color('#bbbbbb')
    ax.tick_params(colors='#444444', labelsize=9)
    ax.grid(axis='y', color='#eeeeee', lw=0.8); ax.set_axisbelow(True)


def curve(d, metric='coarse', band='high'):
    """Per-image increase over clean for each alpha -> list of (mean, lo, hi), and raw arrays."""
    base = d[f'{metric}_clean']
    arrs = [np.zeros_like(base)] + [d[f'{metric}_{band}_{a}'] - base for a in ALPHAS[1:]]
    return [bootstrap_ci(x) if i else (0.0, 0.0, 0.0) for i, x in enumerate(arrs)], arrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--freq', default='/mnt/nvme/duhoekim/rae/results/freq')
    ap.add_argument('--ft', default='/mnt/nvme/duhoekim/rae/results/ft')
    ap.add_argument('--out', default='/mnt/nvme/duhoekim/rae/results/report')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = {}
    md = []

    # ---------------- (a) band energy
    pre = {m: np.load(f'{a.freq}/{m}.npz') for m in ENC if os.path.exists(f'{a.freq}/{m}.npz')}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.26
    md.append('## (a) Latent energy fraction by band (normalized latent, non-DC; mean [95% CI], N=200)\n')
    md.append('| encoder | low | mid | high |\n|---|---|---|---|')
    S['energy'] = {}
    for i, (m, d) in enumerate(pre.items()):
        E = d['E_norm']; f = E / E.sum(1, keepdims=True)
        cis = [bootstrap_ci(f[:, b]) for b in range(3)]
        S['energy'][m] = cis
        xs = np.arange(3) + (i - 1) * w
        ax.bar(xs, [c[0] for c in cis], w - 0.02, color=C[i], label=ENC[m],
               yerr=[[c[0] - c[1] for c in cis], [c[2] - c[0] for c in cis]], ecolor='#333333', capsize=2)
        for x, c in zip(xs, cis):
            ax.text(x, c[2] + 0.01, f'{c[0]:.2f}', ha='center', va='bottom', fontsize=7.5, color='#333333')
        md.append(f'| {ENC[m]} | ' + ' | '.join(f'{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]' for c in cis) + ' |')
    ax.set_xticks(range(3)); ax.set_xticklabels(['low', 'mid', 'high'])
    ax.set_ylabel('fraction of non-DC energy'); ax.set_ylim(0, 0.85)
    ax.set_title('(a) RAE latent energy by DCT band (16×16, 85 coeffs/band)', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9); style(ax)
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_a_energy.png', dpi=160); plt.close(fig)

    # ---------------- (c) per-band removal, pretrained encoders
    md.append('\n## Pretrained RAEs: clean reconstruction and band removal (alpha=1), RMSE in 0-255 units\n')
    md.append('| encoder | PSNR | LPIPS | coarse RMSE | detail RMSE | Δcoarse low / mid / high | Δdetail low / mid / high |')
    md.append('|---|---|---|---|---|---|---|')
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    S['pretrained'] = {}
    for i, (m, d) in enumerate(pre.items()):
        row = {'psnr': bootstrap_ci(d['psnr']), 'lpips': bootstrap_ci(d['lpips']),
               'coarse': bootstrap_ci(d['coarse_clean']), 'detail': bootstrap_ci(d['detail_clean'])}
        for metric in ['coarse', 'detail']:
            row[f'd{metric}'] = {b: bootstrap_ci(d[f'{metric}_{b}_1.0'] - d[f'{metric}_clean']) for b in BANDS}
        # which images depend on the high band: correlation with image detail energy
        dh = d['coarse_high_1.0'] - d['coarse_clean']
        row['spearman_dcoarse_high_vs_img_detail'] = float(
            np.corrcoef(np.argsort(np.argsort(dh)), np.argsort(np.argsort(d['img_detail_rms'])))[0, 1])
        S['pretrained'][m] = row
        md.append(f"| {ENC[m]} | {row['psnr'][0]:.2f} | {row['lpips'][0]:.3f} | {row['coarse'][0]:.2f} | "
                  f"{row['detail'][0]:.2f} | " + ' / '.join(f"+{row['dcoarse'][b][0]:.2f}" for b in BANDS) + ' | '
                  + ' / '.join(f"{row['ddetail'][b][0]:+.2f}" for b in BANDS) + ' |')
        for j, metric in enumerate(['coarse', 'detail']):
            cis = [row[f'd{metric}'][b] for b in BANDS]
            xs = np.arange(3) + (i - 1) * w
            axs[j].bar(xs, [c[0] for c in cis], w - 0.02, color=C[i], label=ENC[m],
                       yerr=[[c[0] - c[1] for c in cis], [c[2] - c[0] for c in cis]], ecolor='#333333', capsize=2)
    for j, metric in enumerate(['coarse (½-res, anti-aliased)', 'detail (x − up(down(x)))']):
        axs[j].set_xticks(range(3)); axs[j].set_xticklabels([f'remove {b}' for b in BANDS])
        axs[j].set_ylabel('Δ RMSE vs clean (0-255)'); axs[j].set_title(f'{metric}', fontsize=10, loc='left')
        style(axs[j])
    axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle('Band removal (α=1) before decoding — pretrained RAEs', fontsize=10, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_c_bands.png', dpi=160); plt.close(fig)
    for m, row in S['pretrained'].items():
        md.append(f"\nSpearman(Δcoarse when high removed, image detail energy) {ENC[m]}: "
                  f"{row['spearman_dcoarse_high_vs_img_detail']:.2f}")

    # ---------------- (b) DINOv2 high attenuation, pretrained vs FT arms
    arms = [('pretrained', f'{a.freq}/dinov2.npz', GRAY, '--'),
            ('FT base (L1+LPIPS)', f'{a.ft}/base.npz', C[0], '-'),
            ('FT + scale-equiv.', f'{a.ft}/seq.npz', C[1], '-')]
    arms = [x for x in arms if os.path.exists(x[1])]
    if len(arms) > 1:
        D = {n: np.load(p) for n, p, _, _ in arms}
        for metric in ['coarse', 'detail']:
            fig, ax = plt.subplots(figsize=(6.4, 3.8))
            for n, p, col, ls in arms:
                cis, _ = curve(D[n], metric)
                mu = np.array([c[0] for c in cis]); lo = np.array([c[1] for c in cis]); hi = np.array([c[2] for c in cis])
                ax.plot(ALPHAS, mu, ls, color=col, lw=2, marker='o', ms=5, label=n)
                ax.fill_between(ALPHAS, lo, hi, color=col, alpha=0.15, lw=0)
                ax.text(1.02, mu[-1], f'{mu[-1]:+.2f}', color='#333333', fontsize=8, va='center')
            ax.set_xlabel('high-band attenuation α (coeff × (1−α))')
            ax.set_ylabel(f'Δ {metric} RMSE vs α=0 (0-255)')
            ax.set_title(f'(b) DINOv2-B RAE: {metric}-structure error under high-band attenuation',
                         fontsize=10, loc='left')
            ax.set_xlim(-0.03, 1.12); ax.legend(frameon=False, fontsize=9, loc='upper left'); style(ax)
            fig.tight_layout(); fig.savefig(f'{a.out}/fig_b_highatt_{metric}.png', dpi=160); plt.close(fig)

        md.append('\n## (b) DINOv2-B: decoder variants\n')
        md.append('| decoder | PSNR | LPIPS | coarse RMSE | detail RMSE | Δcoarse α=0.25 | 0.5 | 0.75 | 1.0 | Δdetail α=1.0 |')
        md.append('|---|---|---|---|---|---|---|---|---|---|')
        S['ft'] = {}
        for n, *_ in arms:
            d = D[n]; cis, _ = curve(d, 'coarse'); dcis, _ = curve(d, 'detail')
            S['ft'][n] = {'psnr': bootstrap_ci(d['psnr']), 'lpips': bootstrap_ci(d['lpips']),
                          'coarse': bootstrap_ci(d['coarse_clean']), 'detail': bootstrap_ci(d['detail_clean']),
                          'dcoarse': dict(zip(map(str, ALPHAS), cis)), 'ddetail': dict(zip(map(str, ALPHAS), dcis))}
            r = S['ft'][n]
            md.append(f"| {n} | {r['psnr'][0]:.2f} [{r['psnr'][1]:.2f},{r['psnr'][2]:.2f}] | "
                      f"{r['lpips'][0]:.3f} [{r['lpips'][1]:.3f},{r['lpips'][2]:.3f}] | {r['coarse'][0]:.2f} | "
                      f"{r['detail'][0]:.2f} | " + ' | '.join(f"+{c[0]:.2f} [{c[1]:.2f},{c[2]:.2f}]" for c in cis[1:])
                      + f" | {dcis[-1][0]:+.2f} [{dcis[-1][1]:.2f},{dcis[-1][2]:.2f}] |")
        if 'FT base (L1+LPIPS)' in D and 'FT + scale-equiv.' in D:
            b, s = D['FT base (L1+LPIPS)'], D['FT + scale-equiv.']
            md.append('\n### Paired difference (scale-equiv − base), per-image bootstrap 95% CI\n')
            md.append('| quantity | mean | 95% CI |\n|---|---|---|')
            S['paired'] = {}
            for metric in ['coarse', 'detail']:
                _, ab = curve(b, metric); _, as_ = curve(s, metric)
                for i, al in enumerate(ALPHAS[1:], 1):
                    ci = bootstrap_ci(as_[i] - ab[i]); S['paired'][f'd{metric}_{al}'] = ci
                    md.append(f'| Δ{metric} RMSE @ α={al} | {ci[0]:+.3f} | [{ci[1]:+.3f}, {ci[2]:+.3f}] |')
            for k in ['psnr', 'lpips', 'coarse_clean', 'detail_clean']:
                ci = bootstrap_ci(s[k] - b[k]); S['paired'][k] = ci
                md.append(f'| {k} (clean) | {ci[0]:+.3f} | [{ci[1]:+.3f}, {ci[2]:+.3f}] |')
    open(f'{a.out}/summary.md', 'w').write('\n'.join(md) + '\n')
    json.dump(S, open(f'{a.out}/summary.json', 'w'), indent=1)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
