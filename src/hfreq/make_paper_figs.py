"""Vector figures for the 4-page paper (NeurIPS text width 5.5in)."""
import json
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import bootstrap_ci

R = '/mnt/nvme/duhoekim/rae'
REP = f'{R}/results/report'
OUT = f'{R}/RAE/paper/figs'
C = ['#257de0', '#f47230', '#00b894']
GRAY = '#6b6b6b'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'legend.fontsize': 6.5,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42})


def style(ax):
    ax.grid(color='#e8e8e8', lw=0.5); ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def prof_plot(ax, prof, names, cols, lss, logy):
    x = np.arange(64); hs = []
    for n, c, ls in zip(names, cols, lss):
        p = prof[n]
        hs += ax.plot(x, p['median'], ls, color=c, lw=1.1, label=n)
        ax.fill_between(x, p['q25'], p['q75'], color=c, alpha=0.13, lw=0)
    if logy:
        ax.set_yscale('log')
    else:
        ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('zigzag frequency index'); ax.set_ylabel('normalized amplitude $|D_{uv}/D_{00}|$')
    ax.set_xlim(-1, 64); style(ax)
    return hs


def plain(ax):
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    f = ScalarFormatter(); f.set_scientific(False)
    ax.yaxis.set_major_formatter(f); ax.yaxis.set_minor_formatter(NullFormatter())


def parse_fid(paths):
    out, step = {}, None
    for p in paths:
        try:
            lines = open(p).read().splitlines()
        except FileNotFoundError:
            continue
        for line in lines:
            m = re.search(r'\[Eval\] Step (\d+) Metrics', line)
            if m:
                step = int(m.group(1))
            m = re.match(r'\s+fid: ([\d.]+)', line)
            if m and step is not None:
                out[step] = float(m.group(1)); step = None
    return sorted(out.items())


def fig1():
    f2 = json.load(open(f'{REP}/fig2_paper.json'))
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.85), gridspec_kw={'width_ratios': [1.15, 1]})
    names = ['RGB', 'RAE DINOv2-B', 'RAE MAE-B', 'RAE SigLIP2-B']
    hs = prof_plot(axs[0], f2, names, ['black'] + C, ['-'] * 4, logy=False)
    axs[0].legend(hs, ['RGB', 'DINOv2-B', 'MAE-B', 'SigLIP2-B'], frameon=False, loc='upper right')
    axs[0].set_title('(a) latent frequency profile', loc='left')
    ax = axs[1]; w = 0.26
    for i, (m, n) in enumerate([('dinov2', 'DINOv2-B'), ('mae', 'MAE-B'), ('siglip2', 'SigLIP2-B')]):
        d = np.load(f'{R}/results/freq/{m}.npz')
        cis = [bootstrap_ci(d[f'coarse_{b}_1.0'] - d['coarse_clean']) for b in ['low', 'mid', 'high']]
        xs = np.arange(3) + (i - 1) * w
        ax.bar(xs, [c[0] for c in cis], w - 0.03, color=C[i], label=n,
               yerr=[[c[0] - c[1] for c in cis], [c[2] - c[0] for c in cis]], ecolor='#333', capsize=1.5,
               error_kw={'lw': 0.6})
    ax.set_yscale('log'); ax.set_ylim(1, 80); plain(ax)
    ax.set_xticks(range(3)); ax.set_xticklabels(['remove low', 'remove mid', 'remove high'])
    ax.set_ylabel(r'$\Delta$ coarse RMSE (0–255)'); ax.legend(frameon=False, loc='upper right')
    ax.set_title('(b) band removal before decoding', loc='left'); style(ax)
    fig.tight_layout(pad=0.3, w_pad=1.0); fig.savefig(f'{OUT}/fig1.pdf'); plt.close(fig)


def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.85))
    # (a) decoder-side SE: high-band attenuation curve
    ax = axs[0]; A = [0.0, 0.25, 0.5, 0.75, 1.0]
    for n, p, c, ls in [('pretrained', f'{R}/results/freq/dinov2.npz', GRAY, '--'),
                        ('Dec-FT', f'{R}/results/ft/base.npz', C[0], '-'),
                        ('Dec-FT+SE', f'{R}/results/ft/seq.npz', C[1], '-')]:
        d = np.load(p); cis = [(0, 0, 0)] + [bootstrap_ci(d[f'coarse_high_{a}'] - d['coarse_clean']) for a in A[1:]]
        ax.plot(A, [c[0] for c in cis], ls, color=c, marker='o', ms=2.5, lw=1.1, label=n)
        ax.fill_between(A, [c[1] for c in cis], [c[2] for c in cis], color=c, alpha=0.15, lw=0)
    ax.set_xlabel(r'high-band attenuation $\alpha$'); ax.set_ylabel(r'$\Delta$ coarse RMSE (0–255)')
    ax.legend(frameon=False, loc='upper left'); ax.set_title('(a) decoder-side SE', loc='left'); style(ax)
    # (b) encoder-side SE spectrum
    f4 = json.load(open(f'{REP}/fig4_paper.json'))
    hs = prof_plot(axs[1], f4, ['RGB', 'RAE DINOv2-B (vanilla)', 'RAE + FT', 'RAE + FT-SE'],
                   ['black', GRAY, C[0], C[1]], ['-', '--', '-', '-'], logy=True)
    axs[1].legend(hs, ['RGB', 'vanilla', 'Enc-FT', 'Enc-FT+SE'], frameon=False, loc='lower left', ncol=2,
                  columnspacing=0.8, handlelength=1.4)
    axs[1].set_title('(b) encoder-side SE: spectrum', loc='left')
    # (c) DiT convergence
    ax = axs[2]
    runs = {'vanilla': ([f'{R}/logs/dit_vanilla.log'], C[0], '--', 'vanilla'),
            'ft': ([f'{R}/logs/dit_ft-p0.log'], GRAY, ':', 'Enc-FT'),
            'ftse': ([f'{R}/logs/dit_ftse-p0.log', f'{R}/logs/dit_ftse-p0_resume.log'], C[1], '-', 'Enc-FT+SE')}
    fids = {}
    for k, (paths, c, ls, n) in runs.items():
        pts = parse_fid(paths); fids[k] = pts
        if pts:
            s, f = zip(*pts)
            ax.plot(np.array(s) / 1000, f, ls, color=c, marker='o', ms=2.5, lw=1.1, label=n)
    ax.set_yscale('log'); ax.set_yticks([20, 40, 80, 160]); plain(ax); ax.set_xlabel('DiT iteration (k)'); ax.set_ylabel('FID-10K')
    ax.set_xticks([5, 10, 15, 20]); ax.legend(frameon=False, loc='upper right')
    ax.set_title('(c) DiT$^{DH}$-S convergence', loc='left'); style(ax)
    fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(f'{OUT}/fig2.pdf'); plt.close(fig)
    json.dump(fids, open(f'{OUT}/fids.json', 'w'), indent=1)
    print(fids)


if __name__ == '__main__':
    import os
    os.makedirs(OUT, exist_ok=True)
    fig1(); fig2()
