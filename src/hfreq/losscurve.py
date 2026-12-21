"""Training curves of the paired decoder fine-tune (base vs scale-equivariance), parsed from the log."""
import argparse
import ast

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

C = {'base': '#257de0', 'seq': '#f47230'}
LBL = {'base': 'FT base (L1+LPIPS)', 'seq': 'FT + scale-equiv.'}


def style(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#bbbbbb')
    ax.tick_params(colors='#444444', labelsize=9)
    ax.grid(axis='y', color='#eeeeee', lw=0.8); ax.set_axisbelow(True)


def smooth(y, w=10):
    k = np.ones(w) / w
    return np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode='edge'), k, mode='valid')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='/mnt/nvme/duhoekim/rae/logs/ft8k.log')
    ap.add_argument('--out', default='/mnt/nvme/duhoekim/rae/results/report/fig_losscurve.png')
    a = ap.parse_args()
    tr, ev = [], []
    for line in open(a.log):
        p = line.split(' ', 1)
        if len(p) == 2 and p[0].isdigit() and p[1].startswith('{'):
            d = ast.literal_eval(p[1].strip()); d['step'] = int(p[0])
            (ev if 'base/coarse_rmse' in d else tr).append(d)
    st = np.array([d['step'] for d in tr]); es = np.array([d['step'] for d in ev])
    g = lambda L, k: np.array([d[k] for d in L])

    fig, axs = plt.subplots(1, 4, figsize=(18, 3.9))
    # (a) full-res reconstruction loss
    ax = axs[0]
    for k in ['base', 'seq']:
        y = g(tr, f'{k}/l1') + g(tr, f'{k}/lpips')
        ax.plot(st, y, color=C[k], alpha=0.18, lw=0.8)
        ax.plot(st, smooth(y), color=C[k], lw=2, label=LBL[k])
    ax.set_title('(a) 256² loss  L1 + LPIPS', fontsize=10, loc='left')
    ax.set_xlabel('fine-tune step'); ax.set_ylabel('loss'); ax.legend(frameon=False, fontsize=8.5); style(ax)
    # (b) scale-equivariance loss
    ax = axs[1]
    y = g(tr, 'seq/l1_half') + g(tr, 'seq/lpips_half')
    ax.plot(st, y, color=C['seq'], alpha=0.18, lw=0.8)
    ax.plot(st, smooth(y), color=C['seq'], lw=2, label=LBL['seq'])
    ax.set_title('(b) scale-equiv. loss  (8×8 latent → 128²)', fontsize=10, loc='left')
    ax.set_xlabel('fine-tune step'); ax.set_ylabel('L1 + LPIPS @128²'); ax.legend(frameon=False, fontsize=8.5); style(ax)
    # (c) robustness metric on held-out monitor set
    ax = axs[2]
    for k in ['base', 'seq']:
        y = g(ev, f'{k}/dcoarse_nohigh')
        ax.plot(es, y, '-o', color=C[k], lw=2, ms=4.5, label=LBL[k])
        ax.text(es[-1] + 120, y[-1], f'{y[-1]:.2f}', fontsize=8, color='#222222', va='center')
    ax.set_title('(c) Δ coarse RMSE when high band removed', fontsize=10, loc='left')
    ax.set_xlabel('fine-tune step'); ax.set_ylabel('Δ RMSE (0-255), lower = robust')
    ax.legend(frameon=False, fontsize=8.5); style(ax)
    # (d) clean PSNR
    ax = axs[3]
    for k in ['base', 'seq']:
        y = g(ev, f'{k}/psnr')
        ax.plot(es, y, '-o', color=C[k], lw=2, ms=4.5, label=LBL[k])
        ax.text(es[-1] + 120, y[-1], f'{y[-1]:.2f}', fontsize=8, color='#222222', va='center')
    ax.set_title('(d) clean 256² PSNR', fontsize=10, loc='left')
    ax.set_xlabel('fine-tune step'); ax.set_ylabel('PSNR (dB)'); ax.legend(frameon=False, fontsize=8.5); style(ax)
    fig.suptitle('DINOv2-B RAE decoder fine-tune, paired (same init / batches / noise).  (c),(d): monitor set, 100 held-out val images',
                 fontsize=9.5, x=0.01, ha='left', color='#444444')
    fig.tight_layout(); fig.savefig(a.out, dpi=160); plt.close(fig)
    print('saved', a.out)
    for k in ['base', 'seq']:
        print(k, 'final 1k-step mean L1+LPIPS', (g(tr, f'{k}/l1') + g(tr, f'{k}/lpips'))[st > 7000].mean())


if __name__ == '__main__':
    main()
