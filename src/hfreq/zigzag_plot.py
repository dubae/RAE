"""Re-plot fig_zigzag.png from zigzag_data.npz (no recompute)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import bootstrap_ci
from zigzag import style, C, GRAY, INK
R = '/mnt/nvme/duhoekim/rae/results/report'
d = np.load(f'{R}/zigzag_data.npz')
centers, cutoffs = d['bins_center'], d['cutoffs']
names = ['pretrained', 'FT base (L1+LPIPS)', 'FT + scale-equiv.']
cols, lss = [GRAY, C[0], C[1]], ['--', '-', '-']
fig, axs = plt.subplots(1, 4, figsize=(20, 4.4))
# (a)
ax = axs[0]; idx = np.arange(1, 256)
ends = {}
for name, col in zip(['RGB (16×16)', 'DINOv2-B', 'MAE-B', 'SigLIP2-B'], [INK] + C):
    mu = d[f'prof_{name}'].mean(0)[1:]
    ax.plot(idx, mu, '--' if name.startswith('RGB') else '-', color=col, lw=1.6, label=name)
    ends[name] = mu[-20:].mean()
ypos = {'SigLIP2-B': ends['SigLIP2-B'], 'MAE-B': ends['MAE-B'] * 1.12, 'DINOv2-B': ends['DINOv2-B'] * 0.88, 'RGB (16×16)': ends['RGB (16×16)']}
for n, y in ypos.items():
    ax.text(258, y, n.split(' ')[0], color=INK, fontsize=8, va='center')
ax.set_yscale('log'); ax.set_xlim(0, 290)
ax.set_xlabel('zigzag frequency index (16×16 DCT, DC excluded)'); ax.set_ylabel('normalized amplitude |D| / RMS(non-DC)')
ax.set_title('(a) Latent frequency profile vs RGB', fontsize=10, loc='left'); ax.legend(frameon=False, fontsize=8.5, loc='lower left'); style(ax)
# (b),(c)
for ax, key, xs, title, xl in [(axs[1], 'dep', centers, '(b) zero one zigzag bin (16 coeffs) → decode', 'zigzag index (bin center)'),
                               (axs[2], 'lp', cutoffs[:-1], '(c) keep zigzag index < k → decode', 'low-pass cutoff k')]:
    for n, col, ls in zip(names, cols, lss):
        D = d[f'{key}_{n}'][:, :len(xs)]
        cis = [bootstrap_ci(D[:, i]) for i in range(len(xs))]
        ax.plot(xs, [c[0] for c in cis], ls, color=col, lw=2, marker='o', ms=4.5, label=n)
        ax.fill_between(xs, [c[1] for c in cis], [c[2] for c in cis], color=col, alpha=0.15, lw=0)
    ax.set_yscale('log'); ax.set_xlabel(xl); ax.set_ylabel('Δ coarse RMSE vs clean (0-255)')
    ax.set_title(title + '  [DINOv2-B]', fontsize=10, loc='left'); ax.legend(frameon=False, fontsize=8.5); style(ax)
# (d) relative change seq vs base per bin
ax = axs[3]
b, s = d['dep_FT base (L1+LPIPS)'], d['dep_FT + scale-equiv.']
rs = np.random.RandomState(0); idxs = rs.randint(0, len(b), (5000, len(b)))
rel = 100 * (s[idxs].mean(1) / b[idxs].mean(1) - 1)  # (boot, bins)
mu = 100 * (s.mean(0) / b.mean(0) - 1); lo, hi = np.percentile(rel, 2.5, 0), np.percentile(rel, 97.5, 0)
w = (centers[1] - centers[0]) * 0.8
ax.bar(centers, mu, w, color=C[1], yerr=[mu - lo, hi - mu], ecolor='#333333', capsize=2)
ax.axhline(0, color='#888888', lw=0.8)
ax.set_xlabel('zigzag index (bin center)'); ax.set_ylabel('scale-equiv. vs base  (% change in Δ RMSE)')
ax.set_title('(d) dependence change per bin (negative = less dependent)', fontsize=10, loc='left'); style(ax)
fig.tight_layout(); fig.savefig(f'{R}/fig_zigzag.png', dpi=160)
print(np.round(mu, 1)); print(np.round(lo, 1)); print(np.round(hi, 1))
