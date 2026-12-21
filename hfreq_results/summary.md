## (a) Latent energy fraction by band (normalized latent, non-DC; mean [95% CI], N=200)

| encoder | low | mid | high |
|---|---|---|---|
| DINOv2-B | 0.719 [0.712, 0.727] | 0.160 [0.156, 0.163] | 0.121 [0.117, 0.125] |
| MAE-B | 0.646 [0.639, 0.653] | 0.204 [0.200, 0.207] | 0.151 [0.147, 0.154] |
| SigLIP2-B | 0.504 [0.498, 0.510] | 0.264 [0.261, 0.267] | 0.232 [0.228, 0.236] |

## Pretrained RAEs: clean reconstruction and band removal (alpha=1), RMSE in 0-255 units

| encoder | PSNR | LPIPS | coarse RMSE | detail RMSE | Δcoarse low / mid / high | Δdetail low / mid / high |
|---|---|---|---|---|---|---|
| DINOv2-B | 18.82 | 0.255 | 23.15 | 16.87 | +33.14 / +5.08 / +3.53 | +0.07 / +0.38 / +0.10 |
| MAE-B | 28.16 | 0.111 | 5.26 | 8.70 | +44.30 / +11.13 / +8.36 | +2.84 / +1.83 / +1.74 |
| SigLIP2-B | 19.06 | 0.253 | 22.97 | 16.09 | +26.75 / +7.47 / +4.89 | +0.94 / +0.74 / +0.46 |

Spearman(Δcoarse when high removed, image detail energy) DINOv2-B: 0.17

Spearman(Δcoarse when high removed, image detail energy) MAE-B: 0.41

Spearman(Δcoarse when high removed, image detail energy) SigLIP2-B: 0.28

## (b) DINOv2-B: decoder variants

| decoder | PSNR | LPIPS | coarse RMSE | detail RMSE | Δcoarse α=0.25 | 0.5 | 0.75 | 1.0 | Δdetail α=1.0 |
|---|---|---|---|---|---|---|---|---|---|
| pretrained | 18.82 [18.46,19.18] | 0.255 [0.248,0.262] | 23.15 | 16.87 | +0.16 [0.09,0.23] | +0.74 [0.60,0.88] | +1.84 [1.64,2.05] | +3.53 [3.23,3.86] | +0.10 [0.00,0.20] |
| FT base (L1+LPIPS) | 19.88 [19.55,20.22] | 0.238 [0.231,0.245] | 21.18 | 13.94 | +0.19 [0.14,0.25] | +0.74 [0.62,0.86] | +1.72 [1.54,1.91] | +3.21 [2.93,3.49] | +0.11 [0.06,0.15] |
| FT + scale-equiv. | 19.84 [19.51,20.18] | 0.240 [0.233,0.247] | 21.31 | 13.96 | +0.22 [0.17,0.26] | +0.68 [0.59,0.78] | +1.43 [1.29,1.57] | +2.59 [2.38,2.81] | +0.13 [0.09,0.18] |

### Paired difference (scale-equiv − base), per-image bootstrap 95% CI

| quantity | mean | 95% CI |
|---|---|---|
| Δcoarse RMSE @ α=0.25 | +0.025 | [-0.013, +0.065] |
| Δcoarse RMSE @ α=0.5 | -0.060 | [-0.139, +0.023] |
| Δcoarse RMSE @ α=0.75 | -0.295 | [-0.410, -0.174] |
| Δcoarse RMSE @ α=1.0 | -0.614 | [-0.759, -0.470] |
| Δdetail RMSE @ α=0.25 | +0.020 | [+0.015, +0.026] |
| Δdetail RMSE @ α=0.5 | +0.030 | [+0.018, +0.041] |
| Δdetail RMSE @ α=0.75 | +0.030 | [+0.013, +0.046] |
| Δdetail RMSE @ α=1.0 | +0.028 | [+0.008, +0.048] |
| psnr (clean) | -0.040 | [-0.071, -0.008] |
| lpips (clean) | +0.002 | [+0.002, +0.002] |
| coarse_clean (clean) | +0.127 | [+0.023, +0.229] |
| detail_clean (clean) | +0.022 | [+0.010, +0.035] |
