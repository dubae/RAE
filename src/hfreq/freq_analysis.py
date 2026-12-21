"""Latent DCT band-energy analysis + band-attenuation sweep for pretrained / fine-tuned RAEs.

Outputs <out>/<tag>.npz with per-image arrays and <out>/<tag>.json with summaries.
"""
import argparse
import json
import os

import numpy as np
import torch
from torchvision.utils import save_image

from common import (attenuate, band_energy, band_masks, bootstrap_ci, coarse_detail_rmse,
                    detail, load_images, load_rae, psnr)

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BANDS = ['low', 'mid', 'high']


@torch.no_grad()
def run(model, args, decoder_ckpt=None, tag=None, encoder_dir=None, stat_path=None):
    tag = tag or model
    dev = 'cuda'
    rae = load_rae(model, decoder_ckpt, encoder_dir=encoder_dir, stat_path=stat_path)
    from disc.lpips import LPIPS
    lpips = LPIPS().to(dev).eval()
    imgs = load_images(args.eval_npy)
    masks = band_masks(16, 3)
    N = len(imgs)
    E_norm, E_raw = [], []
    res = {f'{m}_{b}_{a}': [] for m in ['coarse', 'detail'] for b in BANDS for a in ALPHAS[1:]}
    res.update(coarse_clean=[], detail_clean=[])
    ps, lp, img_detail = [], [], []
    for s in range(0, N, args.bs):
        x = imgs[s:s + args.bs].to(dev)
        z = rae.encode(x)
        E_norm.append(band_energy(z, masks).cpu())
        z_raw = z * torch.sqrt(rae.latent_var.to(dev) + rae.eps) + (rae.latent_mean.to(dev) if rae.latent_mean is not None else 0)
        E_raw.append(band_energy(z_raw, masks).cpu())
        img_detail.append(detail(x).pow(2).flatten(1).mean(1).sqrt().cpu() * 255)
        rec = rae.decode(z)
        c, d = coarse_detail_rmse(rec, x)
        res['coarse_clean'].append(c.cpu()); res['detail_clean'].append(d.cpu())
        ps.append(psnr(rec, x).cpu())
        lp.append(lpips(x * 2 - 1, rec.clamp(0, 1) * 2 - 1, reduction='none').flatten().cpu())
        if s == 0:
            save_image(torch.cat([x[:8], rec[:8].clamp(0, 1)]), f'{args.out}/{tag}_rec.png', nrow=8)
        for bi, b in enumerate(BANDS):
            for a in ALPHAS[1:]:
                rec = rae.decode(attenuate(z, masks[bi], a))
                c, d = coarse_detail_rmse(rec, x)
                res[f'coarse_{b}_{a}'].append(c.cpu()); res[f'detail_{b}_{a}'].append(d.cpu())
                if s == 0 and a == 1.0:
                    save_image(rec[:8].clamp(0, 1), f'{args.out}/{tag}_rec_no{b}.png', nrow=8)
    out = {k: torch.cat(v).numpy() for k, v in res.items()}
    out['E_norm'] = torch.cat(E_norm).numpy(); out['E_raw'] = torch.cat(E_raw).numpy()
    out['psnr'] = torch.cat(ps).numpy(); out['lpips'] = torch.cat(lp).numpy()
    out['img_detail_rms'] = torch.cat(img_detail).numpy()
    np.savez(f'{args.out}/{tag}.npz', **out)

    summ = {'model': model, 'decoder_ckpt': decoder_ckpt, 'N': N}
    for sp in ['norm', 'raw']:
        E = out[f'E_{sp}']; frac = E / E.sum(1, keepdims=True)
        summ[f'energy_frac_{sp}'] = {b: bootstrap_ci(frac[:, i]) for i, b in enumerate(BANDS)}
    summ['psnr'] = bootstrap_ci(out['psnr']); summ['lpips'] = bootstrap_ci(out['lpips'])
    for m in ['coarse', 'detail']:
        base = out[f'{m}_clean']
        summ[f'{m}_rmse_clean'] = bootstrap_ci(base)
        for b in BANDS:
            for a in ALPHAS[1:]:
                summ[f'd{m}_{b}_{a}'] = bootstrap_ci(out[f'{m}_{b}_{a}'] - base)
    json.dump(summ, open(f'{args.out}/{tag}.json', 'w'), indent=1)
    print(tag, 'PSNR %.2f LPIPS %.4f' % (summ['psnr'][0], summ['lpips'][0]))
    print('  energy frac (norm) ', {b: round(v[0], 4) for b, v in summ['energy_frac_norm'].items()})
    print('  energy frac (raw)  ', {b: round(v[0], 4) for b, v in summ['energy_frac_raw'].items()})
    for m in ['coarse', 'detail']:
        print(f'  {m} clean %.3f' % summ[f'{m}_rmse_clean'][0],
              ' '.join(f'{b}@{a}:+{summ[f"d{m}_{b}_{a}"][0]:.3f}' for b in BANDS for a in [0.5, 1.0]))
    del rae
    torch.cuda.empty_cache()
    return summ


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['dinov2', 'mae', 'siglip2'])
    ap.add_argument('--decoder_ckpt', default=None)
    ap.add_argument('--encoder_dir', default=None)
    ap.add_argument('--stat_path', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--eval_npy', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=50)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    for m in args.models:
        run(m, args, args.decoder_ckpt, args.tag, args.encoder_dir, args.stat_path)
