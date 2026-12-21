"""Lock-step fine-tuning of two DINOv2-B RAE decoders from the same pretrained init.

  base : L1 + LPIPS at 256x256
  seq  : base + lam * (L1 + LPIPS) at 128x128 on decode(up(avgpool(z)))   [scale equivariance]

Both arms see identical minibatches, identical encoder-noise draws, and the same number of
updates (one process, shared encoder forward). Encoder frozen. No GAN (identical for both arms).
"""
import argparse
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (attenuate, band_masks, coarse_detail_rmse, down2, load_images, load_rae, psnr)


def use_sdpa(decoder):
    from stage1.decoders.decoder import ViTMAESdpaSelfAttention
    for m in decoder.modules():
        if type(m).__name__ == 'ViTMAESelfAttention':
            m.__class__ = ViTMAESdpaSelfAttention
            m.attention_probs_dropout_prob = 0.0  # config value is 0.0


def scale_eq_latent(z):
    """16x16 -> 8x8 (2x2 average) -> back to 16x16 (bilinear) to match the decoder grid."""
    return F.interpolate(F.avg_pool2d(z, 2), size=z.shape[-2:], mode='bilinear', align_corners=False)


def recon_loss(rec, x, lpips):
    l1 = (rec - x).abs().mean()
    lp = lpips(x * 2 - 1, rec * 2 - 1)
    return l1, lp


@torch.no_grad()
def monitor(rae, dec, imgs, masks):
    rae.decoder = dec
    dec.eval(); rae.eval()  # no encoder noise at eval
    cs, cs_h, ds, ps = [], [], [], []
    for s in range(0, len(imgs), 50):
        x = imgs[s:s + 50].cuda()
        z = rae.encode(x)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            rec = rae.decode(z).float()
            rec_h = rae.decode(attenuate(z, masks[2], 1.0)).float()
        c, d = coarse_detail_rmse(rec, x); ch, _ = coarse_detail_rmse(rec_h, x)
        cs.append(c); cs_h.append(ch); ds.append(d); ps.append(psnr(rec, x))
    c, ch = torch.cat(cs), torch.cat(cs_h)
    out = {'coarse_rmse': c.mean().item(), 'coarse_rmse_nohigh': ch.mean().item(),
           'dcoarse_nohigh': (ch - c).mean().item(), 'detail_rmse': torch.cat(ds).mean().item(),
           'psnr': torch.cat(ps).mean().item()}
    dec.train(); rae.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_npy', required=True)
    ap.add_argument('--monitor_npy', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--lam', type=float, default=0.5)
    ap.add_argument('--noise_tau', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log_every', type=int, default=50)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--wandb', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    rae = load_rae('dinov2')
    rae.noise_tau = a.noise_tau
    from disc.lpips import LPIPS
    lpips = LPIPS().cuda().eval()
    dec0 = rae.decoder
    use_sdpa(dec0)
    decs = {'base': dec0, 'seq': copy.deepcopy(dec0)}
    opts = {}
    for k, d in decs.items():
        d.train().requires_grad_(True)
        opts[k] = torch.optim.AdamW(d.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))

    data = np.load(a.train_npy, mmap_mode='r')
    N = len(data)
    mon = load_images(a.monitor_npy)
    masks = band_masks(16, 3)
    rng = np.random.RandomState(a.seed)
    perm, pi = rng.permutation(N), 0

    wb = None
    if a.wandb:
        import wandb
        wb = wandb.init(entity='duhoe', project='rae', name=a.wandb, config=vars(a))

    def log(d, step):
        print(step, {k: round(v, 4) for k, v in d.items()}, flush=True)
        if wb: wb.log(d, step=step)

    # prefetch with a simple background thread
    import threading, queue
    q = queue.Queue(maxsize=6)

    def loader():
        nonlocal perm, pi
        while True:
            if pi + a.bs > N:
                perm, pi = rng.permutation(N), 0
            idx = np.sort(perm[pi:pi + a.bs]); pi += a.bs
            x = torch.from_numpy(data[idx]).pin_memory()
            flip = torch.from_numpy(rng.rand(a.bs) < 0.5)
            q.put((x, flip))
    threading.Thread(target=loader, daemon=True).start()  # single thread -> deterministic order

    log({f'{k}/{m}': v for k in decs for m, v in monitor(rae, decs[k], mon, masks).items()}, 0)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, flip = q.get()
        x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = torch.where(flip.cuda()[:, None, None, None], x.flip(-1), x)
        rae.train()
        with torch.no_grad():
            z = rae.encode(x)  # includes shared noise augmentation (noise_tau)
        x_half = down2(x)
        lr_scale = sched(step - 1)
        metrics = {}
        for k, dec in decs.items():
            rae.decoder = dec
            for g in opts[k].param_groups:
                g['lr'] = a.lr * lr_scale
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rec = rae.decode(z).float()
                l1, lp = recon_loss(rec, x, lpips)
                loss = l1 + lp
                if k == 'seq':
                    rec_s = down2(rae.decode(scale_eq_latent(z)).float())
                    l1s, lps = recon_loss(rec_s, x_half, lpips)
                    loss = loss + a.lam * (l1s + lps)
                    metrics[f'{k}/l1_half'] = l1s.item(); metrics[f'{k}/lpips_half'] = lps.item()
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opts[k].step()
            metrics.update({f'{k}/l1': l1.item(), f'{k}/lpips': lp.item(), f'{k}/loss': loss.item(),
                            f'{k}/grad_norm': gn.item()})
        if step % a.log_every == 0:
            metrics['lr'] = a.lr * lr_scale
            metrics['img_per_s'] = a.log_every * a.bs / (time.time() - t0); t0 = time.time()
            log(metrics, step)
        if step % a.eval_every == 0 or step == a.steps:
            log({f'{k}/{m}': v for k in decs for m, v in monitor(rae, decs[k], mon, masks).items()}, step)
    for k, d in decs.items():
        torch.save({'decoder': d.state_dict(), 'args': vars(a), 'step': a.steps}, f'{a.out}/{k}.pt')
    print('saved', a.out)
    if wb: wb.finish()


if __name__ == '__main__':
    main()
