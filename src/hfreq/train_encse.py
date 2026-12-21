"""Encoder-side scale equivariance for the DINOv2-B RAE (latent space itself changes).

Two arms fine-tuned in lock-step from the same pretrained RAE (encoder + decoder trainable),
identical minibatches / encoder-noise draws / number of updates:
  ft   : L1 + LPIPS (256^2)                              + w_pres * ||z - z_frozen||^2
  ftse : ft + alpha * (L1 + LPIPS)(128^2) on decode(up(avgpool(z)))   [Skorokhodov et al. 2025, SE]
z is the normalized latent (official stats). The preservation term keeps the latent close to the
frozen DINOv2 representation (same for both arms) so it stays a *representation* autoencoder.

Outputs <out>/<arm>/encoder (HF save_pretrained), <out>/<arm>/decoder.pt
"""
import argparse
import copy
import math
import os
import threading
import queue
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import attenuate, band_masks, coarse_detail_rmse, down2, load_images, load_rae, psnr
from train_scaleeq import use_sdpa, scale_eq_latent, recon_loss


class Arm(nn.Module):
    def __init__(self, rae):
        super().__init__()
        self.enc = copy.deepcopy(rae.encoder)   # Dinov2withNorm
        self.dec = copy.deepcopy(rae.decoder)


def encode(rae, enc, x, noise_tau=0.0):
    """Differentiable version of RAE.encode with a given encoder module."""
    x = F.interpolate(x, size=(rae.encoder_input_size,) * 2, mode='bicubic', align_corners=False)
    x = (x - rae.encoder_mean.to(x.device)) / rae.encoder_std.to(x.device)
    z = enc(x)
    if noise_tau > 0:
        z = z + noise_tau * torch.rand(z.shape[0], 1, 1, device=z.device) * torch.randn_like(z)
    b, n, c = z.shape
    h = int(math.sqrt(n))
    z = z.transpose(1, 2).reshape(b, c, h, h)
    return z / torch.sqrt(rae.latent_var.to(z.device) + rae.eps)  # official DINOv2 stats: mean None


def decode(rae, dec, z):
    z = z * torch.sqrt(rae.latent_var.to(z.device) + rae.eps)
    b, c, h, w = z.shape
    out = dec(z.reshape(b, c, h * w).transpose(1, 2), drop_cls_token=False).logits
    x = dec.unpatchify(out)
    return x * rae.encoder_std.to(x.device) + rae.encoder_mean.to(x.device)


@torch.no_grad()
def monitor(rae, arm, imgs, masks):
    arm.eval()
    cs, ch, ps, hf = [], [], [], []
    for s in range(0, len(imgs), 50):
        x = imgs[s:s + 50].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = encode(rae, arm.enc, x).float()
            rec = decode(rae, arm.dec, z).float()
            rec_h = decode(rae, arm.dec, attenuate(z, masks[2], 1.0)).float()
        c, _ = coarse_detail_rmse(rec, x); c2, _ = coarse_detail_rmse(rec_h, x)
        cs.append(c); ch.append(c2); ps.append(psnr(rec, x))
        from common import band_energy
        E = band_energy(z, masks); hf.append(E[:, 2] / E.sum(1))
    arm.train()
    c, c2 = torch.cat(cs), torch.cat(ch)
    return {'psnr': torch.cat(ps).mean().item(), 'coarse_rmse': c.mean().item(),
            'dcoarse_nohigh': (c2 - c).mean().item(), 'high_energy_frac': torch.cat(hf).mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_npy', default='/mnt/nvme/duhoekim/rae/data/proc/train.npy')
    ap.add_argument('--monitor_npy', default='/mnt/nvme/duhoekim/rae/data/proc/monitor100.npy')
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr_dec', type=float, default=5e-5)
    ap.add_argument('--lr_enc', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--w_pres', type=float, default=1.0)
    ap.add_argument('--noise_tau', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log_every', type=int, default=50)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--wandb', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    rae = load_rae('dinov2')
    use_sdpa(rae.decoder)
    rae.encoder.encoder.config._attn_implementation = 'sdpa'
    from disc.lpips import LPIPS
    lpips = LPIPS().cuda().eval()
    arms = {k: Arm(rae).cuda().train().requires_grad_(True) for k in ['ft', 'ftse']}
    frozen = rae.encoder.eval().requires_grad_(False)
    opts = {k: torch.optim.AdamW([{'params': m.enc.parameters(), 'lr': a.lr_enc},
                                  {'params': m.dec.parameters(), 'lr': a.lr_dec}], betas=(0.9, 0.95), weight_decay=0.0)
            for k, m in arms.items()}
    base_lr = [a.lr_enc, a.lr_dec]
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))

    data = np.load(a.train_npy, mmap_mode='r'); N = len(data)
    mon = load_images(a.monitor_npy); masks = band_masks(16, 3)
    rng = np.random.RandomState(a.seed)
    q = queue.Queue(maxsize=6)

    def loader():
        perm, pi = rng.permutation(N), 0
        while True:
            if pi + a.bs > N:
                perm, pi = rng.permutation(N), 0
            idx = np.sort(perm[pi:pi + a.bs]); pi += a.bs
            q.put((torch.from_numpy(data[idx]).pin_memory(), torch.from_numpy(rng.rand(a.bs) < 0.5)))
    threading.Thread(target=loader, daemon=True).start()

    wb = None
    if a.wandb:
        import wandb
        wb = wandb.init(entity='duhoe', project='rae', name=a.wandb, config=vars(a))

    def log(d, step):
        print(step, {k: round(v, 5) for k, v in d.items()}, flush=True)
        if wb: wb.log(d, step=step)

    log({f'{k}/{m}': v for k in arms for m, v in monitor(rae, arms[k], mon, masks).items()}, 0)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, flip = q.get()
        x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = torch.where(flip.cuda()[:, None, None, None], x.flip(-1), x)
        x_half = down2(x)
        # shared noise draw for both arms
        g = torch.Generator(device='cuda').manual_seed(a.seed * 100003 + step)
        sig = a.noise_tau * torch.rand(x.shape[0], 1, 1, 1, device='cuda', generator=g)
        eps = torch.randn(x.shape[0], 768, 16, 16, device='cuda', generator=g)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            z0 = encode(rae, frozen, x).float()
        sc = sched(step - 1)
        met = {}
        for k, arm in arms.items():
            for gi, grp in enumerate(opts[k].param_groups):
                grp['lr'] = base_lr[gi] * sc
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = encode(rae, arm.enc, x).float()
                pres = (z - z0).pow(2).mean()
                # noise augmentation in raw space == sig * eps / sqrt(var) in normalized space
                zn = z + sig * eps / torch.sqrt(rae.latent_var.cuda() + rae.eps)
                rec = decode(rae, arm.dec, zn).float()
                l1, lp = recon_loss(rec, x, lpips)
                loss = l1 + lp + a.w_pres * pres
                if k == 'ftse':
                    rec_s = down2(decode(rae, arm.dec, scale_eq_latent(zn)).float())
                    l1s, lps = recon_loss(rec_s, x_half, lpips)
                    loss = loss + a.alpha * (l1s + lps)
                    met[f'{k}/se'] = (l1s + lps).item()
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0)
            opts[k].step()
            met.update({f'{k}/l1': l1.item(), f'{k}/lpips': lp.item(), f'{k}/pres': pres.item(),
                        f'{k}/loss': loss.item(), f'{k}/grad_norm': gn.item()})
        if step % a.log_every == 0:
            met['img_per_s'] = a.log_every * a.bs / (time.time() - t0); t0 = time.time()
            log(met, step)
        if step % a.eval_every == 0 or step == a.steps:
            log({f'{k}/{m}': v for k in arms for m, v in monitor(rae, arms[k], mon, masks).items()}, step)
    for k, arm in arms.items():
        os.makedirs(f'{a.out}/{k}', exist_ok=True)
        arm.enc.encoder.save_pretrained(f'{a.out}/{k}/encoder')
        torch.save(arm.dec.state_dict(), f'{a.out}/{k}/decoder.pt')
    print('saved', a.out)
    if wb: wb.finish()


if __name__ == '__main__':
    main()
