"""
Main training script for the Photo Enhancer.

Usage:
    python training/train.py --config configs/train.yaml
    python training/train.py --config configs/train.yaml --resume checkpoints/latest.pth
"""

import os
import sys
import argparse
import yaml
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torchvision.utils import save_image

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.rrdb_net import RRDBNet, UNetDiscriminator
from models.losses import CombinedLoss, GANLoss
from utils.dataset import build_dataloaders
from utils.metrics import MetricsTracker


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def setup_dirs(cfg: dict):
    for key in ['checkpoints', 'samples', 'logs']:
        Path(cfg['output'][key]).mkdir(parents=True, exist_ok=True)


def build_optimizers(G, D, cfg):
    tc = cfg['training']
    opt_G = optim.Adam(G.parameters(), lr=tc['lr_g'],
                       betas=(tc['beta1'], tc['beta2']))
    opt_D = optim.Adam(D.parameters(), lr=tc['lr_d'],
                       betas=(tc['beta1'], tc['beta2']))
    sched_G = optim.lr_scheduler.StepLR(opt_G, step_size=tc['lr_decay_step'],
                                         gamma=tc['lr_decay_gamma'])
    sched_D = optim.lr_scheduler.StepLR(opt_D, step_size=tc['lr_decay_step'],
                                         gamma=tc['lr_decay_gamma'])
    return opt_G, opt_D, sched_G, sched_D


def save_checkpoint(path, epoch, G, D, opt_G, opt_D, best_psnr):
    torch.save({
        'epoch':     epoch,
        'G_state':   G.state_dict(),
        'D_state':   D.state_dict(),
        'opt_G':     opt_G.state_dict(),
        'opt_D':     opt_D.state_dict(),
        'best_psnr': best_psnr,
    }, path)
    print(f"  ✓ Saved checkpoint → {path}")


def load_checkpoint(path, G, D, opt_G, opt_D, device):
    ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt['G_state'])
    D.load_state_dict(ckpt['D_state'])
    opt_G.load_state_dict(ckpt['opt_G'])
    opt_D.load_state_dict(ckpt['opt_D'])
    print(f"  ✓ Resumed from epoch {ckpt['epoch']} (best PSNR: {ckpt['best_psnr']:.2f})")
    return ckpt['epoch'], ckpt['best_psnr']


@torch.no_grad()
def validate(G, val_loader, device, epoch, samples_dir):
    G.eval()
    tracker = MetricsTracker()
    for i, batch in enumerate(val_loader):
        lr = batch['lr'].to(device)
        hr = batch['hr'].to(device)
        sr = G(lr).clamp(0, 1)
        tracker.update(sr.cpu(), hr.cpu())

        # Save comparison grids for first 4 batches
        if i < 4:
            comparison = torch.cat([
                torch.nn.functional.interpolate(lr, scale_factor=2, mode='bicubic'),
                sr,
                hr
            ], dim=3)  # concat horizontally: bicubic | SR | HR
            save_image(comparison, f"{samples_dir}/epoch{epoch:04d}_sample{i:02d}.png")

    metrics = tracker.summary()
    G.train()
    return metrics


def train(cfg: dict, resume_path: str = None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  🚀 Photo Enhancer Training")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────
    dc = cfg['dataset']
    train_loader, val_loader = build_dataloaders(
        dataset_root = dc['root'],
        hr_size      = dc['hr_size'],
        scale        = dc['scale'],
        batch_size   = dc['batch_size'],
        num_workers  = dc['num_workers'],
    )

    # ── Models ────────────────────────────────────────────────────────────
    mc = cfg['model']
    G = RRDBNet(nf=mc['nf'], nb=mc['nb'], gc=mc['gc'],
                scale=dc['scale']).to(device)
    D = UNetDiscriminator().to(device)

    print(f"  Generator params:     {sum(p.numel() for p in G.parameters())/1e6:.1f}M")
    print(f"  Discriminator params: {sum(p.numel() for p in D.parameters())/1e6:.1f}M\n")

    # ── Optimizers & Loss ────────────────────────────────────────────────
    opt_G, opt_D, sched_G, sched_D = build_optimizers(G, D, cfg)
    criterion_G = CombinedLoss(cfg['losses']).to(device)
    criterion_D = GANLoss(gan_type=cfg['losses']['gan_type']).to(device)
    scaler = GradScaler()  # mixed precision

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch = 0
    best_psnr   = 0.0
    if resume_path and Path(resume_path).exists():
        start_epoch, best_psnr = load_checkpoint(
            resume_path, G, D, opt_G, opt_D, device)

    setup_dirs(cfg)
    tc = cfg['training']
    pretrain_epochs = tc['pretrain_epochs']
    total_epochs    = tc['epochs']
    samples_dir     = cfg['output']['samples']
    ckpt_dir        = cfg['output']['checkpoints']

    # ── Training Loop ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, total_epochs):
        use_gan  = epoch >= pretrain_epochs
        phase    = "GAN" if use_gan else "Pretrain"
        G.train()
        D.train()

        epoch_start = time.time()
        running_losses = {}

        for it, batch in enumerate(train_loader):
            lr = batch['lr'].to(device, non_blocking=True)
            hr = batch['hr'].to(device, non_blocking=True)

            # ─ Train Discriminator ───────────────────────────────────────
            if use_gan:
                opt_D.zero_grad()
                with autocast():
                    sr = G(lr).detach()
                    d_real = D(hr)
                    d_fake = D(sr)
                    loss_D_real = criterion_D(d_real, True)
                    loss_D_fake = criterion_D(d_fake, False)
                    loss_D = (loss_D_real + loss_D_fake) * 0.5
                scaler.scale(loss_D).backward()
                scaler.step(opt_D)

            # ─ Train Generator ───────────────────────────────────────────
            opt_G.zero_grad()
            with autocast():
                sr = G(lr)
                d_fake_for_G = D(sr) if use_gan else None
                loss_G, loss_dict = criterion_G(sr, hr, d_fake_for_G)

            scaler.scale(loss_G).backward()
            scaler.step(opt_G)
            scaler.update()

            # ─ Logging ───────────────────────────────────────────────────
            for k, v in loss_dict.items():
                running_losses[k] = running_losses.get(k, 0) + v

            if (it + 1) % tc['log_every'] == 0:
                avg = {k: v / tc['log_every'] for k, v in running_losses.items()}
                running_losses = {}
                loss_str = " | ".join(f"{k}: {v:.4f}" for k, v in avg.items())
                print(f"  [{phase}] E{epoch+1:04d} iter {it+1:05d} | {loss_str}")

        sched_G.step()
        sched_D.step()
        elapsed = time.time() - epoch_start

        # ─ Validation ────────────────────────────────────────────────────
        if (epoch + 1) % tc['val_every'] == 0:
            metrics = validate(G, val_loader, device, epoch + 1, samples_dir)
            psnr_val = metrics['psnr']
            ssim_val = metrics['ssim']
            print(f"\n  📊 Validation E{epoch+1} | PSNR: {psnr_val:.2f} dB | "
                  f"SSIM: {ssim_val:.4f} | Time: {elapsed:.1f}s")

            if psnr_val > best_psnr:
                best_psnr = psnr_val
                save_checkpoint(f"{ckpt_dir}/best_model.pth",
                                epoch + 1, G, D, opt_G, opt_D, best_psnr)
                print(f"  🏆 New best PSNR: {best_psnr:.2f} dB")

        # ─ Periodic save ─────────────────────────────────────────────────
        if (epoch + 1) % tc['save_every'] == 0:
            save_checkpoint(f"{ckpt_dir}/epoch_{epoch+1:04d}.pth",
                            epoch + 1, G, D, opt_G, opt_D, best_psnr)
        # Always overwrite latest
        save_checkpoint(f"{ckpt_dir}/latest.pth",
                        epoch + 1, G, D, opt_G, opt_D, best_psnr)

    print(f"\n✅ Training complete! Best PSNR: {best_psnr:.2f} dB")


def main():
    parser = argparse.ArgumentParser(description='Train Photo Enhancer')
    parser.add_argument('--config', default='configs/train.yaml')
    parser.add_argument('--resume', default=None, help='Path to checkpoint')
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, resume_path=args.resume)


if __name__ == '__main__':
    main()
