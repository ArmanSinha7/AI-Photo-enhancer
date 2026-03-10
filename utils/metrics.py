"""
Image quality metrics:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- LPIPS (Learned Perceptual Image Patch Similarity) - if available
"""

import torch
import torch.nn.functional as F
import numpy as np


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """Compute PSNR between prediction and target (both in [0,1])."""
    mse = F.mse_loss(pred, target, reduction='mean').item()
    if mse == 0:
        return float('inf')
    return 10 * np.log10(max_val ** 2 / mse)


def ssim(pred: torch.Tensor, target: torch.Tensor,
         window_size: int = 11, C1: float = 0.01**2, C2: float = 0.03**2) -> float:
    """
    Compute SSIM between batches of images.
    Inputs: [B, C, H, W] in [0, 1].
    """
    # Average over channels
    pred   = pred.float()
    target = target.float()

    # Gaussian window
    sigma = 1.5
    gauss = torch.Tensor([np.exp(-(x - window_size//2)**2 / (2*sigma**2))
                          for x in range(window_size)])
    gauss /= gauss.sum()
    kernel_1d = gauss.unsqueeze(1)
    kernel_2d = kernel_1d.mm(kernel_1d.t()).unsqueeze(0).unsqueeze(0)  # [1,1,k,k]
    C = pred.shape[1]
    kernel = kernel_2d.expand(C, 1, window_size, window_size).to(pred.device)

    pad = window_size // 2
    mu1 = F.conv2d(pred,   kernel, padding=pad, groups=C)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=C)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2

    sigma1_sq = F.conv2d(pred*pred,     kernel, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target*target, kernel, padding=pad, groups=C) - mu2_sq
    sigma12   = F.conv2d(pred*target,   kernel, padding=pad, groups=C) - mu1_mu2

    ssim_map = ((2*mu1_mu2 + C1) * (2*sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


class MetricsTracker:
    """Track and aggregate metrics during validation."""
    def __init__(self):
        self.reset()

    def reset(self):
        self._psnr = []
        self._ssim = []

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """Update with a batch of predictions."""
        for p, t in zip(pred, target):
            p = p.unsqueeze(0).clamp(0, 1)
            t = t.unsqueeze(0).clamp(0, 1)
            self._psnr.append(psnr(p, t))
            self._ssim.append(ssim(p, t))

    def summary(self) -> dict:
        return {
            'psnr': np.mean(self._psnr) if self._psnr else 0.0,
            'ssim': np.mean(self._ssim) if self._ssim else 0.0,
        }
