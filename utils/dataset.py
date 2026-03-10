"""
Dataset loader for paired Low-Res / High-Res image super-resolution training.

Expected folder structure (matches your archive):
  dataset/
    train/
      high_res/   (ground truth HR images)
      low_res/    (degraded LR images)
    val/
      high_res/
      low_res/
    Raw Data/
      high_res/
      low_res/
"""

import os
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTENSIONS


class PairedDataset(Dataset):
    """
    Paired LR/HR dataset with augmentations.
    Both images must have matching filenames inside low_res/ and high_res/.
    """

    def __init__(self, root: str, split: str = 'train',
                 hr_size: int = 256, scale: int = 4,
                 augment: bool = True):
        self.root    = Path(root)
        self.split   = split
        self.hr_size = hr_size
        self.lr_size = hr_size // scale
        self.scale   = scale
        self.augment = augment and (split == 'train')

        # Try split folder first, fall back to root directly
        split_dir = self.root / split
        if split_dir.exists():
            self.hr_dir = split_dir / 'high_res'
            self.lr_dir = split_dir / 'low_res'
        else:
            self.hr_dir = self.root / 'high_res'
            self.lr_dir = self.root / 'low_res'

        assert self.hr_dir.exists(), f"HR dir not found: {self.hr_dir}"
        assert self.lr_dir.exists(), f"LR dir not found: {self.lr_dir}"

        # Collect matched pairs
        hr_files = sorted([f for f in self.hr_dir.iterdir() if is_image(f)])
        self.pairs = []
        for hr_path in hr_files:
            lr_path = self.lr_dir / hr_path.name
            if lr_path.exists():
                self.pairs.append((lr_path, hr_path))

        if not self.pairs:
            # If names don't match, pair by index order
            lr_files = sorted([f for f in self.lr_dir.iterdir() if is_image(f)])
            n = min(len(hr_files), len(lr_files))
            self.pairs = list(zip(lr_files[:n], hr_files[:n]))

        assert len(self.pairs) > 0, f"No image pairs found in {split_dir}"
        print(f"[{split}] Found {len(self.pairs)} image pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        lr_path, hr_path = self.pairs[idx]

        lr_img = Image.open(lr_path).convert('RGB')
        hr_img = Image.open(hr_path).convert('RGB')

        # ── Augmentations (train only) ──────────────────────────────────────
        if self.augment:
            # Random crop
            lr_img, hr_img = self._random_crop(lr_img, hr_img)
            # Random horizontal flip
            if random.random() > 0.5:
                lr_img = lr_img.transpose(Image.FLIP_LEFT_RIGHT)
                hr_img = hr_img.transpose(Image.FLIP_LEFT_RIGHT)
            # Random vertical flip
            if random.random() > 0.5:
                lr_img = lr_img.transpose(Image.FLIP_TOP_BOTTOM)
                hr_img = hr_img.transpose(Image.FLIP_TOP_BOTTOM)
            # Random rotation (90-degree)
            if random.random() > 0.5:
                k = random.choice([1, 2, 3])
                lr_img = lr_img.rotate(90 * k)
                hr_img = hr_img.rotate(90 * k)
        else:
            lr_img = lr_img.resize((self.lr_size, self.lr_size), Image.BICUBIC)
            hr_img = hr_img.resize((self.hr_size, self.hr_size), Image.BICUBIC)

        lr_tensor = transforms.ToTensor()(lr_img)
        hr_tensor = transforms.ToTensor()(hr_img)

        return {'lr': lr_tensor, 'hr': hr_tensor,
                'lr_path': str(lr_path), 'hr_path': str(hr_path)}

    def _random_crop(self, lr_img, hr_img):
        """Crop matching regions from both LR and HR images."""
        lr_img = lr_img.resize((self.lr_size, self.lr_size), Image.BICUBIC)
        hr_img = hr_img.resize((self.hr_size, self.hr_size), Image.BICUBIC)
        # Aligned crop from same relative position
        lx = random.randint(0, max(0, self.lr_size - self.lr_size))
        ly = random.randint(0, max(0, self.lr_size - self.lr_size))
        hx = lx * self.scale
        hy = ly * self.scale
        lr_img = lr_img.crop((lx, ly, lx + self.lr_size, ly + self.lr_size))
        hr_img = hr_img.crop((hx, hy, hx + self.hr_size, hy + self.hr_size))
        return lr_img, hr_img


def build_dataloaders(dataset_root: str, hr_size: int = 256, scale: int = 4,
                      batch_size: int = 8, num_workers: int = 4):
    """Build train/val dataloaders."""
    train_ds = PairedDataset(dataset_root, split='train', hr_size=hr_size,
                             scale=scale, augment=True)
    val_ds   = PairedDataset(dataset_root, split='val',   hr_size=hr_size,
                             scale=scale, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, val_loader
