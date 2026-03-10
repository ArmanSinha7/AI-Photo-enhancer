"""
Inference script - enhance any photo with the trained model.

Usage:
    # Enhance a single image
    python inference/enhance.py --input photo.jpg --output enhanced.png

    # Enhance all images in a folder
    python inference/enhance.py --input ./my_photos/ --output ./enhanced/

    # Choose scale (must match training)
    python inference/enhance.py --input photo.jpg --scale 4

    # Use CPU if no GPU
    python inference/enhance.py --input photo.jpg --device cpu
"""

import os
import sys
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.rrdb_net import RRDBNet


IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def load_model(checkpoint_path: str, device: torch.device,
               nf: int = 64, nb: int = 23, gc: int = 32, scale: int = 4):
    """Load trained generator model."""
    G = RRDBNet(nf=nf, nb=nb, gc=gc, scale=scale).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Handle both raw state dict and full checkpoint
    if 'G_state' in ckpt:
        G.load_state_dict(ckpt['G_state'])
        print(f"  ✓ Model loaded from epoch {ckpt.get('epoch', '?')} "
              f"(best PSNR: {ckpt.get('best_psnr', 0):.2f} dB)")
    else:
        G.load_state_dict(ckpt)
        print(f"  ✓ Model loaded from {checkpoint_path}")

    G.eval()
    return G


def enhance_image(G: torch.nn.Module, img: Image.Image,
                  device: torch.device, tile_size: int = 512,
                  tile_pad: int = 32) -> Image.Image:
    """
    Enhance a PIL image using tiled inference.
    Tiling prevents OOM errors on large images.
    """
    to_tensor = transforms.ToTensor()
    lr = to_tensor(img).unsqueeze(0).to(device)

    _, _, H, W = lr.shape
    scale = G.scale

    if H <= tile_size and W <= tile_size:
        # Small image: process in one shot
        with torch.no_grad():
            sr = G(lr).clamp(0, 1)
    else:
        # Large image: tile processing
        sr = tiled_inference(G, lr, tile_size, tile_pad, scale, device)

    sr = sr.squeeze(0).cpu().clamp(0, 1)
    return transforms.ToPILImage()(sr)


def tiled_inference(G, lr, tile_size, tile_pad, scale, device):
    """Process image in overlapping tiles to handle large resolutions."""
    B, C, H, W = lr.shape
    sr = torch.zeros(B, C, H * scale, W * scale, device=device)

    tiles_x = (W + tile_size - 1) // tile_size
    tiles_y = (H + tile_size - 1) // tile_size

    for iy in range(tiles_y):
        for ix in range(tiles_x):
            # Padded tile coordinates in LR space
            lx1 = max(0, ix * tile_size - tile_pad)
            ly1 = max(0, iy * tile_size - tile_pad)
            lx2 = min(W, (ix + 1) * tile_size + tile_pad)
            ly2 = min(H, (iy + 1) * tile_size + tile_pad)

            tile_lr = lr[:, :, ly1:ly2, lx1:lx2]
            with torch.no_grad():
                tile_sr = G(tile_lr).clamp(0, 1)

            # Unpad output tile
            ox1 = (ix * tile_size - lx1) * scale
            oy1 = (iy * tile_size - ly1) * scale
            ox2 = ox1 + tile_size * scale
            oy2 = oy1 + tile_size * scale
            sx1 = ix * tile_size * scale
            sy1 = iy * tile_size * scale
            sx2 = min(W * scale, (ix + 1) * tile_size * scale)
            sy2 = min(H * scale, (iy + 1) * tile_size * scale)

            sr[:, :, sy1:sy2, sx1:sx2] = tile_sr[:, :, oy1:oy1+(sy2-sy1), ox1:ox1+(sx2-sx1)]

    return sr


def enhance_folder(G, input_dir: str, output_dir: str, device, tile_size: int = 512):
    """Enhance all images in a directory."""
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    images = [f for f in input_path.iterdir()
              if f.suffix.lower() in IMG_EXTENSIONS]

    print(f"\n  Found {len(images)} images in {input_path}")
    for i, img_path in enumerate(sorted(images), 1):
        t0 = time.time()
        img = Image.open(img_path).convert('RGB')
        w, h = img.size
        enhanced = enhance_image(G, img, device, tile_size)
        out_path = output_path / f"{img_path.stem}_enhanced.png"
        enhanced.save(out_path, 'PNG')
        elapsed = time.time() - t0
        print(f"  [{i:03d}/{len(images)}] {img_path.name} "
              f"({w}x{h} → {w*G.scale}x{h*G.scale}) in {elapsed:.2f}s → {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description='AI Photo Enhancer - Inference')
    parser.add_argument('--input',      required=True, help='Input image or folder')
    parser.add_argument('--output',     default='enhanced', help='Output path or folder')
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pth')
    parser.add_argument('--scale',      type=int, default=4, choices=[2, 4])
    parser.add_argument('--tile_size',  type=int, default=512,
                        help='Tile size for large image processing (reduce if OOM)')
    parser.add_argument('--nf',         type=int, default=64)
    parser.add_argument('--nb',         type=int, default=23)
    parser.add_argument('--device',     default='auto',
                        help='auto | cpu | cuda | cuda:0')
    args = parser.parse_args()

    # ── Device ────────────────────────────────────────────────────────────
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"\n🔮 AI Photo Enhancer")
    print(f"   Device: {device} | Scale: {args.scale}x")

    # ── Model ─────────────────────────────────────────────────────────────
    G = load_model(args.checkpoint, device,
                   nf=args.nf, nb=args.nb, scale=args.scale)

    # ── Enhance ───────────────────────────────────────────────────────────
    input_path = Path(args.input)
    if input_path.is_dir():
        enhance_folder(G, str(input_path), args.output, device, args.tile_size)
    elif input_path.is_file():
        t0 = time.time()
        img = Image.open(input_path).convert('RGB')
        w, h = img.size
        enhanced = enhance_image(G, img, device, args.tile_size)
        out_path = Path(args.output)
        if out_path.suffix == '':
            out_path = out_path / f"{input_path.stem}_enhanced.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        enhanced.save(str(out_path), 'PNG')
        elapsed = time.time() - t0
        print(f"\n  ✓ Enhanced {input_path.name}")
        print(f"    Size: {w}x{h} → {w*args.scale}x{h*args.scale}")
        print(f"    Time: {elapsed:.2f}s")
        print(f"    Saved: {out_path}")
    else:
        print(f"  ✗ Input not found: {args.input}")


if __name__ == '__main__':
    main()
