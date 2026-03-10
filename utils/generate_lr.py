"""
Generate LR (low-resolution) images from HR images.
Use this if your dataset only has HR images and you need to create matching LR pairs.

Usage:
    python utils/generate_lr.py --input dataset/Raw\ Data/high_res/ --scale 4
    python utils/generate_lr.py --input dataset/train/high_res/ --output dataset/train/low_res/
"""

import argparse
from pathlib import Path
from PIL import Image
import random

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

DEGRADATIONS = [
    'bicubic',
    'bilinear',
    'nearest',
    'bicubic+noise',
    'bicubic+jpeg',
    'bicubic+noise+jpeg',
]


def degrade_image(img: Image.Image, scale: int, mode: str = 'bicubic') -> Image.Image:
    """Apply realistic degradation to simulate real-world low-quality photos."""
    w, h = img.size
    lw, lh = w // scale, h // scale

    if mode == 'bicubic':
        return img.resize((lw, lh), Image.BICUBIC)

    elif mode == 'bilinear':
        return img.resize((lw, lh), Image.BILINEAR)

    elif mode == 'nearest':
        return img.resize((lw, lh), Image.NEAREST)

    elif mode == 'bicubic+noise':
        import numpy as np
        lr = img.resize((lw, lh), Image.BICUBIC)
        arr = np.array(lr, dtype=np.float32)
        noise = np.random.normal(0, random.uniform(1, 10), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    elif mode == 'bicubic+jpeg':
        import io
        lr = img.resize((lw, lh), Image.BICUBIC)
        buf = io.BytesIO()
        quality = random.randint(40, 90)
        lr.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        return Image.open(buf).copy()

    elif mode == 'bicubic+noise+jpeg':
        import numpy as np
        import io
        lr = img.resize((lw, lh), Image.BICUBIC)
        arr = np.array(lr, dtype=np.float32)
        noise = np.random.normal(0, random.uniform(1, 8), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        lr = Image.fromarray(arr)
        buf = io.BytesIO()
        lr.save(buf, format='JPEG', quality=random.randint(50, 85))
        buf.seek(0)
        return Image.open(buf).copy()

    return img.resize((lw, lh), Image.BICUBIC)


def generate_lr(input_dir: str, output_dir: str, scale: int = 4,
                mode: str = 'bicubic', random_degrade: bool = False):
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    images = sorted([f for f in input_path.iterdir()
                     if f.suffix.lower() in IMG_EXTENSIONS])

    print(f"\nGenerating LR images ({scale}x downscale)...")
    print(f"  Mode: {'random' if random_degrade else mode}")
    print(f"  Input:  {input_path} ({len(images)} images)")
    print(f"  Output: {output_path}\n")

    for i, img_path in enumerate(images, 1):
        img = Image.open(img_path).convert('RGB')
        degrade_mode = random.choice(DEGRADATIONS) if random_degrade else mode
        lr = degrade_image(img, scale, mode=degrade_mode)
        out = output_path / img_path.name
        lr.save(str(out))
        if i % 50 == 0 or i == len(images):
            print(f"  [{i}/{len(images)}] {img_path.name} → {lr.size}")

    print(f"\n✓ Done! {len(images)} LR images saved to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',   required=True, help='HR image directory')
    parser.add_argument('--output',  default=None,  help='LR output directory (default: sibling low_res/)')
    parser.add_argument('--scale',   type=int, default=4, choices=[2, 4])
    parser.add_argument('--mode',    default='bicubic', choices=DEGRADATIONS)
    parser.add_argument('--random',  action='store_true',
                        help='Randomly vary degradation per image (more robust training)')
    args = parser.parse_args()

    if args.output is None:
        out_dir = Path(args.input).parent / 'low_res'
    else:
        out_dir = args.output

    generate_lr(args.input, str(out_dir), args.scale, args.mode, args.random)
