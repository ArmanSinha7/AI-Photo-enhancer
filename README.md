# 🔮 AI Photo Enhancer — Real-ESRGAN Style Super Resolution

> Train your own state-of-the-art photo enhancer using your paired LR/HR dataset.  
> Architecture: **RRDB-Net** (Generator) + **U-Net Discriminator** — same family as Real-ESRGAN.

---

## 📂 Project Structure

```
photo_enhancer/
├── models/
│   ├── rrdb_net.py          # Generator (RRDB) + U-Net Discriminator
│   └── losses.py            # Pixel + Perceptual + GAN + Frequency + Color losses
├── utils/
│   ├── dataset.py           # Paired LR/HR dataloader with augmentations
│   └── metrics.py           # PSNR, SSIM computation
├── training/
│   └── train.py             # Full training loop (pretrain → GAN fine-tune)
├── inference/
│   └── enhance.py           # Enhance any photo with trained model
├── configs/
│   └── train.yaml           # All hyperparameters
└── requirements.txt
```

---

## 🗂️ Dataset Setup

Your extracted archive should look like:

```
dataset/
  train/
    high_res/    ← ground-truth HR images
    low_res/     ← degraded/bicubic-downscaled LR images
  val/
    high_res/
    low_res/
  Raw Data/
    high_res/
    low_res/
```

**Make sure LR and HR image filenames match** (e.g. `img001.png` in both folders).

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For CUDA (GPU training — **highly recommended**):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Configure

Edit `configs/train.yaml`:

```yaml
dataset:
  root: "dataset"      # path to your dataset
  hr_size: 256         # HR patch size
  scale: 4             # upscale factor (2 or 4)
  batch_size: 8        # reduce to 4 if GPU runs out of memory

model:
  nb: 23               # RRDB blocks: 6 = fast training, 23 = best quality
```

### 3. Train

```bash
python training/train.py --config configs/train.yaml
```

Resume from checkpoint:
```bash
python training/train.py --config configs/train.yaml --resume checkpoints/latest.pth
```

### 4. Enhance Photos

```bash
# Single image
python inference/enhance.py --input my_photo.jpg --output enhanced.png

# Entire folder
python inference/enhance.py --input ./my_photos/ --output ./enhanced_photos/
```

---

## 🧠 Architecture Details

### Generator — RRDBNet
- **23 Residual-in-Residual Dense Blocks** (RRDB)
- Each RRDB contains 3 Dense Blocks with 32 growth channels
- Sub-pixel upsampling (PixelShuffle) for sharp upscaling
- ~16M parameters at default settings

### Discriminator — U-Net
- Encoder-decoder architecture with skip connections
- Produces **per-pixel realness scores** instead of one global score
- Results in much better texture and edge recovery vs. PatchGAN

### Loss Functions
| Loss | Weight | Purpose |
|------|--------|---------|
| L1 Pixel | 1.0 | Basic reconstruction fidelity |
| VGG Perceptual | 1.0 | Natural textures, perceptual quality |
| Adversarial GAN | 0.1 | Photo-realistic sharpness |
| FFT Frequency | 0.05 | High-frequency detail recovery |
| Color Histogram | 0.05 | Color accuracy, no color shift |

### Training Schedule
1. **Phase 1 (Pretrain, 50 epochs):** L1 + Perceptual + Frequency + Color only → fast, stable convergence
2. **Phase 2 (GAN, 150 epochs):** Add adversarial loss → sharper textures, more realistic output

---

## 📈 Expected Results

| Metric | Bicubic | After Phase 1 | After Phase 2 (GAN) |
|--------|---------|---------------|---------------------|
| PSNR   | ~26 dB  | ~30-32 dB     | ~28-30 dB (lower but perceptually better) |
| SSIM   | ~0.75   | ~0.85-0.90    | ~0.85-0.88 |

> GAN models trade slight PSNR for dramatically better perceptual quality.  
> The output will look sharper and more photorealistic than pure PSNR-optimized models.

---

## 🎛️ Tips for Best Results

### Getting max quality:
- Use `nb: 23` blocks (takes longer but produces stunning results)
- Train for at least 200 epochs
- Use large `batch_size` (8–16) if your GPU allows
- `hr_size: 256` is standard; try `512` if you have 24GB+ VRAM

### Speed vs quality tradeoffs:
| Setting | Speed | Quality |
|---------|-------|---------|
| `nb: 6`  | Fast  | Good    |
| `nb: 16` | Med   | Great   |
| `nb: 23` | Slow  | Best    |

### If training is unstable:
- Reduce `gan_weight` from 0.1 to 0.05
- Lower learning rates: `lr_g: 1e-4`, `lr_d: 5e-5`
- Extend pretrain phase: `pretrain_epochs: 100`

### For 2x upscaling instead of 4x:
```yaml
dataset:
  scale: 2
```

---

## 🔧 Memory Requirements

| GPU VRAM | batch_size | nb (blocks) | hr_size |
|----------|------------|-------------|---------|
| 6 GB     | 4          | 6           | 128     |
| 8 GB     | 4          | 16          | 192     |
| 12 GB    | 8          | 23          | 256     |
| 24 GB    | 16         | 23          | 512     |

---

## 📊 Monitoring Training

Sample outputs are saved to `samples/` every 5 epochs.  
Each image shows: **[Bicubic upscale | Our SR output | Ground Truth HR]**

Checkpoints saved to `checkpoints/`:
- `best_model.pth` — best validation PSNR
- `latest.pth`     — most recent epoch
- `epoch_XXXX.pth` — periodic saves

---

## 🚀 Advanced: Fine-tune on Your Domain

If you have specific types of photos (faces, landscapes, documents), train on that domain:
1. Collect HR images of your target domain
2. Generate LR versions: `python utils/generate_lr.py --input hr_folder/ --scale 4`
3. Train as normal

---

*Built on ESRGAN / Real-ESRGAN research. Architecture by Wang et al., 2021.*
