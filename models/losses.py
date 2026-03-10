"""
Loss functions for photo enhancement training:
- L1 Loss (pixel)
- Perceptual Loss (VGG features)
- GAN Loss (adversarial)
- Frequency Loss (FFT sharpness)
- Color Loss (histogram matching)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG19 features.
    Encourages realistic textures, not just pixel accuracy.
    """
    def __init__(self, feature_layers=(2, 7, 16, 25, 34), use_input_norm=True):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        features = vgg.features

        self.slices = nn.ModuleList()
        prev = 0
        for layer in feature_layers:
            self.slices.append(nn.Sequential(*list(features.children())[prev:layer]))
            prev = layer

        for param in self.parameters():
            param.requires_grad = False

        self.use_input_norm = use_input_norm
        if use_input_norm:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer('mean', mean)
            self.register_buffer('std', std)

        # Weights per feature layer (later = more semantic)
        self.weights = [0.1, 0.1, 1.0, 1.0, 1.0]

    def forward(self, pred, target):
        if self.use_input_norm:
            pred   = (pred   - self.mean) / self.std
            target = (target - self.mean) / self.std

        loss = 0.0
        x, y = pred, target
        for i, slice_net in enumerate(self.slices):
            x = slice_net(x)
            y = slice_net(y)
            loss += self.weights[i] * F.l1_loss(x, y.detach())
        return loss


class GANLoss(nn.Module):
    """
    GAN loss supporting vanilla, LSGAN, and relativistic HGAN variants.
    """
    def __init__(self, gan_type='vanilla', real_label=1.0, fake_label=0.0):
        super().__init__()
        self.gan_type = gan_type
        self.register_buffer('real_label', torch.tensor(real_label))
        self.register_buffer('fake_label', torch.tensor(fake_label))

        if gan_type == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_type == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_type in ['wgan', 'wgan_softplus']:
            self.loss = None  # handled manually

    def get_target(self, pred, target_is_real):
        label = self.real_label if target_is_real else self.fake_label
        return label.expand_as(pred)

    def forward(self, pred, target_is_real):
        if self.gan_type in ['vanilla', 'lsgan']:
            target = self.get_target(pred, target_is_real)
            return self.loss(pred, target)
        elif self.gan_type == 'wgan':
            return -pred.mean() if target_is_real else pred.mean()
        elif self.gan_type == 'wgan_softplus':
            return F.softplus(-pred).mean() if target_is_real else F.softplus(pred).mean()


class FrequencyLoss(nn.Module):
    """
    FFT-based frequency loss.
    Penalizes missing high-frequency details (sharpness, edges).
    """
    def __init__(self, loss_weight=0.1):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        pred_fft   = torch.fft.fft2(pred,   norm='ortho')
        target_fft = torch.fft.fft2(target, norm='ortho')
        pred_mag   = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)
        return self.loss_weight * F.l1_loss(pred_mag, target_mag)


class ColorConsistencyLoss(nn.Module):
    """
    Ensures color histograms match between prediction and target.
    Prevents color shifts / over-saturation.
    """
    def __init__(self, loss_weight=0.05):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        # Mean and std of each channel
        pred_mean   = pred.mean(dim=[2, 3])
        target_mean = target.mean(dim=[2, 3])
        pred_std    = pred.std(dim=[2, 3])
        target_std  = target.std(dim=[2, 3])
        mean_loss = F.l1_loss(pred_mean, target_mean)
        std_loss  = F.l1_loss(pred_std, target_std)
        return self.loss_weight * (mean_loss + std_loss)


class CombinedLoss(nn.Module):
    """
    Combined loss for training the generator.
    Pixel + Perceptual + Frequency + Color + Adversarial
    """
    def __init__(self, cfg):
        super().__init__()
        self.pixel_loss   = nn.L1Loss()
        self.percep_loss  = VGGPerceptualLoss()
        self.freq_loss    = FrequencyLoss(loss_weight=cfg.get('freq_weight', 0.05))
        self.color_loss   = ColorConsistencyLoss(loss_weight=cfg.get('color_weight', 0.05))
        self.gan_loss     = GANLoss(gan_type=cfg.get('gan_type', 'vanilla'))

        self.pixel_w  = cfg.get('pixel_weight',  1.0)
        self.percep_w = cfg.get('percep_weight', 1.0)
        self.gan_w    = cfg.get('gan_weight',    0.1)

    def forward(self, pred, target, d_fake_pred=None):
        l_pixel  = self.pixel_w  * self.pixel_loss(pred, target)
        l_percep = self.percep_w * self.percep_loss(pred, target)
        l_freq   = self.freq_loss(pred, target)
        l_color  = self.color_loss(pred, target)

        total = l_pixel + l_percep + l_freq + l_color

        l_gan = torch.tensor(0.0, device=pred.device)
        if d_fake_pred is not None:
            l_gan = self.gan_w * self.gan_loss(d_fake_pred, True)
            total = total + l_gan

        return total, {
            'pixel':    l_pixel.item(),
            'percep':   l_percep.item(),
            'freq':     l_freq.item(),
            'color':    l_color.item(),
            'gan':      l_gan.item() if isinstance(l_gan, torch.Tensor) else l_gan,
        }
