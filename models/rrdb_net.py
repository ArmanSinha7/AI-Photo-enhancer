"""
RRDB-Net (Residual in Residual Dense Block Network)
Based on ESRGAN / Real-ESRGAN architecture - one of the best SR models ever made.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBlock(nn.Module):
    """Dense connected convolutional block."""
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf,        gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc,   gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2*gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3*gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4*gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], 1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], 1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], 1))
        return x5 * 0.2 + x  # residual scaling


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = DenseBlock(nf, gc)
        self.rdb2 = DenseBlock(nf, gc)
        self.rdb3 = DenseBlock(nf, gc)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """
    Full RRDB Generator Network.
    scale: upscale factor (2 or 4)
    nf: number of feature maps
    nb: number of RRDB blocks (23 = paper default, 6 = fast)
    gc: growth channels in dense block
    """
    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=23, gc=32, scale=4):
        super().__init__()
        self.scale = scale

        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)

        # Upsampling
        upsample_layers = []
        for _ in range(int(scale ** 0.5)):  # 2 upsample layers for 4x, 1 for 2x
            upsample_layers += [
                nn.Conv2d(nf, nf * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*upsample_layers)

        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.upsample(feat)
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


class UNetDiscriminator(nn.Module):
    """
    U-Net based discriminator for Real-ESRGAN.
    Produces per-pixel realness predictions for better texture recovery.
    """
    def __init__(self, num_in_ch=3, num_feat=64, skip_connection=True):
        super().__init__()
        self.skip_connection = skip_connection
        norm = nn.BatchNorm2d

        # Encoder
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.conv1 = nn.Sequential(nn.Conv2d(num_feat,    num_feat*2, 4, 2, 1), norm(num_feat*2),  nn.LeakyReLU(0.2, True))
        self.conv2 = nn.Sequential(nn.Conv2d(num_feat*2,  num_feat*4, 4, 2, 1), norm(num_feat*4),  nn.LeakyReLU(0.2, True))
        self.conv3 = nn.Sequential(nn.Conv2d(num_feat*4,  num_feat*8, 4, 2, 1), norm(num_feat*8),  nn.LeakyReLU(0.2, True))
        self.conv4 = nn.Sequential(nn.Conv2d(num_feat*8,  num_feat*8, 4, 2, 1), norm(num_feat*8),  nn.LeakyReLU(0.2, True))
        self.conv5 = nn.Sequential(nn.Conv2d(num_feat*8,  num_feat*8, 4, 2, 1), norm(num_feat*8),  nn.LeakyReLU(0.2, True))
        self.conv6 = nn.Sequential(nn.Conv2d(num_feat*8,  num_feat*8, 4, 2, 1), norm(num_feat*8),  nn.LeakyReLU(0.2, True))

        # Decoder
        self.deconv1 = nn.Sequential(nn.ConvTranspose2d(num_feat*8, num_feat*8, 4, 2, 1), norm(num_feat*8), nn.LeakyReLU(0.2, True))
        self.deconv2 = nn.Sequential(nn.ConvTranspose2d(num_feat*8*2, num_feat*8, 4, 2, 1), norm(num_feat*8), nn.LeakyReLU(0.2, True))
        self.deconv3 = nn.Sequential(nn.ConvTranspose2d(num_feat*8*2, num_feat*8, 4, 2, 1), norm(num_feat*8), nn.LeakyReLU(0.2, True))
        self.deconv4 = nn.Sequential(nn.ConvTranspose2d(num_feat*8*2, num_feat*4, 4, 2, 1), norm(num_feat*4), nn.LeakyReLU(0.2, True))
        self.deconv5 = nn.Sequential(nn.ConvTranspose2d(num_feat*4*2, num_feat*2, 4, 2, 1), norm(num_feat*2), nn.LeakyReLU(0.2, True))
        self.deconv6 = nn.Sequential(nn.ConvTranspose2d(num_feat*2*2, num_feat,   4, 2, 1), norm(num_feat),   nn.LeakyReLU(0.2, True))
        self.final   = nn.Conv2d(num_feat*2, 1, 3, 1, 1)

    def forward(self, x):
        e0 = self.conv0(x)
        e1 = self.conv1(e0)
        e2 = self.conv2(e1)
        e3 = self.conv3(e2)
        e4 = self.conv4(e3)
        e5 = self.conv5(e4)
        e6 = self.conv6(e5)

        d1 = self.deconv1(e6)
        d2 = self.deconv2(torch.cat([d1, e5], 1))
        d3 = self.deconv3(torch.cat([d2, e4], 1))
        d4 = self.deconv4(torch.cat([d3, e3], 1))
        d5 = self.deconv5(torch.cat([d4, e2], 1))
        d6 = self.deconv6(torch.cat([d5, e1], 1))
        return self.final(torch.cat([d6, e0], 1))
