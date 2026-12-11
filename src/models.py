"""Segmentation models.

BaselineCNN
    A plain encoder-decoder fully convolutional network, trained from scratch.
    The encoder halves the resolution four times (double 3x3 conv + max-pool);
    the decoder upsamples back with transposed convolutions. It has **no skip
    connections**, so every bit of spatial detail must go through the 1/16
    resolution bottleneck. That is the main weakness U-Net addresses.

UNetResNet
    U-Net whose encoder is an ImageNet-pretrained ResNet-18 (or 34). Encoder
    features at strides 2, 4, 8, 16 and 32 are passed through **skip
    connections** to a decoder that upsamples x2 at each step, concatenates
    the matching encoder feature map and refines with two 3x3 convs. The
    residual encoder gives deeper, pretrained features; the skips restore
    fine boundaries.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm


def conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(conv_bn_relu(cin, cout), conv_bn_relu(cout, cout))


# --------------------------------------------------------------------------- #
# Baseline: encoder-decoder FCN without skip connections
# --------------------------------------------------------------------------- #
class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int = 3, widths=(32, 64, 128, 256)):
        super().__init__()
        enc, cin = [], 3
        for w in widths:                                    # H -> H/16
            enc.append(nn.Sequential(double_conv(cin, w), nn.MaxPool2d(2)))
            cin = w
        self.encoder = nn.Sequential(*enc)
        self.bottleneck = double_conv(cin, cin * 2)          # 512 ch at H/16
        cin = cin * 2
        dec = []
        for w in reversed(widths):                           # H/16 -> H
            dec.append(nn.Sequential(nn.ConvTranspose2d(cin, w, 2, stride=2),
                                     nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                                     conv_bn_relu(w, w)))
            cin = w
        self.decoder = nn.Sequential(*dec)
        self.head = nn.Conv2d(cin, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.decoder(self.bottleneck(self.encoder(x))))


# --------------------------------------------------------------------------- #
# Improved: U-Net with a ResNet encoder
# --------------------------------------------------------------------------- #
class DecoderBlock(nn.Module):
    """Upsample x2 -> concatenate skip -> two 3x3 conv-BN-ReLU."""

    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = double_conv(cin + cskip, cout)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetResNet(nn.Module):
    def __init__(self, num_classes: int = 3, backbone: str = "resnet18",
                 pretrained: bool = True, decoder_widths=(256, 128, 64, 64, 32)):
        super().__init__()
        weights = {"resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1,
                   "resnet34": tvm.ResNet34_Weights.IMAGENET1K_V1}[backbone] if pretrained else None
        r = getattr(tvm, backbone)(weights=weights)
        # Encoder stages and their output strides / channels (ResNet-18/34):
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)        # /2,  64
        self.pool = r.maxpool                                     # /4
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4
        # enc1 /4 64, enc2 /8 128, enc3 /16 256, enc4 /32 512
        d = decoder_widths
        self.dec4 = DecoderBlock(512, 256, d[0])   # /32 -> /16
        self.dec3 = DecoderBlock(d[0], 128, d[1])  # /16 -> /8
        self.dec2 = DecoderBlock(d[1], 64, d[2])   # /8  -> /4
        self.dec1 = DecoderBlock(d[2], 64, d[3])   # /4  -> /2  (skip = stem)
        self.dec0 = DecoderBlock(d[3], 0, d[4])    # /2  -> /1  (no skip)
        self.head = nn.Conv2d(d[4], num_classes, 1)

    def encoder_parameters(self):
        for m in (self.stem, self.enc1, self.enc2, self.enc3, self.enc4):
            yield from m.parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        e1 = self.enc1(self.pool(s0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        x = self.dec4(e4, e3)
        x = self.dec3(x, e2)
        x = self.dec2(x, e1)
        x = self.dec1(x, s0)
        x = self.dec0(x)
        return self.head(x)


def build_model(model_cfg: dict, num_classes: int = 3) -> nn.Module:
    name = model_cfg["name"]
    if name == "baseline_cnn":
        return BaselineCNN(num_classes, tuple(model_cfg.get("widths", (32, 64, 128, 256))))
    if name == "unet_resnet":
        return UNetResNet(num_classes, model_cfg.get("backbone", "resnet18"),
                          model_cfg.get("pretrained", True))
    raise ValueError(f"Unknown model '{name}'")
