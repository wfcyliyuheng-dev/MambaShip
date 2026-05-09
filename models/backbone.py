"""
Convolutional backbone for MambaShip.

Produces multi-scale feature maps {P3, P4, P5} at strides {8, 16, 32}.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d + BatchNorm + SiLU."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ConvBackbone(nn.Module):
    """Lightweight convolutional backbone.

    Stages:
        Stem:  in_ch -> 64, stride 2
        Stage1: 64 -> 128, stride 2  (output: stride 4)
        Stage2: 128 -> 256, stride 2 (output: P3, stride 8)
        Stage3: 256 -> 512, stride 2 (output: P4, stride 16)
        Stage4: 512 -> 1024, stride 2 (output: P5, stride 32)
    """

    def __init__(self, in_channels=3, channels=(64, 128, 256, 512, 1024)):
        super().__init__()
        c0, c1, c2, c3, c4 = channels

        self.stem = nn.Sequential(
            ConvBlock(in_channels, c0, 3, 2, 1),
            ConvBlock(c0, c0, 3, 1, 1),
        )

        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            ConvBlock(c0, c1, 3, 1, 1),
            ConvBlock(c1, c1, 3, 1, 1),
        )

        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            ConvBlock(c1, c2, 3, 1, 1),
            ConvBlock(c2, c2, 3, 1, 1),
        )

        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            ConvBlock(c2, c3, 3, 1, 1),
            ConvBlock(c3, c3, 3, 1, 1),
        )

        self.stage4 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            ConvBlock(c3, c4, 3, 1, 1),
            ConvBlock(c4, c4, 3, 1, 1),
        )

        self.out_channels = [c2, c3, c4]  # P3, P4, P5

    def forward(self, x):
        """
        Args:
            x: (B, in_ch, H, W) input image
        Returns:
            [P3, P4, P5]: multi-scale features at strides 8, 16, 32
        """
        x = self.stem(x)     # stride 2
        x = self.stage1(x)   # stride 4
        p3 = self.stage2(x)  # stride 8
        p4 = self.stage3(p3)  # stride 16
        p5 = self.stage4(p4)  # stride 32
        return [p3, p4, p5]
