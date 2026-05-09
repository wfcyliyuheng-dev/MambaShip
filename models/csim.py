"""
Cross-Spatial Interaction Module (CSIM).

Combines cross spatial attention (dual-pooling + Conv + Sigmoid) with
SS2D four-directional scanning for long-range spatial reasoning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ss2d import SS2D


class CrossSpatialAttention(nn.Module):
    """Spatial attention via channel-wise average and max pooling."""

    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            attended: (B, C, H, W)
        """
        avg_pool = x.mean(dim=1, keepdim=True)   # (B, 1, H, W)
        max_pool = x.max(dim=1, keepdim=True)[0]  # (B, 1, H, W)
        cat = torch.cat([avg_pool, max_pool], dim=1)  # (B, 2, H, W)
        attn = torch.sigmoid(self.conv(cat))  # (B, 1, H, W)
        return x * attn


class CSIM(nn.Module):
    """Cross-Spatial Interaction Module.

    Pipeline:
        Input P -> CrossSpatialAttention -> Concat -> SS2D ->
        Split -> (branch1 * SpatialAttn + P, branch2 * SpatialAttn + P)
    """

    def __init__(self, channels, d_state=16):
        super().__init__()
        self.channels = channels
        self.spatial_attn = CrossSpatialAttention(kernel_size=7)
        self.ss2d = SS2D(channels, d_state=d_state)
        self.spatial_attn_post1 = CrossSpatialAttention(kernel_size=7)
        self.spatial_attn_post2 = CrossSpatialAttention(kernel_size=7)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W) spatially enhanced features
        """
        # Cross spatial attention
        x_att = self.spatial_attn(x)

        # SS2D for global spatial reasoning
        x_ss2d = self.ss2d(x_att)

        # Split into two branches
        x1, x2 = x_ss2d.chunk(2, dim=1)

        # Expand back to full channels via repeat
        x1 = x1.repeat(1, 2, 1, 1)[:, :self.channels]
        x2 = x2.repeat(1, 2, 1, 1)[:, :self.channels]

        # Post spatial attention + residual
        out1 = self.spatial_attn_post1(x1) + x
        out2 = self.spatial_attn_post2(x2) + x

        # Combine branches
        out = (out1 + out2) / 2.0
        return out


class MultiScaleCSIM(nn.Module):
    """Apply CSIM independently to each scale level."""

    def __init__(self, channel_list, d_state=16):
        super().__init__()
        self.csim_modules = nn.ModuleList([
            CSIM(c, d_state=d_state) for c in channel_list
        ])

    def forward(self, features):
        """
        Args:
            features: list of [P3, P4, P5] tensors
        Returns:
            enhanced: list of enhanced tensors
        """
        return [csim(f) for csim, f in zip(self.csim_modules, features)]
