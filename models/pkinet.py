"""
PKINet-augmented encoder neck components.

Includes Poly Kernel Inception (PKI) module, Context Anchor Attention (CAA),
Coordinate Attention (CoorATT), and PKI Block.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PKIModule(nn.Module):
    """Poly Kernel Inception module with multi-scale depthwise convolutions.

    Uses DWConv with kernel sizes {5, 7, 9, 11} plus identity shortcut
    to capture patterns at multiple spatial extents.
    """

    def __init__(self, channels, kernel_sizes=(5, 7, 9, 11)):
        super().__init__()
        self.branches = nn.ModuleList()
        for k in kernel_sizes:
            branch = nn.Sequential(
                nn.Conv2d(channels, channels, k, padding=k // 2,
                          groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.Conv2d(channels, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            )
            self.branches.append(branch)

        # Fusion: concatenate all branches + identity, then 1x1 conv
        num_branches = len(kernel_sizes) + 1  # +1 for identity
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * num_branches, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        outs = [branch(x) for branch in self.branches]
        outs.append(x)  # Identity shortcut
        return self.fuse(torch.cat(outs, dim=1))


class CAAModule(nn.Module):
    """Context Anchor Attention with horizontal and vertical strip pooling.

    Captures elongated contextual patterns suited for ship targets.
    """

    def __init__(self, channels, strip_kernel=11):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_in = nn.Conv2d(channels, channels, 1, bias=False)

        # Horizontal and vertical strip depthwise convolutions
        self.dwconv_h = nn.Conv2d(
            channels, channels, kernel_size=(1, strip_kernel),
            padding=(0, strip_kernel // 2), groups=channels, bias=False
        )
        self.dwconv_v = nn.Conv2d(
            channels, channels, kernel_size=(strip_kernel, 1),
            padding=(strip_kernel // 2, 0), groups=channels, bias=False
        )

        self.conv_out = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            attended: (B, C, H, W)
        """
        # Global context
        pooled = self.avg_pool(x)           # (B, C, 1, 1)
        pooled = self.conv_in(pooled)       # (B, C, 1, 1)

        # Expand and apply strip convolutions
        pooled = pooled.expand_as(x)
        h_ctx = self.dwconv_h(pooled)
        v_ctx = self.dwconv_v(h_ctx)
        attn = torch.sigmoid(self.conv_out(v_ctx))

        return x * attn


class CoordinateAttention(nn.Module):
    """Coordinate Attention encoding channel relationships along
    horizontal and vertical spatial directions.
    """

    def __init__(self, channels, reduction=32):
        super().__init__()
        mid = max(channels // reduction, 8)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv_reduce = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(mid, channels, 1, bias=False)
        self.conv_w = nn.Conv2d(mid, channels, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape

        # Encode along H and W
        x_h = self.pool_h(x)                         # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)    # (B, C, W, 1)

        # Concatenate along spatial dim
        cat = torch.cat([x_h, x_w], dim=2)           # (B, C, H+W, 1)
        cat = self.conv_reduce(cat)                   # (B, mid, H+W, 1)

        # Split back
        a_h, a_w = torch.split(cat, [H, W], dim=2)
        a_w = a_w.permute(0, 1, 3, 2)                # (B, mid, 1, W)

        a_h = torch.sigmoid(self.conv_h(a_h))        # (B, C, H, 1)
        a_w = torch.sigmoid(self.conv_w(a_w))        # (B, C, 1, W)

        return x * a_h * a_w


class PKIBlock(nn.Module):
    """PKI Block: PKI Module + CAA Module with residual connections."""

    def __init__(self, channels, kernel_sizes=(5, 7, 9, 11)):
        super().__init__()
        self.pki = PKIModule(channels, kernel_sizes)
        self.caa = CAAModule(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        pki_out = self.pki(x)
        caa_out = self.caa(pki_out)
        return x + self.gamma * caa_out


class AIFI(nn.Module):
    """Attention-based Intrascale Feature Interaction.

    Multi-head self-attention on the highest-level features (P5).
    """

    def __init__(self, d_model, nhead=8, num_layers=1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.0, activation='gelu', batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape
        tokens = x.flatten(2).permute(0, 2, 1)  # (B, H*W, C)

        # Positional encoding (sinusoidal)
        pos = self._build_2d_sincos_pos(H, W, C, x.device)
        tokens = tokens + pos

        out = self.encoder(tokens)
        out = out.permute(0, 2, 1).reshape(B, C, H, W)
        return out + x  # Residual

    @staticmethod
    def _build_2d_sincos_pos(h, w, d_model, device):
        """Generate 2D sinusoidal positional encoding."""
        pe = torch.zeros(h * w, d_model, device=device)
        pos_h = torch.arange(h, device=device).unsqueeze(1).float()
        pos_w = torch.arange(w, device=device).unsqueeze(1).float()

        dim_half = d_model // 4
        div_term = torch.exp(
            torch.arange(0, dim_half, device=device).float()
            * -(torch.log(torch.tensor(10000.0)) / dim_half)
        )

        pe_h = torch.zeros(h, d_model // 2, device=device)
        pe_h[:, 0::2] = torch.sin(pos_h * div_term)
        pe_h[:, 1::2] = torch.cos(pos_h * div_term)

        pe_w = torch.zeros(w, d_model // 2, device=device)
        pe_w[:, 0::2] = torch.sin(pos_w * div_term)
        pe_w[:, 1::2] = torch.cos(pos_w * div_term)

        pe_h = pe_h.unsqueeze(1).expand(-1, w, -1).reshape(h * w, d_model // 2)
        pe_w = pe_w.unsqueeze(0).expand(h, -1, -1).reshape(h * w, d_model // 2)
        pe = torch.cat([pe_h, pe_w], dim=-1)

        return pe.unsqueeze(0)  # (1, H*W, D)
