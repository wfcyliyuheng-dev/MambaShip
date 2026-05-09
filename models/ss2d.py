"""
2D Selective Scan (SS2D) module.

Implements the S6 selective state space mechanism with four-directional
scanning for global spatial reasoning at linear computational cost.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class S6Block(nn.Module):
    """Selective State Space (S6) block with input-dependent discretization."""

    def __init__(self, d_model, d_state=16, dt_rank=None):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank or max(d_model // 16, 1)

        # Parameters for state space
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)
                      .unsqueeze(0).expand(d_model, -1))
        )
        self.D = nn.Parameter(torch.ones(d_model))

        # Input-dependent projections
        self.dt_proj = nn.Linear(self.dt_rank, d_model, bias=True)
        self.x_proj = nn.Linear(d_model, self.dt_rank + d_state * 2, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, L, D) input sequence
        Returns:
            y: (B, L, D) output sequence
        """
        B, L, D = x.shape
        N = self.d_state

        # Input-dependent parameters
        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*N)
        dt, B_param, C = torch.split(
            x_dbl, [self.dt_rank, N, N], dim=-1
        )

        # Discretize
        dt = F.softplus(self.dt_proj(dt))  # (B, L, D)
        A = -torch.exp(self.A_log.float())  # (D, N)

        # Selective scan (sequential for clarity; can be parallelized)
        A_bar = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, D, N)
        B_bar = dt.unsqueeze(-1) * B_param.unsqueeze(2)  # (B, L, D, N)

        h = torch.zeros(B, D, N, device=x.device, dtype=x.dtype)
        ys = []
        for i in range(L):
            h = A_bar[:, i] * h + B_bar[:, i] * x[:, i].unsqueeze(-1)
            y_i = (h * C[:, i].unsqueeze(1)).sum(dim=-1)  # (B, D)
            ys.append(y_i)

        y = torch.stack(ys, dim=1)  # (B, L, D)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        return y


class SS2D(nn.Module):
    """2D Selective Scan with four-directional scanning.

    Unfolds 2D feature maps into four directional 1D sequences,
    processes each with S6, and merges back.
    """

    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model

        # Linear projections
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.dwconv = nn.Conv2d(
            d_model, d_model, kernel_size=3, padding=1,
            groups=d_model, bias=True
        )

        # Four-directional S6 blocks
        self.s6_blocks = nn.ModuleList([S6Block(d_model, d_state) for _ in range(4)])

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def _scan_directions(self, x):
        """Generate four scanning directions from 2D feature map.

        Args:
            x: (B, H, W, D)
        Returns:
            list of (B, H*W, D) tensors in four scan orders
        """
        B, H, W, D = x.shape

        # Direction 1: top-left to bottom-right (row-major)
        d1 = x.reshape(B, H * W, D)

        # Direction 2: bottom-right to top-left (reverse of d1)
        d2 = d1.flip(dims=[1])

        # Direction 3: top-right to bottom-left (flip W, then row-major)
        d3 = x.flip(dims=[2]).reshape(B, H * W, D)

        # Direction 4: bottom-left to top-right (reverse of d3)
        d4 = d3.flip(dims=[1])

        return [d1, d2, d3, d4]

    def _merge_directions(self, ys, H, W):
        """Merge four directional outputs back to 2D.

        Args:
            ys: list of (B, H*W, D) outputs
            H, W: spatial dimensions
        Returns:
            merged: (B, H, W, D)
        """
        B, _, D = ys[0].shape

        o1 = ys[0].reshape(B, H, W, D)
        o2 = ys[1].flip(dims=[1]).reshape(B, H, W, D)
        o3 = ys[2].reshape(B, H, W, D).flip(dims=[2])
        o4 = ys[3].flip(dims=[1]).reshape(B, H, W, D).flip(dims=[2])

        return (o1 + o2 + o3 + o4) / 4.0

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape
        x_flat = rearrange(x, 'b c h w -> b (h w) c')

        # Project and gate
        xz = self.in_proj(x_flat)
        x_branch, z = xz.chunk(2, dim=-1)

        # DWConv on x_branch
        x_2d = rearrange(x_branch, 'b (h w) c -> b c h w', h=H, w=W)
        x_2d = self.dwconv(x_2d)
        x_2d = F.silu(x_2d)
        x_hw = rearrange(x_2d, 'b c h w -> b h w c')

        # Four-directional scanning
        seqs = self._scan_directions(x_hw)
        outs = [self.s6_blocks[i](seqs[i]) for i in range(4)]

        # Merge and normalize
        merged = self._merge_directions(outs, H, W)
        merged = rearrange(merged, 'b h w c -> b (h w) c')
        merged = self.norm(merged)

        # Gate with z
        out = merged * F.silu(z)
        out = self.out_proj(out)

        out = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)
        return out


class SS2DBlock(nn.Module):
    """SS2D block with LayerNorm, SS2D, residual connection, FFN."""

    def __init__(self, d_model, d_state=16, ffn_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ss2d = SS2D(d_model, d_state)
        self.norm2 = nn.LayerNorm(d_model)
        ffn_hidden = int(d_model * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, d_model),
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape

        # SS2D branch with residual
        x_flat = rearrange(x, 'b c h w -> b (h w) c')
        x_normed = self.norm1(x_flat)
        x_normed = rearrange(x_normed, 'b (h w) c -> b c h w', h=H, w=W)
        x = x + self.ss2d(x_normed)

        # FFN branch with residual
        x_flat = rearrange(x, 'b c h w -> b (h w) c')
        x = x_flat + self.ffn(self.norm2(x_flat))
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)

        return x
