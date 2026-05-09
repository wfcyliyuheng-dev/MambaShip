"""
Cross-Temporal Interaction Module (CTIM).

Treats multi-scale feature maps as a temporal sequence and applies
Bidirectional Temporal State Space (BTSS) scanning for cross-scale
information exchange.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ss2d import S6Block


class CrossTemporalAttention(nn.Module):
    """Temporal attention operating across scale-interleaved features."""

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
        avg_pool = x.mean(dim=1, keepdim=True)
        max_pool = x.max(dim=1, keepdim=True)[0]
        cat = torch.cat([avg_pool, max_pool], dim=1)
        attn = torch.sigmoid(self.conv(cat))
        return x * attn


class BTSS(nn.Module):
    """Bidirectional Temporal State Space scanning.

    Processes a sequence of multi-scale features with forward (coarse-to-fine)
    and backward (fine-to-coarse) S6 paths.
    """

    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.s6_forward = S6Block(d_model, d_state)
        self.s6_backward = S6Block(d_model, d_state)
        self.merge_proj = nn.Conv2d(d_model * 2, d_model, 1, bias=False)

    def forward(self, seq):
        """
        Args:
            seq: (B, L, D) flattened multi-scale tokens
        Returns:
            merged: (B, L, D)
        """
        y_fwd = self.s6_forward(seq)
        y_bwd = self.s6_backward(seq.flip(dims=[1])).flip(dims=[1])

        merged = torch.cat([y_fwd, y_bwd], dim=-1)  # (B, L, 2D)
        B, L, D2 = merged.shape
        D = D2 // 2
        # Use 1x1 conv for channel merge
        merged = merged.permute(0, 2, 1).unsqueeze(-1)  # (B, 2D, L, 1)
        merged = self.merge_proj(merged)  # (B, D, L, 1)
        merged = merged.squeeze(-1).permute(0, 2, 1)  # (B, L, D)

        return merged


class CTIM(nn.Module):
    """Cross-Temporal Interaction Module.

    Pipeline:
        {P3, P4, P5} -> align spatial dims -> insert/interleave ->
        CrossTemporalAttention -> flatten -> BTSS -> split -> residual
    """

    def __init__(self, channel_list, target_size=None, d_state=16):
        super().__init__()
        self.num_scales = len(channel_list)
        self.unified_c = channel_list[0]

        # Projection to unified channel dim
        self.proj_layers = nn.ModuleList([
            nn.Conv2d(c, self.unified_c, 1, bias=False)
            for c in channel_list
        ])

        # Back-projection to original channels
        self.back_proj = nn.ModuleList([
            nn.Conv2d(self.unified_c, c, 1, bias=False)
            for c in channel_list
        ])

        self.temporal_attn = CrossTemporalAttention(kernel_size=7)
        self.btss = BTSS(self.unified_c, d_state=d_state)

        # Post temporal attention per scale
        self.post_attn = nn.ModuleList([
            CrossTemporalAttention(kernel_size=7)
            for _ in channel_list
        ])

    def forward(self, features):
        """
        Args:
            features: list of [P3, P4, P5], shapes (B, Ci, Hi, Wi)
        Returns:
            enhanced: list of enhanced tensors with original shapes
        """
        B = features[0].shape[0]
        target_h, target_w = features[0].shape[2], features[0].shape[3]

        # Project all scales to unified channels and align spatial size
        aligned = []
        for i, (proj, feat) in enumerate(zip(self.proj_layers, features)):
            f = proj(feat)
            if f.shape[2] != target_h or f.shape[3] != target_w:
                f = F.interpolate(f, size=(target_h, target_w), mode='bilinear',
                                  align_corners=False)
            aligned.append(f)

        # Interleave features: treat each scale as a "time step"
        # Stack along a new temporal dimension: (B, num_scales, C, H, W)
        stacked = torch.stack(aligned, dim=1)

        # Apply temporal attention on each scale slice
        attn_list = []
        for s in range(self.num_scales):
            attn_list.append(self.temporal_attn(stacked[:, s]))
        stacked_att = torch.stack(attn_list, dim=1)  # (B, S, C, H, W)

        # Flatten spatial dims for BTSS: (B, S * H * W, C)
        S = self.num_scales
        C = self.unified_c
        tokens = stacked_att.reshape(B, S, C, target_h * target_w)
        tokens = tokens.permute(0, 1, 3, 2)  # (B, S, H*W, C)
        tokens = tokens.reshape(B, S * target_h * target_w, C)

        # Bidirectional temporal state space scanning
        tokens = self.btss(tokens)

        # Split back to per-scale features
        tokens = tokens.reshape(B, S, target_h * target_w, C)
        tokens = tokens.permute(0, 1, 3, 2)  # (B, S, C, H*W)
        tokens = tokens.reshape(B, S, C, target_h, target_w)

        # Residual addition with original features
        outputs = []
        for i in range(self.num_scales):
            enhanced_i = tokens[:, i]  # (B, C_unified, target_h, target_w)
            enhanced_i = self.post_attn[i](enhanced_i)

            # Resize back to original spatial dims
            orig_h, orig_w = features[i].shape[2], features[i].shape[3]
            if enhanced_i.shape[2] != orig_h or enhanced_i.shape[3] != orig_w:
                enhanced_i = F.interpolate(enhanced_i, size=(orig_h, orig_w),
                                           mode='bilinear', align_corners=False)

            # Back-project to original channels and add residual
            enhanced_i = self.back_proj[i](enhanced_i)
            outputs.append(enhanced_i + features[i])

        return outputs
