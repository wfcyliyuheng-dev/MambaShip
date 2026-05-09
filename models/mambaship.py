"""
MambaShip: End-to-end infrared ship detection framework.

Architecture:
    Backbone -> CSIM -> CTIM -> PKINet Encoder Neck -> Decoder Head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ConvBackbone
from .csim import MultiScaleCSIM
from .ctim import CTIM
from .pkinet import AIFI, PKIBlock, CoordinateAttention, PKIModule
from .ss2d import SS2DBlock


class EncoderNeck(nn.Module):
    """PKINet-augmented encoder neck.

    Processes enhanced multi-scale features through:
        AIFI (on P5) -> PKI + SS2D + CAA + CoorATT -> Feature Fusion
    """

    def __init__(self, channel_list, unified_ch=256):
        super().__init__()
        c3, c4, c5 = channel_list

        # AIFI on P5
        self.aifi = AIFI(c5, nhead=8)

        # Projection to unified channel dim
        self.proj_p5 = nn.Conv2d(c5, unified_ch, 1, bias=False)
        self.proj_p4 = nn.Conv2d(c4, unified_ch, 1, bias=False)
        self.proj_p3 = nn.Conv2d(c3, unified_ch, 1, bias=False)

        # PKI blocks at each level
        self.pki_p5 = PKIBlock(unified_ch)
        self.pki_p4 = PKIBlock(unified_ch)
        self.pki_p3 = PKIBlock(unified_ch)

        # SS2D blocks
        self.ss2d_p4 = SS2DBlock(unified_ch)

        # Coordinate Attention
        self.cooratt_p3 = CoordinateAttention(unified_ch)
        self.cooratt_p4 = CoordinateAttention(unified_ch)

        # Feature fusion (top-down)
        self.fuse_p4 = nn.Sequential(
            nn.Conv2d(unified_ch * 2, unified_ch, 1, bias=False),
            nn.BatchNorm2d(unified_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse_p3 = nn.Sequential(
            nn.Conv2d(unified_ch * 2, unified_ch, 1, bias=False),
            nn.BatchNorm2d(unified_ch),
            nn.SiLU(inplace=True),
        )

        self.out_channels = unified_ch

    def forward(self, features):
        """
        Args:
            features: [P3, P4, P5]
        Returns:
            [F3, F4, F5]: encoder outputs at three scales
        """
        p3, p4, p5 = features

        # AIFI on P5
        p5 = self.aifi(p5)

        # Project to unified channels
        f5 = self.proj_p5(p5)
        f4 = self.proj_p4(p4)
        f3 = self.proj_p3(p3)

        # PKI on P5
        f5 = self.pki_p5(f5)

        # Top-down: P5 -> P4
        f5_up = F.interpolate(f5, size=f4.shape[2:], mode='bilinear',
                              align_corners=False)
        f4 = self.fuse_p4(torch.cat([f4, f5_up], dim=1))
        f4 = self.ss2d_p4(f4)
        f4 = self.pki_p4(f4)
        f4 = self.cooratt_p4(f4)

        # Top-down: P4 -> P3
        f4_up = F.interpolate(f4, size=f3.shape[2:], mode='bilinear',
                              align_corners=False)
        f3 = self.fuse_p3(torch.cat([f3, f4_up], dim=1))
        f3 = self.pki_p3(f3)
        f3 = self.cooratt_p3(f3)

        return [f3, f4, f5]


class DetectionHead(nn.Module):
    """IoU-aware detection head with query selection and decoding.

    Simplified RT-DETR-style detection head for ship detection.
    """

    def __init__(self, in_channels, num_classes=7, num_queries=300, d_model=256):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model

        # Multi-scale feature projection
        self.input_proj = nn.ModuleList([
            nn.Conv2d(in_channels, d_model, 1, bias=False)
            for _ in range(3)
        ])

        # Learnable queries
        self.query_embed = nn.Embedding(num_queries, d_model * 2)

        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 4,
            dropout=0.0, activation='gelu', batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)

        # Classification and regression heads
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 4),
            nn.Sigmoid(),
        )

    def forward(self, features):
        """
        Args:
            features: [F3, F4, F5] from encoder neck
        Returns:
            cls_scores: (B, num_queries, num_classes)
            bbox_preds: (B, num_queries, 4) in [cx, cy, w, h] normalized
        """
        B = features[0].shape[0]

        # Project and flatten multi-scale features
        tokens_list = []
        for i, feat in enumerate(features):
            proj = self.input_proj[i](feat)
            tokens = proj.flatten(2).permute(0, 2, 1)  # (B, Hi*Wi, D)
            tokens_list.append(tokens)
        memory = torch.cat(tokens_list, dim=1)  # (B, total_tokens, D)

        # Query embeddings
        query_embed = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        queries, pos = query_embed.split(self.d_model, dim=-1)

        # Decode
        queries = queries + pos
        hs = self.decoder(queries, memory)  # (B, num_queries, D)

        # Predict
        cls_scores = self.cls_head(hs)
        bbox_preds = self.reg_head(hs)

        return cls_scores, bbox_preds


class MambaShip(nn.Module):
    """MambaShip: infrared ship detection with SSM-based enhancement.

    Args:
        in_channels: input image channels (default 3 for IR replicated to RGB)
        num_classes: number of ship categories (default 7 for E-Sea)
        backbone_channels: channel dims for backbone stages
        d_state: state dimension for SSM modules
        num_queries: number of detection queries
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=7,
        backbone_channels=(64, 128, 256, 512, 1024),
        d_state=16,
        num_queries=300,
    ):
        super().__init__()

        # Backbone
        self.backbone = ConvBackbone(in_channels, backbone_channels)
        feat_channels = self.backbone.out_channels  # [256, 512, 1024]

        # CSIM: cross-spatial enhancement
        self.csim = MultiScaleCSIM(feat_channels, d_state=d_state)

        # CTIM: cross-temporal enhancement
        self.ctim = CTIM(feat_channels, d_state=d_state)

        # PKINet-augmented encoder neck
        self.neck = EncoderNeck(feat_channels, unified_ch=256)

        # Detection head
        self.head = DetectionHead(
            in_channels=self.neck.out_channels,
            num_classes=num_classes,
            num_queries=num_queries,
            d_model=256,
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) input images
        Returns:
            cls_scores: (B, num_queries, num_classes)
            bbox_preds: (B, num_queries, 4)
        """
        # Step 1: Multi-scale feature extraction
        features = self.backbone(x)  # [P3, P4, P5]

        # Step 2: Cross-spatial enhancement via CSIM
        features = self.csim(features)

        # Step 3: Cross-temporal enhancement via CTIM
        features = self.ctim(features)

        # Step 4: PKINet-augmented encoding
        features = self.neck(features)

        # Step 5: Detection head
        cls_scores, bbox_preds = self.head(features)

        return cls_scores, bbox_preds


def build_mambaship(cfg=None):
    """Build MambaShip model from config dict."""
    defaults = dict(
        in_channels=3,
        num_classes=7,
        backbone_channels=(64, 128, 256, 512, 1024),
        d_state=16,
        num_queries=300,
    )
    if cfg:
        defaults.update(cfg)
    return MambaShip(**defaults)
