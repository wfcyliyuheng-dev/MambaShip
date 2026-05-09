"""
Loss functions for MambaShip.

Composite loss: Varifocal Loss + CIoU Loss + Distribution Focal Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class VarifocalLoss(nn.Module):
    """Varifocal Loss for classification.

    L_vfl = -q * (q*log(p) + (1-q)*log(1-p))    if q > 0
            -alpha * p^gamma * log(1-p)           if q = 0
    """

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """
        Args:
            pred: (N, C) predicted logits
            target: (N, C) soft target (IoU-weighted one-hot)
        """
        pred_sigmoid = torch.sigmoid(pred)
        pos_mask = target > 0

        # Positive samples
        focal_weight = target.clone()
        focal_weight[~pos_mask] = self.alpha * pred_sigmoid[~pos_mask].pow(self.gamma)

        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        loss = (focal_weight * bce).sum()
        return loss


def bbox_ciou(boxes1, boxes2):
    """Compute CIoU between two sets of boxes in [cx, cy, w, h] format.

    Args:
        boxes1, boxes2: (N, 4)
    Returns:
        ciou: (N,) CIoU values
    """
    # Convert to xyxy
    x1_min = boxes1[:, 0] - boxes1[:, 2] / 2
    y1_min = boxes1[:, 1] - boxes1[:, 3] / 2
    x1_max = boxes1[:, 0] + boxes1[:, 2] / 2
    y1_max = boxes1[:, 1] + boxes1[:, 3] / 2

    x2_min = boxes2[:, 0] - boxes2[:, 2] / 2
    y2_min = boxes2[:, 1] - boxes2[:, 3] / 2
    x2_max = boxes2[:, 0] + boxes2[:, 2] / 2
    y2_max = boxes2[:, 1] + boxes2[:, 3] / 2

    # Intersection
    inter_x1 = torch.max(x1_min, x2_min)
    inter_y1 = torch.max(y1_min, y2_min)
    inter_x2 = torch.min(x1_max, x2_max)
    inter_y2 = torch.min(y1_max, y2_max)
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Union
    area1 = boxes1[:, 2] * boxes1[:, 3]
    area2 = boxes2[:, 2] * boxes2[:, 3]
    union_area = area1 + area2 - inter_area + 1e-7

    iou = inter_area / union_area

    # Center distance
    rho2 = (boxes1[:, 0] - boxes2[:, 0]) ** 2 + (boxes1[:, 1] - boxes2[:, 1]) ** 2

    # Enclosing box diagonal
    enclose_x1 = torch.min(x1_min, x2_min)
    enclose_y1 = torch.min(y1_min, y2_min)
    enclose_x2 = torch.max(x1_max, x2_max)
    enclose_y2 = torch.max(y1_max, y2_max)
    c2 = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + 1e-7

    # Aspect ratio penalty
    v = (4 / (math.pi ** 2)) * (
        torch.atan(boxes2[:, 2] / (boxes2[:, 3] + 1e-7))
        - torch.atan(boxes1[:, 2] / (boxes1[:, 3] + 1e-7))
    ) ** 2
    with torch.no_grad():
        alpha_v = v / (1 - iou + v + 1e-7)

    ciou = iou - rho2 / c2 - alpha_v * v
    return ciou


class CIoULoss(nn.Module):
    """Complete IoU Loss for bounding box regression."""

    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: (N, 4) predicted [cx, cy, w, h]
            target_boxes: (N, 4) target [cx, cy, w, h]
        Returns:
            loss: scalar
        """
        ciou = bbox_ciou(pred_boxes, target_boxes)
        return (1 - ciou).mean()


class DistributionFocalLoss(nn.Module):
    """Distribution Focal Loss for box regression refinement."""

    def forward(self, pred, target):
        """
        Args:
            pred: (N, reg_max+1) predicted distribution
            target: (N,) continuous regression targets
        Returns:
            loss: scalar
        """
        target_left = target.long()
        target_right = target_left + 1
        weight_left = target_right.float() - target
        weight_right = target - target_left.float()

        loss = (
            F.cross_entropy(pred, target_left, reduction='none') * weight_left
            + F.cross_entropy(pred, target_right, reduction='none') * weight_right
        )
        return loss.mean()


class MambaShipLoss(nn.Module):
    """Combined loss: VFL + CIoU + DFL.

    L_total = lambda_cls * L_vfl + lambda_box * L_ciou + lambda_dfl * L_dfl
    """

    def __init__(self, lambda_cls=0.5, lambda_box=7.5, lambda_dfl=1.5):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        self.lambda_dfl = lambda_dfl

        self.vfl = VarifocalLoss()
        self.ciou = CIoULoss()

    def forward(self, cls_pred, box_pred, cls_target, box_target):
        """
        Args:
            cls_pred: (B, N, num_classes)
            box_pred: (B, N, 4) predicted boxes [cx, cy, w, h]
            cls_target: (B, N, num_classes) soft targets
            box_target: (B, N, 4) target boxes
        Returns:
            total_loss: scalar
            loss_dict: dict with individual losses
        """
        B, N, _ = cls_pred.shape

        # Classification loss
        cls_loss = self.vfl(
            cls_pred.reshape(-1, cls_pred.shape[-1]),
            cls_target.reshape(-1, cls_target.shape[-1])
        )

        # Box regression loss (CIoU)
        pos_mask = cls_target.sum(dim=-1) > 0  # (B, N)
        if pos_mask.sum() > 0:
            box_loss = self.ciou(
                box_pred[pos_mask],
                box_target[pos_mask]
            )
        else:
            box_loss = torch.tensor(0.0, device=cls_pred.device)

        total = self.lambda_cls * cls_loss + self.lambda_box * box_loss

        return total, {
            'cls_loss': cls_loss.detach(),
            'box_loss': box_loss.detach(),
            'total_loss': total.detach(),
        }
