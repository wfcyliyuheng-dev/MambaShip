"""
MambaShip Training Script.

Usage:
    python train.py --cfg configs/mambaship.yaml --data datasets/esea/data.yaml
"""

import argparse
import os
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from models import MambaShip
from utils.loss import MambaShipLoss


class InfraredShipDataset(Dataset):
    """Infrared ship detection dataset.

    Expected directory structure:
        images/{split}/*.jpg
        labels/{split}/*.txt   (YOLO format: class cx cy w h)
    """

    def __init__(self, img_dir, label_dir, img_size=640, augment=False):
        import glob
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, '*.jpg'))
                                + glob.glob(os.path.join(img_dir, '*.png')))
        self.label_dir = label_dir
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        import cv2
        import numpy as np

        # Load image
        img = cv2.imread(self.img_paths[idx])
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0

        # Load labels
        label_path = os.path.join(
            self.label_dir,
            os.path.splitext(os.path.basename(self.img_paths[idx]))[0] + '.txt'
        )
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        labels.append([float(x) for x in parts[:5]])

        labels = np.array(labels) if labels else np.zeros((0, 5))
        return torch.from_numpy(img), torch.from_numpy(labels)


def collate_fn(batch):
    """Custom collate: stack images, pad labels."""
    imgs, labels = zip(*batch)
    imgs = torch.stack(imgs, 0)

    max_n = max(lb.shape[0] for lb in labels) if labels else 0
    max_n = max(max_n, 1)
    padded = torch.zeros(len(labels), max_n, 5)
    for i, lb in enumerate(labels):
        if lb.shape[0] > 0:
            padded[i, :lb.shape[0]] = lb
    return imgs, padded


def train(args):
    # Load config
    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Build model
    model_cfg = cfg.get('model', {})
    model = MambaShip(
        in_channels=model_cfg.get('in_channels', 3),
        num_classes=model_cfg.get('num_classes', 7),
        backbone_channels=tuple(model_cfg.get('backbone_channels', [64, 128, 256, 512, 1024])),
        d_state=model_cfg.get('d_state', 16),
        num_queries=model_cfg.get('num_queries', 300),
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Model parameters: {n_params:.1f}M')

    # Loss
    loss_cfg = cfg.get('loss', {})
    criterion = MambaShipLoss(
        lambda_cls=loss_cfg.get('cls', 0.5),
        lambda_box=loss_cfg.get('box', 7.5),
        lambda_dfl=loss_cfg.get('dfl', 1.5),
    )

    # Optimizer
    train_cfg = cfg.get('train', {})
    epochs = args.epochs or train_cfg.get('epochs', 300)
    batch_size = args.batch_size or train_cfg.get('batch_size', 128)
    lr0 = train_cfg.get('lr0', 0.01)
    momentum = train_cfg.get('momentum', 0.937)
    weight_decay = train_cfg.get('weight_decay', 5e-4)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr0, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler(enabled=train_cfg.get('amp', True))

    # Dataset
    data_cfg = cfg.get('data', {})
    img_size = args.img_size or train_cfg.get('img_size', 640)

    train_dir = data_cfg.get('train', 'datasets/esea/images/train')
    train_label_dir = train_dir.replace('images', 'labels')

    if os.path.exists(train_dir):
        train_dataset = InfraredShipDataset(train_dir, train_label_dir,
                                            img_size=img_size, augment=True)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=4, pin_memory=True, collate_fn=collate_fn
        )
    else:
        print(f'Warning: training data directory not found at {train_dir}')
        print('Running with dummy data for verification.')
        train_loader = None

    # Save directory
    save_dir = os.path.join('runs', 'train')
    os.makedirs(save_dir, exist_ok=True)

    # Training loop
    print(f'\nTraining MambaShip for {epochs} epochs')
    print(f'  Batch size: {batch_size}')
    print(f'  Image size: {img_size}')
    print(f'  Learning rate: {lr0}')
    print(f'  Save directory: {save_dir}\n')

    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        if train_loader is not None:
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for imgs, targets in pbar:
                imgs = imgs.to(device)
                targets = targets.to(device)

                with autocast(enabled=train_cfg.get('amp', True)):
                    cls_scores, bbox_preds = model(imgs)

                    # Build targets for loss
                    B, N, C = cls_scores.shape
                    num_classes = C
                    cls_target = torch.zeros_like(cls_scores)
                    box_target = torch.zeros_like(bbox_preds)

                    for b in range(B):
                        valid = targets[b, :, 2:].sum(dim=-1) > 0
                        n_gt = valid.sum().item()
                        if n_gt > 0:
                            gt_cls = targets[b, valid, 0].long()
                            gt_box = targets[b, valid, 1:5]
                            n_assign = min(n_gt, N)
                            for j in range(n_assign):
                                cls_target[b, j, gt_cls[j]] = 1.0
                                box_target[b, j] = gt_box[j]

                    loss, loss_dict = criterion(cls_scores, bbox_preds,
                                                cls_target, box_target)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item()
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'cls': f'{loss_dict["cls_loss"]:.4f}',
                    'box': f'{loss_dict["box_loss"]:.4f}',
                })
        else:
            # Dummy forward pass for verification
            dummy_input = torch.randn(2, 3, img_size, img_size, device=device)
            with autocast(enabled=train_cfg.get('amp', True)):
                cls_scores, bbox_preds = model(dummy_input)
            print(f'Epoch {epoch+1}/{epochs} - dummy output shapes: '
                  f'cls={cls_scores.shape}, bbox={bbox_preds.shape}')
            if epoch >= 2:
                print('Dummy verification complete. Exiting.')
                break

        scheduler.step()

        # Save checkpoint
        avg_loss = epoch_loss / max(len(train_loader) if train_loader else 1, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(save_dir, 'best.pt'))

        torch.save(model.state_dict(), os.path.join(save_dir, 'last.pt'))

    print(f'\nTraining complete. Best loss: {best_loss:.4f}')
    print(f'Weights saved to {save_dir}/')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MambaShip')
    parser.add_argument('--cfg', type=str, default='configs/mambaship.yaml',
                        help='config file path')
    parser.add_argument('--data', type=str, default=None,
                        help='data config path')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--img-size', type=int, default=None)
    parser.add_argument('--device', type=str, default='')
    args = parser.parse_args()
    train(args)
