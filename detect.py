"""
MambaShip Inference Script.

Usage:
    python detect.py --weights runs/train/best.pt --source path/to/images --img-size 640
"""

import argparse
import os
import time
import cv2
import numpy as np
import torch
import yaml

from models import MambaShip


# E-Sea ship category names
CLASS_NAMES = [
    'Liner', 'Bulk Carrier', 'Warship', 'Sailboat',
    'Canoe', 'Container Ship', 'Fishing Boat'
]

# Color palette for visualization
COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 128, 255)
]


def preprocess(img, img_size=640):
    """Resize and normalize image for inference."""
    h0, w0 = img.shape[:2]
    img_resized = cv2.resize(img, (img_size, img_size))
    img_tensor = img_resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_tensor).unsqueeze(0)
    return img_tensor, (h0, w0)


def postprocess(cls_scores, bbox_preds, orig_shape, img_size=640,
                conf_thresh=0.5, nms_thresh=0.45):
    """Convert model output to detection results."""
    cls_probs = torch.sigmoid(cls_scores[0])  # (N, num_classes)
    boxes = bbox_preds[0]  # (N, 4) [cx, cy, w, h] normalized

    # Get max class confidence per query
    max_conf, max_cls = cls_probs.max(dim=-1)

    # Filter by confidence
    keep = max_conf > conf_thresh
    if keep.sum() == 0:
        return []

    scores = max_conf[keep]
    classes = max_cls[keep]
    bboxes = boxes[keep]

    # Convert [cx, cy, w, h] -> [x1, y1, x2, y2]
    x1 = (bboxes[:, 0] - bboxes[:, 2] / 2) * orig_shape[1]
    y1 = (bboxes[:, 1] - bboxes[:, 3] / 2) * orig_shape[0]
    x2 = (bboxes[:, 0] + bboxes[:, 2] / 2) * orig_shape[1]
    y2 = (bboxes[:, 1] + bboxes[:, 3] / 2) * orig_shape[0]
    det_boxes = torch.stack([x1, y1, x2, y2], dim=-1)

    # NMS
    from torchvision.ops import nms
    nms_idx = nms(det_boxes, scores, nms_thresh)

    results = []
    for idx in nms_idx:
        results.append({
            'bbox': det_boxes[idx].cpu().numpy(),
            'score': scores[idx].item(),
            'class': classes[idx].item(),
            'name': CLASS_NAMES[classes[idx].item()],
        })

    return results


def draw_results(img, results):
    """Draw detection boxes on image."""
    for det in results:
        x1, y1, x2, y2 = det['bbox'].astype(int)
        cls_id = det['class']
        color = COLORS[cls_id % len(COLORS)]
        label = f"{det['name']} {det['score']:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


@torch.no_grad()
def detect(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Build model
    model = MambaShip(
        in_channels=3,
        num_classes=len(CLASS_NAMES),
        num_queries=300,
    ).to(device)

    # Load weights
    if os.path.exists(args.weights):
        state_dict = torch.load(args.weights, map_location=device)
        model.load_state_dict(state_dict)
        print(f'Loaded weights from {args.weights}')
    else:
        print(f'Warning: weights file {args.weights} not found, using random weights.')

    model.eval()

    # Collect images
    source = args.source
    if os.path.isfile(source):
        img_paths = [source]
    elif os.path.isdir(source):
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        img_paths = sorted([
            os.path.join(source, f)
            for f in os.listdir(source)
            if f.lower().endswith(exts)
        ])
    else:
        print(f'Source not found: {source}')
        return

    # Output directory
    save_dir = os.path.join('runs', 'detect')
    os.makedirs(save_dir, exist_ok=True)

    print(f'\nRunning inference on {len(img_paths)} images...\n')

    total_time = 0
    for img_path in img_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Preprocess
        img_tensor, orig_shape = preprocess(img, args.img_size)
        img_tensor = img_tensor.to(device)

        # Inference
        t0 = time.time()
        cls_scores, bbox_preds = model(img_tensor)
        t1 = time.time()
        total_time += t1 - t0

        # Postprocess
        results = postprocess(cls_scores, bbox_preds, orig_shape,
                              args.img_size, args.conf, args.nms)

        # Draw and save
        img_out = draw_results(img.copy(), results)
        out_path = os.path.join(save_dir, os.path.basename(img_path))
        cv2.imwrite(out_path, img_out)

        print(f'{os.path.basename(img_path)}: {len(results)} detections, '
              f'{(t1 - t0) * 1000:.1f}ms')

    if img_paths:
        avg_ms = total_time / len(img_paths) * 1000
        fps = 1000 / avg_ms if avg_ms > 0 else 0
        print(f'\nAverage: {avg_ms:.1f}ms/img, {fps:.1f} FPS')
        print(f'Results saved to {save_dir}/')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MambaShip Inference')
    parser.add_argument('--weights', type=str, default='runs/train/best.pt')
    parser.add_argument('--source', type=str, required=True,
                        help='image file or directory')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.5,
                        help='confidence threshold')
    parser.add_argument('--nms', type=float, default=0.45,
                        help='NMS IoU threshold')
    args = parser.parse_args()
    detect(args)
