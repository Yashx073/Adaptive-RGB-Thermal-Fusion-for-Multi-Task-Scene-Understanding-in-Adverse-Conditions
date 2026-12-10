"""Scene-condition, segmentation metrics."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def scene_condition_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict:
    """Accuracy, macro-F1, confusion matrix for scene-condition prediction."""
    logits = logits.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    preds = logits.argmax(axis=1)
    n_classes = logits.shape[1]
    acc = float((preds == labels).mean())
    # macro F1
    f1s = []
    for c in range(n_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1s.append(f1)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for p, t in zip(preds, labels):
        cm[t, p] += 1
    return {"accuracy": float(acc), "macro_f1": float(np.mean(f1s)),
            "confusion_matrix": cm, "per_class_f1": np.array(f1s)}


def segmentation_confusion(logits, target):
    """Rows are ground truth, columns are predictions. Padding/void is ID 255."""
    count = logits.shape[1]
    if count == 1:
        pred = (logits[:, 0] > 0).long()
        count = 2
    else:
        pred = logits.argmax(1)
    target = target.to(pred.device).reshape_as(pred)
    valid = target != 255
    return torch.bincount(count * target[valid] + pred[valid], minlength=count**2).reshape(count, count).cpu()


def segmentation_scores(matrix):
    matrix = matrix.double()
    intersection = matrix.diag()
    combined = matrix.sum(0) + matrix.sum(1)
    union = combined - intersection
    present = union > 0
    if not present.any():
        raise ValueError("No annotated semantic pixels were evaluated")
    return {"miou": (intersection[present] / union[present]).mean().item(),
            "dice": (2 * intersection[present] / combined[present]).mean().item(),
            "pixel_accuracy": (intersection.sum() / matrix.sum()).item(),
            "evaluated_pixels": int(matrix.sum())}
