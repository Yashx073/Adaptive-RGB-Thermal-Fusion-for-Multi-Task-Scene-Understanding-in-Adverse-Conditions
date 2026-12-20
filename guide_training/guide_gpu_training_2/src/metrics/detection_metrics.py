"""COCO-style detection metrics: mAP@0.5, mAP@0.5:0.95, precision, recall, F1,
per-class AP. Self-contained (no pycocotools dependency) so it runs with just
torch + numpy.

Inputs are per-image lists:
  det_by_img[i] = {"boxes": (N,4) float32 xyxy, "scores": (N,), "labels": (N,) int64}
  gt_by_img[i]  = {"boxes": (M,4) float32 xyxy,          "labels": (M,) int64}
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


def copy_detection_target(boxes: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Keep metric inputs on private CPU storage so each worker batch can be released."""
    return {"boxes": boxes.to("cpu", copy=True), "labels": labels.to("cpu", copy=True)}


def pairwise_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]),
                           device=boxes1.device)
    x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-8)


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    # COCO 101-point interpolation
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])
    # precision envelope: max precision for recall >= r
    for i in range(precision.size - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r_t in recall_thresholds:
        idx = np.where(recall >= r_t)[0]
        ap += precision[idx].max() if idx.size else 0.0
    return float(ap / 101.0)


def detection_matches(det_by_img, gt_by_img, class_ids, iou_thr=0.5, score_threshold=0.05):
    """Return score-ordered (confidence, correct) pairs and GT counts per class."""
    if len(det_by_img) != len(gt_by_img):
        raise ValueError("Predictions and ground truths must cover the same images")
    records = {c: [] for c in class_ids}
    counts = dict.fromkeys(records, 0)
    for det, gt in zip(det_by_img, gt_by_img):
        for c in records:
            boxes = gt["boxes"][gt["labels"] == c]
            counts[c] += len(boxes)
            selected = (det["labels"] == c) & (det["scores"] >= score_threshold)
            scores = det["scores"][selected]
            order = scores.argsort(descending=True, stable=True)
            overlaps = pairwise_iou(det["boxes"][selected][order], boxes)
            used = torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
            for score, row in zip(scores[order].tolist(), overlaps):
                hit = False
                if len(boxes):
                    value, index = row.masked_fill(used, -1).max(0)
                    if value >= iou_thr:
                        used[index] = True
                        hit = True
                records[c].append((score, hit))
    for values in records.values():
        values.sort(key=lambda pair: -pair[0])
    return records, counts


def evaluate_detections(det_by_img, gt_by_img, num_classes, iou_thresholds=None,
                        score_threshold=0.05, class_ids=None):
    thresholds = [0.5] if iou_thresholds is None else list(iou_thresholds)
    classes = list(range(num_classes) if class_ids is None else class_ids)
    per_class = {c: {} for c in classes}
    results = {"num_images": len(gt_by_img), "per_class_ap": per_class}
    means = []
    for threshold in thresholds:
        records, counts = detection_matches(det_by_img, gt_by_img, classes, threshold, score_threshold)
        aps = []
        for c in classes:
            ap = None
            if counts[c]:
                tp = np.cumsum([hit for _, hit in records[c]], dtype=float)
                ap = _average_precision(tp / counts[c], tp / np.arange(1, len(tp) + 1))
                aps.append(ap)
            per_class[c][f"ap@{threshold:g}"] = ap
        mean = float(np.mean(aps)) if aps else None
        results[f"map@{threshold:g}"] = mean
        means.append(mean)
    if len(thresholds) == 10 and np.allclose(thresholds, np.linspace(.5, .95, 10)):
        results["map@0.5:0.95"] = float(np.mean(means)) if means[0] is not None else None
    return results


def coverage_metrics(det_by_img, gt_by_img, training_counts, class_ids, confidence=0.05):
    """Report trained and unseen classes without changing the primary metrics."""
    result = {}
    for name, trained in (("trained_classes", True), ("unseen_classes", False)):
        classes = [c for c in class_ids if bool(training_counts.get(str(c), 0)) == trained]
        scores = evaluate_detections(det_by_img, gt_by_img, 15, np.linspace(.5, .95, 10),
                                     class_ids=classes)
        scores.update(precision_recall_f1(det_by_img, gt_by_img, 15, class_ids=classes,
                                         score_threshold=confidence))
        scores["class_ids"] = classes
        result[name] = scores
    return result


def precision_recall_f1(det_by_img, gt_by_img, num_classes, iou_thr=0.5,
                        score_threshold=0.05, class_ids=None):
    records, counts = detection_matches(det_by_img, gt_by_img,
        range(num_classes) if class_ids is None else class_ids, iou_thr, score_threshold)
    hits = [hit for values in records.values() for _, hit in values]
    tp = sum(hits)
    fp, fn = len(hits) - tp, sum(counts.values()) - tp
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn}
