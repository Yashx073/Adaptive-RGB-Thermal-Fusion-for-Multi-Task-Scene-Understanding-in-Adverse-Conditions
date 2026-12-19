"""Multi-task scene understanding heads.

DetectionHead: anchor-free (FCOS-style) multi-scale detector head on the fused
FPN, so standard detection losses, box decoding and NMS work with no external
hacks. SceneConditionHead: global pooled head predicting scene-condition logits
+ a visibility/trust score. SegmentationHead: lightweight FPN decoder for
indexed semantic masks.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms

from .fusion import LEVELS


class DetectionHead(nn.Module):
    def __init__(self, fpn_channels: int = 128, num_classes: int = 15,
                 strides: Tuple[int, ...] = (8, 16, 32),
                 prior_prob: float = 0.01, dense_detection: bool = False):
        super().__init__()
        self.num_classes = int(num_classes)
        self.strides = list(strides)
        self.levels = tuple(f"P{int(math.log2(s))}" for s in self.strides)
        self.dense_detection = dense_detection
        self.tower = nn.ModuleDict({
            lvl: nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            ) for lvl in self.levels})
        self.cls = nn.ModuleDict({
            lvl: nn.Conv2d(fpn_channels, self.num_classes, 3, padding=1)
            for lvl in self.levels})
        self.box = nn.ModuleDict({
            lvl: nn.Conv2d(fpn_channels, 4, 3, padding=1) for lvl in self.levels})
        self.centerness = nn.ModuleDict({
            lvl: nn.Conv2d(fpn_channels, 1, 3, padding=1) for lvl in self.levels})
        for lvl in self.levels:
            bias_value = -math.log((1 - prior_prob) / prior_prob)
            nn.init.constant_(self.cls[lvl].bias, bias_value)

    def forward(self, feats: Dict[str, torch.Tensor]):
        cls_list, box_list, cent_list = [], [], []
        for lvl, stride in zip(self.levels, self.strides):
            f = self.tower[lvl](feats[lvl])
            cls_list.append(self.cls[lvl](f))        # (B, K, H, W)
            distances = self.box[lvl](f)
            if self.dense_detection:
                distances = F.softplus(distances.float()) * stride
            box_list.append(distances)               # (B, 4, H, W) distances in input pixels
            cent_list.append(self.centerness[lvl](f))  # (B, 1, H, W)
        return cls_list, box_list, cent_list

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def decode(self, cls_list, box_list, cent_list, strides,
               score_thr: float = 0.05, nms_thr: float = 0.5,
               pre_nms: int = 1000):
        """Decode points -> boxes. Returns per-image list of (boxes, scores, labels)."""
        device = cls_list[0].device
        B = cls_list[0].shape[0]
        # build points per level
        all_points = []  # list of (K, 2) in image coords
        for li, lvl in enumerate(self.levels):
            H = cls_list[li].shape[2]; W = cls_list[li].shape[3]
            stride = strides[li]
            # point coords at cell centers
            ys = (torch.arange(H, device=device) + 0.5) * stride
            xs = (torch.arange(W, device=device) + 0.5) * stride
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)  # (K,2)
            all_points.append(pts)

        results = []
        for b in range(B):
            cand_boxes = []; cand_scores = []; cand_labels = []
            for li, lvl in enumerate(self.levels):
                cls = cls_list[li][b]  # (K, H, W)
                reg = box_list[li][b]  # (4, H, W)
                cent = cent_list[li][b]  # (1, H, W)
                K = self.num_classes
                cls_prob = torch.sigmoid(cls.reshape(K, -1).t())  # (HW, K)
                cent_prob = torch.sigmoid(cent.reshape(-1))       # (HW,)
                reg_p = reg.reshape(4, -1).t()                    # (HW, 4)
                pts = all_points[li]
                stride = strides[li]
                # decode boxes: center +/- distances
                l, t, r, bb = reg_p.unbind(dim=1)
                x1 = pts[:, 0] - l
                y1 = pts[:, 1] - t
                x2 = pts[:, 0] + r
                y2 = pts[:, 1] + bb
                boxes = torch.stack([x1, y1, x2, y2], dim=1)  # (HW,4)
                # scores = cls * centerness
                scores, labels = cls_prob.max(dim=1)
                scores = scores * cent_prob
                keep = scores >= score_thr
                if keep.sum() == 0:
                    continue
                cand_boxes.append(boxes[keep])
                cand_scores.append(scores[keep])
                cand_labels.append(labels[keep])
            if not cand_boxes:
                results.append((torch.zeros((0, 4), device=device),
                                torch.zeros((0,), device=device),
                                torch.zeros((0,), dtype=torch.long, device=device)))
                continue
            boxes = torch.cat(cand_boxes, dim=0)
            scores = torch.cat(cand_scores, dim=0)
            labels = torch.cat(cand_labels, dim=0)
            img_h, img_w = (dim * strides[0] for dim in cls_list[0].shape[-2:])
            boxes[:, 0::2].clamp_(0, img_w)
            boxes[:, 1::2].clamp_(0, img_h)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
            # per-class NMS
            keep = torch.zeros(scores.shape[0], dtype=torch.bool, device=device)
            for c in range(self.num_classes):
                idx = (labels == c).nonzero().reshape(-1)
                if idx.numel() == 0:
                    continue
                k = (nms(boxes[idx].float(), scores[idx].float(), nms_thr) if self.dense_detection
                     else _nms(boxes[idx], scores[idx], nms_thr))
                keep[idx[k[:pre_nms]]] = True
            results.append((boxes[keep], scores[keep], labels[keep]))
        return results


def _nms(boxes: torch.Tensor, scores: torch.Tensor, thr: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        inds = torch.nonzero(iou <= thr, as_tuple=False).reshape(-1) + 1
        order = order[inds]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


class SceneConditionHead(nn.Module):
    """Global scene-condition + visibility prediction."""

    def __init__(self, fpn_channels: int = 128, num_conditions: int = 5):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(fpn_channels, num_conditions),
        )
        self.visibility = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(fpn_channels, 1),
            nn.Sigmoid(),
        )
        self.num_conditions = num_conditions

    def forward(self, feats: Dict[str, torch.Tensor]):
        f = self.pool(feats["P5"])        # (B, C, 1, 1)
        cond_logits = self.fc(f)          # (B, num_conditions)
        visibility = self.visibility(f)   # (B, 1)
        return cond_logits, visibility


class SegmentationHead(nn.Module):
    """Lightweight FPN decoder -> pixel-level foreground/semantic mask."""

    def __init__(self, fpn_channels: int = 128, num_classes: int = 1,
                 out_size: int = 512):
        super().__init__()
        self.out_size = out_size
        self.smooth = nn.ModuleDict({
            lvl: nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)
            for lvl in LEVELS})
        self.pred = nn.Conv2d(fpn_channels, num_classes, kernel_size=1)

    def forward(self, feats: Dict[str, torch.Tensor], size=None) -> torch.Tensor:
        x = self.smooth["P3"](feats["P3"])
        if self.pred.out_channels > 1:
            for level in ("P4", "P5"):
                x = x + F.interpolate(self.smooth[level](feats[level]), size=x.shape[-2:],
                                      mode="bilinear", align_corners=False)
        return F.interpolate(self.pred(x), size=size or (self.out_size, self.out_size),
                             mode="bilinear", align_corners=False)
