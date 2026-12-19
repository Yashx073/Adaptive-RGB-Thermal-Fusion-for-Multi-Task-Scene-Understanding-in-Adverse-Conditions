"""Multi-task loss: L_det + lambda_cond*L_condition + lambda_seg*L_seg +
lambda_gate*L_gate_reg.

Detection loss is FCOS-style (focal classification + smooth-L1 box regression
over center-distances + centerness BCE) computed on the fused FPN predictions.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fusion import LEVELS


def _build_points(cls_list, strides):
    """Return (all_points (M,2), level_offsets list, level_index tensor (M,))."""
    device = cls_list[0].device
    points_per_level = []
    offsets = []
    level_index = []
    cur = 0
    for li, stride in enumerate(strides):
        H = cls_list[li].shape[2]; W = cls_list[li].shape[3]
        ys = (torch.arange(H, device=device) + 0.5) * stride
        xs = (torch.arange(W, device=device) + 0.5) * stride
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        points_per_level.append(pts)
        offsets.append(cur)
        level_index.append(torch.full((pts.shape[0],), li, device=device))
        cur += pts.shape[0]
    all_points = torch.cat(points_per_level, dim=0)
    level_index = torch.cat(level_index, dim=0)
    return all_points, offsets, level_index


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor, class_mask=None):
        # logits: (M, K), target: (M, K) one-hot (0/1)
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = alpha_t * (1 - p_t) ** self.gamma * ce
        if class_mask is not None:
            loss = loss * class_mask
        return loss.sum(dim=1)  # (M,)


class DetectionLoss(nn.Module):
    def __init__(self, num_classes: int = 15, strides=(8, 16, 32),
                 size_ranges=((0, 64), (64, 128), (128, float("inf"))),
                 focal_alpha: float = 0.25, focal_gamma: float = 2.0,
                 lambda_box: float = 1.0, lambda_centerness: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.strides = list(strides)
        self.size_ranges = [tuple(sr) for sr in size_ranges]
        self.focal = FocalLoss(focal_alpha, focal_gamma)
        self.lambda_box = lambda_box
        self.lambda_centerness = lambda_centerness

    def forward(self, cls_list, box_list, cent_list, targets: List[Dict]):
        # cls_list/box_list/cent_list: list per level (B,K,H,W)/(B,4,H,W)/(B,1,H,W)
        # targets: list per image {boxes: (N,4), labels: (N,)}
        device = cls_list[0].device
        B = cls_list[0].shape[0]
        all_points, offsets, level_index = _build_points(cls_list, self.strides)
        M = all_points.shape[0]

        cls_target = torch.zeros(B, M, self.num_classes, device=device)
        box_target = torch.zeros(B, M, 4, device=device)
        cent_target = torch.zeros(B, M, device=device)
        pos_mask = torch.zeros(B, M, dtype=torch.bool, device=device)

        for b in range(B):
            b = int(b)
            gt_boxes = targets[b]["boxes"].to(device)   # (N,4)
            gt_labels = targets[b]["labels"].to(device)  # (N,)
            N = gt_boxes.shape[0]
            if N == 0:
                continue
            # assign each GT to one point
            for i in range(N):
                x1, y1, x2, y2 = gt_boxes[i]
                w = x2 - x1; h = y2 - y1
                sz = torch.max(w, h)
                # pick level by size range
                li = None
                for li_c, (lo, hi) in enumerate(self.size_ranges):
                    if sz >= lo and sz < hi:
                        li = li_c; break
                if li is None:
                    li = len(self.size_ranges) - 1
                stride = self.strides[li]
                H = cls_list[li].shape[2]; W = cls_list[li].shape[3]
                ys = (torch.arange(H, device=device) + 0.5) * stride
                xs = (torch.arange(W, device=device) + 0.5) * stride
                yy, xx = torch.meshgrid(ys, xs, indexing="ij")
                px = xx.reshape(-1); py = yy.reshape(-1)
                inside = (px > x1) & (px < x2) & (py > y1) & (py < y2)
                if not inside.any():
                    continue
                pxi = px[inside]; pyi = py[inside]
                l = pxi - x1; t = pyi - y1; r = x2 - pxi; bb = y2 - pyi
                cost = torch.max(torch.max(l, r), torch.max(t, bb))
                best = torch.argmin(cost)
                sel_px = pxi[best]; sel_py = pyi[best]
                # global point index
                gidx = int((offsets[li] + torch.nonzero(inside).reshape(-1)[best]).item())
                lb = int(gt_labels[i].item()) if torch.is_tensor(gt_labels[i]) else int(gt_labels[i])
                cls_target[b, gidx, lb] = 1.0
                box_target[b, gidx] = torch.stack([sel_px - x1, sel_py - y1,
                                                   x2 - sel_px, y2 - sel_py])
                lr = torch.min(l[best], r[best]) / (torch.max(l[best], r[best]) + 1e-8)
                tb = torch.min(t[best], bb[best]) / (torch.max(t[best], bb[best]) + 1e-8)
                cent_target[b, gidx] = torch.sqrt(lr * tb)
                pos_mask[b, gidx] = True

        # classification (focal) over all points
        cls_logits = torch.cat([c.reshape(B, c.shape[1], -1) for c in cls_list], dim=2).transpose(1, 2)  # (B,M,K)
        # A pedestrian-only image supplies no negative examples for vehicle logits.
        class_mask = None
        if any(t.get("annotated_classes") is not None for t in targets):
            class_mask = torch.ones(B, 1, self.num_classes, device=device)
            for b, target in enumerate(targets):
                if target.get("annotated_classes") is not None:
                    class_mask[b].zero_()
                    class_mask[b, 0, target["annotated_classes"]] = 1
        cls_loss = self.focal(cls_logits, cls_target, class_mask).mean()

        # box regression + centerness over positives
        box_pred = torch.cat([c.reshape(B, 4, -1) for c in box_list], dim=2).transpose(1, 2)  # (B,M,4)
        cent_pred = torch.cat([c.reshape(B, 1, -1) for c in cent_list], dim=2).transpose(1, 2).squeeze(-1)  # (B,M)
        num_pos = pos_mask.sum().clamp(min=1)
        box_loss = F.smooth_l1_loss(box_pred[pos_mask], box_target[pos_mask], reduction="sum") / num_pos
        cent_loss = F.binary_cross_entropy_with_logits(
            cent_pred[pos_mask], cent_target[pos_mask], reduction="sum") / num_pos

        det_loss = cls_loss + self.lambda_box * box_loss + self.lambda_centerness * cent_loss
        return det_loss, {"det_cls": cls_loss.detach(), "det_box": box_loss.detach(),
                          "det_cent": cent_loss.detach(), "num_pos": float(pos_mask.sum())}


class DenseDetectionLoss(DetectionLoss):
    """Center-sampled FCOS assignment with one owner per location and aligned IoU loss."""

    def __init__(self, *args, box_loss="iou", **kwargs):
        super().__init__(*args, **kwargs)
        if box_loss not in ("iou", "giou", "diou"):
            raise ValueError("Unknown box loss")
        self.box_loss = box_loss

    def forward(self, cls_list, box_list, cent_list, targets):
        points, _, levels = _build_points(cls_list, self.strides)
        radius = 1.5 * points.new_tensor(self.strides)[levels, None]
        lower, upper = points.new_tensor(self.size_ranges)[levels].unbind(1)
        cls = torch.cat([v.flatten(2) for v in cls_list], 2).transpose(1, 2).float()
        pred_box = torch.cat([v.flatten(2) for v in box_list], 2).transpose(1, 2).float()
        pred_cent = torch.cat([v.flatten(1) for v in cent_list], 1).float()
        classes = torch.zeros_like(cls)
        class_mask = cls.new_ones(len(targets), 1, self.num_classes)
        distances = torch.zeros_like(pred_box)
        positive = torch.zeros_like(pred_cent, dtype=torch.bool)
        for b, target in enumerate(targets):
            if target.get("annotated_classes") is not None:
                class_mask[b].zero_()
                class_mask[b, 0, target["annotated_classes"]] = 1
            boxes = target["boxes"].to(points)
            if not len(boxes):
                continue
            half_size = (boxes[:, 2:] - boxes[:, :2]) * .5
            centers = boxes[:, :2] + half_size
            delta = (points[:, None] - centers).abs()
            # Points must be inside the object, close to its center, and on a suitable FPN level.
            central = (delta < torch.minimum(half_size, radius[:, None])).all(-1)
            extent = (delta + half_size).amax(-1)
            valid = central & (extent >= lower[:, None]) & (extent < upper[:, None])
            areas = (4 * half_size.prod(-1)).expand_as(valid)
            area, owner = areas.masked_fill(~valid, float("inf")).min(1)
            pos = area.isfinite()
            positive[b] = pos
            chosen = boxes[owner[pos]]
            classes[b, pos, target["labels"].to(points.device)[owner[pos]]] = 1
            distances[b, pos] = torch.cat((points[pos] - chosen[:, :2], chosen[:, 2:] - points[pos]), 1)

        count = positive.sum()
        normalizer = count.clamp_min(1)
        cls_loss = self.focal(cls, classes, class_mask).sum() / normalizer
        truth, pred = distances[positive], pred_box[positive]
        # Both rectangles surround the same point; intersect their four side distances.
        lt, rb = truth[:, :2], truth[:, 2:]
        weight = (lt.minimum(rb) / lt.maximum(rb).clamp_min(1e-6)).prod(1).sqrt()
        intersection = (lt.minimum(pred[:, :2]) + rb.minimum(pred[:, 2:])).prod(1)
        union = (lt + rb).prod(1) + (pred[:, :2] + pred[:, 2:]).prod(1) - intersection
        iou = intersection / union.clamp_min(1e-6)
        if self.box_loss != "iou":
            enclosing = lt.maximum(pred[:, :2]) + rb.maximum(pred[:, 2:])
            if self.box_loss == "giou":
                area = enclosing.prod(1).clamp_min(1e-6)
                iou = iou - (area - union) / area
            else:
                center_delta = ((rb - lt) - (pred[:, 2:] - pred[:, :2])) * .5
                iou = iou - center_delta.square().sum(1) / enclosing.square().sum(1).clamp_min(1e-6)
        box_loss = ((1 - iou) * weight).sum() / weight.sum().clamp_min(1e-6)
        cent_loss = F.binary_cross_entropy_with_logits(pred_cent[positive], weight, reduction="sum") / normalizer
        loss = cls_loss + self.lambda_box * box_loss + self.lambda_centerness * cent_loss
        return loss, {"det_cls": cls_loss.detach(), "det_box": box_loss.detach(),
                      "det_cent": cent_loss.detach(), "num_pos": count.detach()}


class MultiTaskLoss(nn.Module):
    def __init__(self, num_classes: int = 15, lambda_cond: float = 1.0,
                 lambda_seg: float = 1.0, lambda_gate: float = 0.1,
                 use_uncertainty: bool = False, dense_detection: bool = False,
                 p2=False, box_loss="iou"):
        super().__init__()
        if dense_detection:
            scales = {}
            if p2:
                scales = dict(strides=(4, 8, 16, 32),
                              size_ranges=((0, 32), (32, 64), (64, 128), (128, float("inf"))))
            self.det = DenseDetectionLoss(num_classes=num_classes, box_loss=box_loss, **scales)
        else:
            if p2 or box_loss != "iou":
                raise ValueError("P2 and alternative IoU losses require dense detection")
            self.det = DetectionLoss(num_classes=num_classes)
        self.lambda_cond = lambda_cond
        self.lambda_seg = lambda_seg
        self.lambda_gate = lambda_gate
        self.use_uncertainty = use_uncertainty
        if use_uncertainty:
            self.log_sigma_det = nn.Parameter(torch.zeros(1))
            self.log_sigma_cond = nn.Parameter(torch.zeros(1))
            self.log_sigma_seg = nn.Parameter(torch.zeros(1))
            self.log_sigma_gate = nn.Parameter(torch.zeros(1))
        self.seg_loss = nn.CrossEntropyLoss(ignore_index=255, reduction="sum")

    def forward(self, model_out: Dict, targets: List[Dict],
                cond_targets: Optional[torch.Tensor] = None,
                seg_targets: Optional[torch.Tensor] = None,
                rgb_degraded: bool = False,
                thermal_degraded: bool = False,
                visibility_targets: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        det_loss, det_info = self.det(model_out["cls"], model_out["box"],
                                      model_out["cent"], targets)
        total = det_loss
        info = dict(det_info)

        cond_loss = model_out["cls"][0].new_zeros(())
        if self.enable_cond() and "cond_logits" in model_out and cond_targets is not None:
            cond_loss = F.cross_entropy(model_out["cond_logits"], cond_targets, reduction="sum") / (cond_targets != -100).sum().clamp_min(1)
            total = total + self.lambda_cond * cond_loss
        if visibility_targets is not None:
            observed = cond_targets != -100 if cond_targets is not None else torch.ones_like(visibility_targets, dtype=torch.bool)
            errors = F.smooth_l1_loss(model_out["visibility"].flatten(), visibility_targets, reduction="none")
            visibility_loss = (errors * observed).sum() / observed.sum().clamp_min(1)
            total = total + self.lambda_cond * visibility_loss
            cond_loss = cond_loss + visibility_loss
            info["visibility"] = visibility_loss.detach()
        info["cond"] = cond_loss.detach()

        seg_loss = model_out["cls"][0].new_zeros(())
        if self.enable_seg() and "seg" in model_out and seg_targets is not None:
            seg_loss = self.seg_loss(model_out["seg"].float(), seg_targets) / (seg_targets != 255).sum().clamp_min(1)
            total = total + self.lambda_seg * seg_loss
        info["seg"] = seg_loss.detach()

        gate_reg = model_out["gate_reg"]
        total = total + self.lambda_gate * gate_reg
        info["gate_reg"] = gate_reg.detach()

        if self.use_uncertainty:
            # re-weight per Kendall et al. uncertainty weighting
            total = (0.5 * torch.exp(-self.log_sigma_det) * det_loss +
                     self.log_sigma_det +
                     0.5 * torch.exp(-self.log_sigma_cond) * cond_loss +
                     self.log_sigma_cond +
                     0.5 * torch.exp(-self.log_sigma_seg) * seg_loss +
                     self.log_sigma_seg +
                     0.5 * torch.exp(-self.log_sigma_gate) * gate_reg +
                     self.log_sigma_gate)
        info["total"] = total.detach()
        return {"loss": total, **info}

    def enable_cond(self):
        return self.lambda_cond > 0

    def enable_seg(self):
        return self.lambda_seg > 0
