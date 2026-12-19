"""Explainability: Grad-CAM heatmaps, spatial fusion gate maps, dynamic-ratio
charts, condition banners, detection visualization, and failure-case collection.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

CONDITION_NAMES = ["clear", "low_light_night", "rgb_degraded",
                   "thermal_degraded", "both_degraded"]


class GradCAM:
    """Grad-CAM w.r.t. a hooked module's activation, driven by a scalar score.

    Usage: run model forward with grad enabled, then
      cam = GradCAM(model, layer)(scalar, size)
    which backward-passes ``scalar`` and builds the CAM from the captured
    activations/gradients.
    """

    def __init__(self, model: torch.nn.Module,
                 hook_module: torch.nn.Module):
        self.model = model
        self.acts: Optional[torch.Tensor] = None
        self.grads: Optional[torch.Tensor] = None
        self._hooks = []
        self._hooks.append(hook_module.register_forward_hook(self._fwd_hook))
        self._hooks.append(hook_module.register_full_backward_hook(self._bwd_hook))

    def _fwd_hook(self, mod, inp, out):
        self.acts = out.detach() if not isinstance(out, (tuple, list)) else out[0].detach()

    def _bwd_hook(self, mod, gin, gout):
        self.grads = gout[0].detach()

    def remove(self):
        for h in self._hooks:
            h.remove()

    def __call__(self, scalar: torch.Tensor,
                 size: Tuple[int, int]) -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        scalar.backward(retain_graph=True)
        alpha = self.grads.mean(dim=(2, 3), keepdim=True)   # (B, C, 1, 1)
        cam = (alpha * self.acts).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=size, mode="bilinear",
                            align_corners=False)
        cam = cam - cam.amin()
        cam = cam / (cam.amax() + 1e-8)
        return cam  # (B, 1, H, W) in [0,1]


def _denorm_rgb(t: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    t = t.detach().cpu().numpy().transpose(0, 2, 3, 1)
    return np.clip(t * std + mean, 0, 1)


def _denorm_thermal(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu().numpy()  # (B,1,H,W)
    t = np.clip(t * 0.0055 + 0.111, 0, 1)      # invert approx normalization
    t = np.repeat(t, 3, axis=1)                 # (B,3,H,W)
    return t.transpose(0, 2, 3, 1)              # (B,H,W,3)


def _overlay_heatmap(img: np.ndarray, cam: np.ndarray,
                     alpha: float = 0.5) -> np.ndarray:
    try:
        import cv2
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8),
                                 cv2.COLORMAP_JET)
        heat = heat.astype(np.float32) / 255.0
        heat = heat[..., ::-1]  # BGR -> RGB
        return np.clip((1 - alpha) * img + alpha * heat, 0, 1)
    except Exception:
        cam_r = np.stack([cam, np.zeros_like(cam), np.zeros_like(cam)], axis=-1)
        return np.clip((1 - alpha) * img + alpha * cam_r, 0, 1)


def _save(img: np.ndarray, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        import cv2
        cv2.imwrite(path, cv2.cvtColor((img * 255).clip(0, 255).astype(np.uint8),
                                       cv2.COLOR_RGB2BGR))
    except Exception:
        import matplotlib.pyplot as plt
        plt.imsave(path, img)


def _boxes_on_image(img: np.ndarray, boxes: torch.Tensor,
                    labels: torch.Tensor, scores: torch.Tensor,
                    class_names: Optional[List[str]] = None,
                    score_thr: float = 0.05) -> np.ndarray:
    out = img.copy()
    try:
        import cv2
        for b, lb, sc in zip(boxes.tolist(), labels.tolist(), scores.tolist()):
            if sc < score_thr:
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            name = str(int(lb)) if class_names is None else class_names[int(lb)]
            cv2.putText(out, f"{name}:{sc:.2f}", (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    except Exception:
        pass
    return out


def _cam_forward(model, rgb, thermal, layer_module, scalar_fn, size):
    """One grad-enabled forward + backward; returns (cam[0], out)."""
    model.zero_grad(set_to_none=True)
    gc = GradCAM(model, layer_module)   # hooks registered BEFORE forward
    out = model(rgb, thermal)           # forward captures activations
    scalar = scalar_fn(out)
    cam = gc(scalar, size)              # backward captures gradients
    gc.remove()
    return cam[0, 0].detach().cpu().numpy(), out


def explain_batch(model: torch.nn.Module, batch: Dict, device: str,
                  out_dir: str, prefix: str = "exp",
                  class_names: Optional[List[str]] = None) -> List[str]:
    """Produce Grad-CAM + gate + ratio + detection visuals for one batch."""
    os.makedirs(out_dir, exist_ok=True)
    if not _HAS_MPL:
        return []
    model.eval()
    rgb = batch["rgb"].to(device)
    thermal = batch["thermal"].to(device)
    B = rgb.shape[0]
    H, W = rgb.shape[-2:]

    with torch.no_grad():
        out0 = model(rgb, thermal)
    cond_name = "head disabled"
    if "cond_logits" in out0:
        cond_name = CONDITION_NAMES[out0["cond_logits"][0].argmax().item()]
    def score(o):
        return o["cond_logits"][0].max() if "cond_logits" in o else o["cls"][0][0].max()
    strides = model.detection.strides
    dets = model.detection.decode(out0["cls"], out0["box"], out0["cent"], strides)
    rgb_img = _denorm_rgb(rgb)[0]
    th_img = _denorm_thermal(thermal)[0]

    saved: List[str] = []

    streams = [("rgb", model.rgb_encoder, rgb_img), ("thermal", model.thermal_encoder, th_img)]
    for name, encoder, image in streams:
        if (model.experiment, name) in (("E1", "thermal"), ("E2", "rgb")):
            continue
        cam, _ = _cam_forward(model, rgb, thermal, encoder.backbone.layer4, score, (H, W))
        filename = f"{prefix}_{name}_gradcam.png"
        _save(_overlay_heatmap(image, cam), os.path.join(out_dir, filename))
        saved.append(filename)

    # Fused Grad-CAM driven by top P3 detection score
    cam_f, out = _cam_forward(
        model, rgb, thermal,
        model.detection.tower["P3"],
        lambda o: o["cls"][model.detection.levels.index("P3")][0].max(), (H, W))
    _save(_overlay_heatmap(rgb_img, cam_f),
          os.path.join(out_dir, f"{prefix}_fused_gradcam.png"))
    saved.append(f"{prefix}_fused_gradcam.png")

    # ----- gate maps (average alphas across levels) -----
    alphas = out["alphas"]
    ar_maps = []; at_maps = []
    for lvl in ("P3", "P4", "P5"):
        ar, at = alphas[lvl]
        ar_maps.append(F.interpolate(ar, size=(H, W), mode="bilinear",
                                     align_corners=False).detach()[0, 0].cpu().numpy())
        at_maps.append(F.interpolate(at, size=(H, W), mode="bilinear",
                                     align_corners=False).detach()[0, 0].cpu().numpy())
    ar_avg = np.mean(ar_maps, axis=0)
    at_avg = np.mean(at_maps, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(ar_avg, cmap="Reds"); axes[0].set_title("alpha_r (RGB weight)")
    axes[0].axis("off")
    axes[1].imshow(at_avg, cmap="Blues"); axes[1].set_title("alpha_t (thermal weight)")
    axes[1].axis("off")
    fig.suptitle(f"Spatial fusion gate  ratio RGB={out['ratio_r'].item():.0f}% "
                 f"Thermal={out['ratio_t'].item():.0f}%")
    fig.tight_layout()
    gate_path = os.path.join(out_dir, f"{prefix}_gate_map.png")
    fig.savefig(gate_path, dpi=120); plt.close(fig)
    saved.append(f"{prefix}_gate_map.png")

    # ----- ratio bar chart -----
    fig, ax = plt.subplots(figsize=(4, 3))
    vals = [out["ratio_r"].item(), out["ratio_t"].item()]
    ax.bar(["RGB", "Thermal"], vals, color=["tab:red", "tab:blue"])
    ax.set_ylim(0, 100); ax.set_ylabel("ratio %")
    ax.set_title(f"Dynamic RGB:Thermal ratio\ncond={cond_name}")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    ratio_path = os.path.join(out_dir, f"{prefix}_ratio_bar.png")
    fig.savefig(ratio_path, dpi=120); plt.close(fig)
    saved.append(f"{prefix}_ratio_bar.png")

    # ----- detection visualization on RGB -----
    if len(dets) > 0:
        boxes, scores, labels = dets[0]
        det_img = _boxes_on_image(rgb_img, boxes, labels, scores,
                                  class_names=class_names)
    else:
        det_img = rgb_img
    _save(det_img, os.path.join(out_dir, f"{prefix}_detection.png"))
    saved.append(f"{prefix}_detection.png")

    return saved


def collect_failure_cases(model: torch.nn.Module, loader, device: str,
                          max_cases: int = 20,
                          iou_thr: float = 0.5,
                          score_thr: float = 0.05, nms_thr: float = 0.5) -> List[Dict]:
    """Collect false positives and missed detections (failure cases)."""
    model.eval()
    failures: List[Dict] = []
    strides = model.detection.strides
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            out = model(rgb, thermal)
            dets = model.detection.decode(out["cls"], out["box"], out["cent"],
                                          strides, score_thr=score_thr, nms_thr=nms_thr)
            for b in range(rgb.shape[0]):
                gt_boxes = batch["boxes"][b]
                gt_labels = batch["labels"][b]
                pred_boxes, pred_scores, pred_labels = dets[b]
                available = set(range(len(gt_boxes)))
                for index in pred_scores.argsort(descending=True).tolist():
                    pb = pred_boxes[index].tolist()
                    label = int(pred_labels[index])
                    classes = batch["meta"][b].get("annotated_classes")
                    if classes is not None and label not in classes:
                        continue
                    candidates = [i for i in sorted(available) if int(gt_labels[i]) == label]
                    matches = [(_single_iou(pb, gt_boxes[i].tolist()), i) for i in candidates]
                    overlap, match = max(matches, default=(0., None))
                    if match is not None and overlap >= iou_thr:
                        available.remove(match)
                    else:
                        failures.append({"type": "false_positive", "sample_id": batch["meta"][b]["sample_id"],
                                         "pred_box": pb, "pred_score": float(pred_scores[index]), "pred_label": label})
                for index in sorted(available):
                    failures.append({"type": "missed", "sample_id": batch["meta"][b]["sample_id"],
                                     "gt_box": gt_boxes[index].tolist(), "gt_label": int(gt_labels[index])})
                if len(failures) >= max_cases:
                    return failures[:max_cases]
    return failures


def _single_iou(boxA, boxB) -> float:
    x1 = max(boxA[0], boxB[0]); y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2]); y2 = min(boxA[3], boxB[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    a2 = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    return inter / (a1 + a2 - inter + 1e-8)
