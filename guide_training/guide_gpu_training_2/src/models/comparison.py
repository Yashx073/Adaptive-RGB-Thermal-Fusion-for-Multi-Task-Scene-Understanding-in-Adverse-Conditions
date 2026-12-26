"""Topic 1 detector comparisons using the Ultralytics YOLO11 and RT-DETR models."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.ops import batched_nms, box_convert
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel

from src.data.transforms import RGB_MEAN, RGB_STD

METHODS = ("yolo-rgb", "yolo-thermal", "yolo-early", "yolo-mid", "yolo-late", "rtdetr")
YOLO11S_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"


def load_yolo11s(path):
    """Load the official Ultralytics v8.3.0 COCO checkpoint from local storage."""
    from ultralytics import YOLO

    path = Path(path).resolve()
    if not path.is_file() or path.suffix != ".pt":
        raise ValueError(f"Supply a local YOLO11s .pt file, got {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != YOLO11S_SHA256:
        raise ValueError(f"Expected the official YOLO11s detection weights at {path}")
    return YOLO(str(path)).model


@torch.no_grad()
def _transfer_yolo11s(detector, source):
    # Ultralytics skips the three incompatible COCO class projections.
    detector.load(source, verbose=False)
    stem = detector.model[0].conv.weight
    rgb = source.model[0].conv.weight
    if stem.shape[1] == 1:
        # Match an RGB convolution on three copies of a thermal image.
        stem.copy_(rgb.sum(dim=1, keepdim=True))
    elif stem.shape[1] == 4:
        # Preserve the pretrained RGB response while the fourth channel learns.
        stem[:, :3].copy_(rgb)
        stem[:, 3].zero_()


class DualStem(nn.Module):
    """Independent RGB and thermal YOLO stages through stride 4, then feature fusion."""
    def __init__(self, stem, *, average=False):
        super().__init__()
        self.rgb = stem
        self.thermal = deepcopy(stem)
        width = stem[-1].cv2.conv.out_channels
        self.fuse = nn.Conv2d(width * 2, width, 1)
        if average:
            with torch.no_grad():
                for half in self.fuse.weight.chunk(2, dim=1):
                    nn.init.dirac_(half)
                self.fuse.weight.mul_(.5)
                self.fuse.bias.zero_()

    def forward(self, image):
        rgb = self.rgb(image[:, :3])
        thermal = self.thermal(image[:, 3:].expand(-1, 3, -1, -1))
        return self.fuse(torch.cat((rgb, thermal), dim=1))


class ComparisonDetector(nn.Module):
    def __init__(self, method, *, yolo11s=False, weights=None):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.yolo11s = yolo11s or weights is not None
        if method == "rtdetr":
            if self.yolo11s:
                raise ValueError("YOLO11s weights require a YOLO method")
            self.backbone = "rtdetr-l"
            self.detectors = nn.ModuleList([RTDETRDetectionModel("rtdetr-l.yaml", nc=15, verbose=False)])
        else:
            self.backbone = "yolo11s" if self.yolo11s else "yolo11n"
            if self.yolo11s:
                self.register_buffer("rgb_mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1), persistent=False)
                self.register_buffer("rgb_std", torch.tensor(RGB_STD).view(1, 3, 1, 1), persistent=False)
            channels = {"yolo-early": [4], "yolo-thermal": [1], "yolo-late": [3, 1]}.get(method, [3])
            self.detectors = nn.ModuleList(DetectionModel(f"{self.backbone}.yaml", ch=c, nc=15, verbose=False)
                                           for c in channels)
            if weights is not None:
                source = load_yolo11s(weights)
                for detector in self.detectors:
                    _transfer_yolo11s(detector, source)
        for model in self.detectors:
            model.args = get_cfg()
            model.nc = 15
        if method == "yolo-mid":
            layers = self.detectors[0].model
            stem = DualStem(layers[:3], average=weights is not None)
            for i, layer in enumerate((nn.Identity(), nn.Identity(), stem)):
                layer.i, layer.f = i, -1
                layers[i] = layer

    def inputs(self, rgb, thermal):
        if self.yolo11s:
            # Undo ImageNet normalization for YOLO. Map +/-2 thermal standard
            # deviations to the same range, retaining floating-point precision.
            rgb = (rgb * self.rgb_std + self.rgb_mean).clamp(0, 1)
            thermal = (thermal * .25 + .5).clamp(0, 1)
        if self.method in ("yolo-early", "yolo-mid"):
            return [torch.cat((rgb, thermal), dim=1)]
        if self.method == "yolo-late":
            return [rgb, thermal]
        return [thermal if self.method == "yolo-thermal" else rgb]

    def loss(self, batch, device):
        rgb, thermal = batch["rgb"].to(device), batch["thermal"].to(device)
        boxes = torch.cat(batch["boxes"]).to(device)
        height, width = rgb.shape[-2:]
        boxes = box_convert(boxes, "xyxy", "cxcywh") / boxes.new_tensor([width, height, width, height])
        labels = batch["labels"]
        target = {"bboxes": boxes, "cls": torch.cat(labels).reshape(-1, 1).to(device),
                  "batch_idx": torch.cat([torch.full_like(x, i) for i, x in enumerate(labels)]).to(device)}
        losses = [model.loss(dict(target, img=image))[0].sum()
                  for model, image in zip(self.detectors, self.inputs(rgb, thermal))]
        return torch.stack(losses).mean()

    def forward(self, rgb, thermal):
        height, width = rgb.shape[-2:]
        candidates = []
        for detector, image in zip(self.detectors, self.inputs(rgb, thermal)):
            raw = detector(image)[0]
            if self.method == "rtdetr":
                boxes = raw[..., :4] * raw.new_tensor([width, height, width, height])
                probabilities = raw[..., 4:]
            else:
                raw = raw.transpose(1, 2)
                boxes, probabilities = raw[..., :4], raw[..., 4:]
            scores, labels = probabilities.max(-1)
            candidates.append((box_convert(boxes, "cxcywh", "xyxy"), scores, labels))
        boxes, scores, labels = (torch.cat(items, dim=1) for items in zip(*candidates))
        outputs = []
        for box, score, label in zip(boxes, scores, labels):
            box[:, 0::2].clamp_(0, width)
            box[:, 1::2].clamp_(0, height)
            valid = (score >= .05) & (box[:, 2] > box[:, 0]) & (box[:, 3] > box[:, 1])
            box, score, label = box[valid], score[valid], label[valid]
            keep = batched_nms(box, score, label, .5)
            outputs.append({"boxes": box[keep].cpu(), "scores": score[keep].cpu(), "labels": label[keep].cpu()})
        return outputs
