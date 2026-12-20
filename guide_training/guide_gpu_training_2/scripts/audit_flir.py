"""Compare RGB-coordinate detections and camera geometry on FLIR development videos."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.class_mapping import canonical_classes
from src.data.class_mapping import class_coverage
from src.metrics.detection_metrics import coverage_metrics
from src.data.flir_dataset import FLIRDataset
from src.data.registration import Registration
from src.data.transforms import TransformPipeline, RGB_MEAN, RGB_STD, _scale_boxes
from src.engine.checkpoint import inference_model, result_provenance
from src.metrics.detection_metrics import evaluate_detections, precision_recall_f1, pairwise_iou


def thermal_pedestrians(root, side):
    """Thermal annotations are diagnostic only. The model sees neither set of boxes."""
    coco = json.loads((root / "video_thermal_test/coco.json").read_text())
    images = {image["id"]: image for image in coco["images"]}
    labels = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] != 1:
            continue
        image = images[ann["image_id"]]
        w, h = image["width"], image["height"]
        scale = side / max(w, h)
        x, y, width, height = ann["bbox"]
        box = [[x, y, x + width, y + height]]
        scaled = _scale_boxes(box, scale, (side - round(w * scale)) // 2,
                              (side - round(h * scale)) // 2, side, side)
        labels[Path(image["file_name"]).stem].extend(scaled)
    return labels


def camera_distances(sample, thermal_boxes, side):
    rgb = sample["boxes"][sample["labels"] == 0]
    if not len(rgb) or not thermal_boxes:
        return []
    transform = sample.get("registration", Registration())
    boxes = torch.tensor(thermal_boxes).reshape(-1, 2, 2).float()
    centers = (boxes.mean(1) - side / 2) * transform.scale + side / 2
    centers += torch.tensor([transform.dx, transform.dy])
    return torch.cdist((rgb[:, :2] + rgb[:, 2:]) / 2, centers).amin(1).tolist()


def overlay(item, pred, path, names, threshold):
    visible = item["rgb"].permute(1, 2, 0).numpy() * RGB_STD + RGB_MEAN
    infrared = item["thermal"][0].numpy()
    low, high = np.percentile(infrared[infrared > -4.99], [1, 99]) if (infrared > -4.99).any() else (0, 1)
    thermal = (infrared - low) / max(high - low, .001)
    side = len(thermal)
    pair = Image.new("RGB", (2 * side, side))
    for x, pixels in ((0, visible), (side, thermal)):
        pair.paste(Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8)), (x, 0))
    draw = ImageDraw.Draw(pair)
    for boxes, labels, scores, color in [(item["boxes"], item["labels"], None, "lime"),
                                         (pred["boxes"], pred["labels"], pred["scores"], "orange")]:
        for i, (box, label) in enumerate(zip(boxes.tolist(), labels.tolist())):
            if scores is not None and scores[i] < threshold:
                continue
            for offset in (0, side):
                x, y, right, bottom = box
                draw.rectangle((x + offset, y, right + offset, bottom), outline=color, width=2)
                draw.text((x + offset, max(0, y - 12)), names[label], fill=color)
    pair.save(path)


def errors_by_size(preds, truth, threshold):
    counts = defaultdict(Counter)
    for pred, gt in zip(preds, truth):
        ious = pairwise_iou(pred["boxes"], gt["boxes"])
        available = torch.ones(len(gt["labels"]), dtype=torch.bool)
        for i in pred["scores"].argsort(descending=True):
            if pred["scores"][i] < threshold or not available.any():
                break
            valid = available & (gt["labels"] == pred["labels"][i])
            overlap, index = ious[i].masked_fill(~valid, 0).max(dim=0)
            if overlap >= .5:
                available[index] = False
        for box, missed in zip(gt["boxes"], available):
            area = (box[2] - box[0]) * (box[3] - box[1])
            group = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            counts[group]["objects"] += 1
            counts[group]["missed"] += int(missed)
    return counts


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--flir-root", type=Path, default=Path("Teledyne FLIR ADAS Dataset"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--train-per-video", type=int, default=16, help="0 uses every train frame")
    ap.add_argument("--val-per-video", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=.05)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if min(args.train_per_video, args.val_per_video) < 0 or not .05 <= args.threshold <= 1:
        ap.error("Use nonnegative frame limits and a threshold in [0.05, 1]")
    model, config = inference_model(args.checkpoint, device=args.device)
    side = config["input_size"]
    thermal = thermal_pedestrians(args.flir_root, side)
    names = canonical_classes()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": args.checkpoint, "input_size": side, "threshold": args.threshold,
              "provenance": result_provenance(config), "splits": {}}
    for split, limit in (("train", args.train_per_video), ("val", args.val_per_video)):
        ds = FLIRDataset(str(args.flir_root), mode="paired", split=split, paired_splits_csv=None,
                         flir_fold=config.get("flir_fold"))
        videos = defaultdict(list)
        for i, sample in enumerate(ds.samples):
            videos[sample.sequence_id].append(i)
        indexes = []
        examples = set()
        for frames in videos.values():
            chosen = np.linspace(0, len(frames)-1, min(limit or len(frames), len(frames)), dtype=int)
            indexes.extend(frames[i] for i in chosen)
            examples.add(frames[chosen[len(chosen)//2]])
        summary = {"available": len(ds), "evaluated": len(indexes), "videos": list(videos),
                   "all_class_counts": Counter(names[c] for s in ds.samples for c in s.labels)}
        if split == "train":
            training_counts = class_coverage(ds.samples)["flir"]
            report["training_class_counts"] = training_counts
        for align in (False, True):
            tf = TransformPipeline(side, "val", ds.thermal_mean, ds.thermal_std, align_flir=align,
                                   thermal_normalization=config.get("thermal_normalization", "legacy"))
            mode = "registered" if align else "original"
            preds, truth, distances = [], [], []
            for i in indexes:
                item = tf(ds[i])
                distances.extend(camera_distances(item, thermal[Path(item["thermal_path"]).stem], side))
                output = model(item["rgb"][None].to(args.device), item["thermal"][None].to(args.device))
                boxes, scores, labels = model.detection.decode(output["cls"], output["box"], output["cent"],
                                                             model.detection.strides)[0]
                pred = dict(boxes=boxes.cpu(), scores=scores.cpu(), labels=labels.cpu())
                preds.append(pred)
                truth.append(dict(boxes=item["boxes"], labels=item["labels"]))
                if i in examples:
                    overlay(item, pred, args.output_dir / f"{split}_{item['sequence_id']}_{mode}.png",
                            names, args.threshold)
            metrics = evaluate_detections(preds, truth, 15)
            summary[mode] = {
                "coverage_metrics": coverage_metrics(preds, truth, training_counts,
                                                     list(names), args.threshold),
                "nearest_pedestrian_median_px": float(np.median(distances)) if distances else None,
                "pedestrian_centers_compared": len(distances), "map50": metrics["map@0.5"],
                "by_size": errors_by_size(preds, truth, args.threshold),
                "by_class": {names[c]: {**aps, **precision_recall_f1(preds, truth, 15,
                             score_threshold=args.threshold, class_ids=[c])}
                             for c, aps in metrics["per_class_ap"].items()},
                **precision_recall_f1(preds, truth, 15, score_threshold=args.threshold)}
            print(split, mode, len(preds), summary[mode]["nearest_pedestrian_median_px"], summary[mode]["map50"])
        report["splits"][split] = summary
    (args.output_dir / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
