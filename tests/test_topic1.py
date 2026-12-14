"""Topic 1 regression tests using generated label fixtures."""

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.base_dataset import RGBTBaseDataset, Sample
from src.data.dataloader import collate_fn
from src.data.supervision import AnnotatedPairs
from src.data.transforms import TransformPipeline
from src.metrics.scene_metrics import segmentation_confusion, segmentation_scores


class FixturePairs(RGBTBaseDataset):
    def _build_samples(self):
        return [Sample("frame", "rgb.png", "th.png", [[0, 0, 2, 2]], [0])]


def test_mask_geometry_and_manifest_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (4, 2)).save("rgb.png")
    Image.new("L", (4, 2)).save("th.png")
    Image.fromarray(np.array([[1, 1, 0, 0]] * 2, np.uint8)).save("mask.png")
    path = tmp_path / "annotations.csv"
    path.write_text("sample_id,mask_path\nframe,mask.png\n")
    ds = FixturePairs("fixture", "train")
    labels = AnnotatedPairs(ds, path, masks=True)
    item = TransformPipeline(4, "train", hflip_prob=1, seed=7)(labels[0])
    assert item["boxes"].tolist() == [[2., 1., 4., 3.]]
    assert item["mask"].tolist() == [[255]*4, [0, 0, 1, 1], [0, 0, 1, 1], [255]*4]
    assert collate_fn([item])["mask"].shape == (1, 4, 4)
    Image.new("L", (4, 2), 20).save("mask.png")
    with pytest.raises(ValueError, match="0..15"):
        labels[0]
    Image.new("L", (2, 3), 1).save("mask.png")
    with pytest.raises(ValueError, match="native RGB"):
        labels[0]
    path.write_text("sample_id,mask_path\nother,mask.png\n")
    with pytest.raises(ValueError, match="No matching"):
        AnnotatedPairs(ds, path, masks=True)
    path.write_text("sample_id,mask_path\nframe,mask.png\nframe,mask.png\n")
    with pytest.raises(ValueError, match="duplicate"):
        AnnotatedPairs(ds, path, masks=True)


def test_dataset_level_semantic_scores_ignore_void_and_absent_classes():
    logits = torch.tensor([[[[8., 0., 0., 0.]], [[0., 8., 8., 8.]], [[0., 0., 0., 0.]]]])
    counts = segmentation_confusion(logits, torch.tensor([[[0, 1, 0, 255]]]))
    scores = segmentation_scores(counts)
    assert scores["evaluated_pixels"] == 3
    assert scores["miou"] == pytest.approx(.5)
    assert scores["pixel_accuracy"] == pytest.approx(2 / 3)
    assert scores["dice"] == pytest.approx(2 / 3)
