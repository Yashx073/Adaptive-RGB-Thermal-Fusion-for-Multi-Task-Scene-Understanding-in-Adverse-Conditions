import csv

import pytest
import torch

from src.data.base_dataset import Sample
from src.data.kaist_dataset import KAISTDataset, _parse_voc_xml
from src.data.supervision import AnnotatedPairs
from src.losses.multitask_loss import DetectionLoss


def test_kaist_native_boxes_and_video_partition(tmp_path):
    f = tmp_path / "frame.xml"
    obj = "<object><name>person</name><occlusion>{}</occlusion><bndbox><x>3</x><y>5</y><w>13</w><h>20</h></bndbox></object>"
    f.write_text("<annotation>" + obj.format(0) + obj.format(1) + "</annotation>")
    assert _parse_voc_xml(f, {"person": 0}, 100, 80) == ([[3., 5., 16., 25.]], [0], 1, 0)
    ds = object.__new__(KAISTDataset)
    ds.root, ds.imageset, ds.partition_train = tmp_path, None, True
    (tmp_path / "imageSets").mkdir()
    ids = [f"set00/V{i:03d}/I{j:05d}" for i in range(10) for j in range(2)]
    (tmp_path / "imageSets/train-all-20.txt").write_text("\n".join(ids))
    ds.split = "train"
    train = ds._split_entries()
    ds.split = "val"
    val = ds._split_entries()
    assert train and val and set(train + val) == set(ids)
    assert {k.rsplit("/", 1)[0] for k in train}.isdisjoint(k.rsplit("/", 1)[0] for k in val)


def test_partial_label_focal_gradients():
    # The same car logit is unobserved for KAIST and a supervised background class for FLIR.
    cls = [torch.zeros(2, 15, 2, 2, requires_grad=True) for _ in range(3)]
    box = [torch.ones(2, 4, 2, 2) for _ in cls]
    cent = [torch.zeros(2, 1, 2, 2) for _ in cls]
    empty = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}
    loss, _ = DetectionLoss()(cls, box, cent, [dict(empty, annotated_classes=[0]), empty])
    loss.backward()
    for logits in cls:
        assert torch.count_nonzero(logits.grad[0, 1:]) == 0
        assert torch.all(logits.grad[0, 0] > 0)
        assert torch.all(logits.grad[1, 2] > 0)


@pytest.mark.parametrize("annotated, unsupported", [
    (list(range(14)), 14),
    ([0, 2, 3, 4, 6], 1),
    ([0], 2),
])
def test_source_class_mask_suppresses_unsupported_negative_gradients(annotated, unsupported):
    cls = [torch.zeros(1, 15, 2, 2, requires_grad=True) for _ in range(3)]
    box = [torch.ones(1, 4, 2, 2) for _ in cls]
    cent = [torch.zeros(1, 1, 2, 2) for _ in cls]
    target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long),
              "annotated_classes": annotated}
    loss, _ = DetectionLoss()(cls, box, cent, [target])
    loss.backward()
    assert all(torch.count_nonzero(logits.grad[:, unsupported]) == 0 for logits in cls)


def test_review_directory_keeps_detection_only_images(tmp_path):
    from types import SimpleNamespace
    samples = [Sample(k, "visible", "ir", dataset=k) for k in ("flir", "kaist")]
    base = SimpleNamespace(samples=samples, split="train", dataset="mixed")
    for sample in samples:
        with (tmp_path / (sample.dataset + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "weather", "visibility"])
            writer.writerow([sample.sample_id, "fog", ".4"] if sample.dataset == "flir" else [sample.sample_id, "", ""])
    ds = AnnotatedPairs(base, tmp_path, weather=True, labelled_only=False)
    assert len(ds) == 2 and ds.labels == {"flir": {"weather": "fog", "visibility": .4}}
    with pytest.raises(ValueError, match="No matching"):
        AnnotatedPairs(SimpleNamespace(samples=samples[1:], split="train", dataset="kaist"), tmp_path, weather=True)
