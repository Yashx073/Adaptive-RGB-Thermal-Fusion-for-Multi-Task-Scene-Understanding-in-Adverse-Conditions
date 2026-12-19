import math

import pytest
import torch

from src.engine.trainer import Trainer
from src.losses.multitask_loss import DenseDetectionLoss
from src.models.fusion import LEVELS
from src.models.heads import DetectionHead


def predictions():
    sizes = (8, 4, 2)
    cls = [torch.zeros(1, 3, s, s, requires_grad=True) for s in sizes]
    box = [torch.ones(1, 4, s, s, requires_grad=True) for s in sizes]
    cent = [torch.zeros(1, 1, s, s, requires_grad=True) for s in sizes]
    return cls, box, cent


def test_dense_assignment_crowded_and_partially_annotated():
    cls, box, cent = predictions()
    target = {"boxes": torch.tensor([[4., 4., 52., 52.], [16., 16., 40., 40.]]),
              "labels": torch.tensor([0, 1]), "annotated_classes": [0, 1]}
    loss, info = DenseDetectionLoss(num_classes=3)(cls, box, cent, [target])
    loss.backward()
    assert info["num_pos"] > 1
    # Both centers coincide at (28, 28). Only the smaller box owns this cell.
    assert cls[0].grad[0, 1, 3, 3] < 0 < cls[0].grad[0, 0, 3, 3]
    assert all(torch.count_nonzero(logits.grad[:, 2]) == 0 for logits in cls)


def test_dense_empty_image_and_exact_box():
    criterion = DenseDetectionLoss(num_classes=3)
    cls, box, cent = predictions()
    target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}
    loss, info = criterion(cls, box, cent, [target])
    assert loss.isfinite() and info["num_pos"] == 0
    loss.backward()
    assert all(torch.count_nonzero(v.grad) == 0 for v in box + cent)
    # A two-pixel box centered exactly on the first stride-eight grid point.
    target = {"boxes": torch.tensor([[3., 3., 5., 5.]]), "labels": torch.tensor([2])}
    _, info = criterion(cls, box, cent, [target])
    assert info["num_pos"] == 1 and info["det_box"] == 0


@pytest.mark.parametrize("dense", [False, True])
def test_regression_output_units(dense):
    head = DetectionHead(4, 3, dense_detection=dense)
    feats = {level: torch.zeros(1, 4, 2, 2) for level in LEVELS}
    for layer in head.box.values():
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.constant_(layer.bias, -1)
    _, boxes, _ = head(feats)
    for output, stride in zip(boxes, head.strides):
        expected = math.log1p(math.exp(-1)) * stride if dense else -1.
        torch.testing.assert_close(output, torch.full_like(output, expected))


@pytest.mark.parametrize("selection", ["map50", "map50-95"])
def test_validation_weights_sources_equally_and_respects_annotation_coverage(tmp_path, selection):
    # Two perfect pedestrian detections from one source, a missed car from the other.
    rect = torch.tensor([[0., 0., 12., 12.]])
    source_ids = ["pedestrian", "pedestrian", "vehicle"]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.detection = DetectionHead(4, 2, dense_detection=True)

        def forward(self, rgb, thermal):
            return dict(cls=None, box=None, cent=None)

    model = Model()
    model.detection.decode = lambda *args: [(rect, torch.tensor([1.]), torch.tensor([0])) for _ in source_ids]
    meta = [{"dataset": name, "annotated_classes": [int(name == "vehicle")]} for name in source_ids]
    batch = {"batch_size": 3, "boxes": [rect] * 3, "labels": [torch.tensor([c]) for c in (0, 0, 1)], "meta": meta}
    trainer = Trainer(model, [], [batch], None, None, lambda *args: {"loss": torch.tensor(1.)},
                      "cpu", str(tmp_path), {"dense_detection": True, "selection_metric": selection})
    scores = trainer._validate(1)
    assert (scores["pedestrian_map50"], scores["vehicle_map50"], scores["map50"]) == (1., 0., .5)
    if selection == "map50-95":
        assert scores["map50-95"] == pytest.approx(.5)
        assert trainer._update_best(scores, 1)
        model.detection.decode = lambda *args: [(rect * .8, torch.tensor([1.]), torch.tensor([0])) for _ in source_ids]
        weaker = trainer._validate(2)
        assert weaker["map50"] == .5
        assert weaker["map50-95"] == pytest.approx(.15)
        assert not trainer._update_best(weaker, 2)
    if trainer.writer:
        trainer.writer.close()


def test_validation_selection_scheduler_and_resume(tmp_path):
    metrics = [(0.1, 1.), (.2, 1.5), (.2, 1.4), (.19, 1.2), (.19, 1.3)]

    def make_trainer():
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=.5)
        trainer = Trainer(model, [0], [0], optimizer, scheduler, None, "cpu", str(tmp_path),
                          {"dense_detection": True, "selection_metric": "map50", "patience": 2})
        def train_epoch(epoch):
            optimizer.zero_grad()
            model.weight.sum().backward()
            optimizer.step()
            trainer.global_step += 1
            return {"loss": 1.}
        trainer._train_epoch = train_epoch
        trainer._validate = lambda epoch: dict(zip(("map50", "loss"), metrics[epoch - 1]))
        return trainer

    make_trainer().fit(2)
    last = tmp_path / "checkpoints/last.pt"
    best = last.with_name("best.pt")
    resumed = make_trainer()
    resumed.fit(20, str(last))
    assert (resumed.best_epoch, resumed.best_loss, resumed.best_metric) == (3, 1.4, .2)
    assert resumed.global_step == 5
    assert torch.load(best, weights_only=True)["epoch"] == 3
    end = torch.load(last, weights_only=True)
    assert end["epoch"] == 5 and end["optimizer"]["param_groups"][0]["lr"] == pytest.approx(.025)
    make_trainer().fit(20, str(last))
    assert torch.load(last, weights_only=True)["epoch"] == 5
    # Joint supervision selects by validation loss.
    resumed.select_by_ap = False
    resumed.best_metric = math.inf
    assert resumed._update_best({"loss": 1.}, 1)
    assert not resumed._update_best({"loss": 1.1}, 2)
