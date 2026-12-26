"""Regression checks for alignment, small targets and multi-source supervision."""
from io import BytesIO
import json
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from scripts import run_v2
from src.data.base_dataset import Sample
from src.data.dataloader import iter_batches, sampling_weights
from src.data.flir_dataset import _sequence_aware_split, development_fold
from src.data.fmb_dataset import FMBPairs
from src.data.registration import estimate_registration, Registration
from src.data.transforms import TransformPipeline
from src.engine.checkpoint import inference_model
from src.losses.multitask_loss import MultiTaskLoss
from src.models.adaptive_rgbt_model import build_model


def test_folds_partition_every_development_video_and_freeze_test():
    sizes = {f"video{i}": count for i, count in enumerate([208, 338, 226, 428, 411, 540, 565, 1033])}
    train, val, test = _sequence_aware_split(list(sizes))
    seen = set()
    for fold in range(3):
        training, validation = development_fold(train, val, sizes, fold)
        assert training.isdisjoint(validation)
        assert test.isdisjoint(training | validation)
        assert len(validation) >= 2 and validation.isdisjoint(seen)
        seen.update(validation)
    assert seen == train | val


def test_registration_uses_pixels_and_preserves_depth():
    rgb = np.zeros((160, 160), dtype=np.uint8)
    rgb[30:98, 50:75] = 193
    rgb[15:45, 100:140] = 92
    thermal = np.roll(rgb, 10, axis=1).astype(np.uint16) * 67 + 7200
    visible = Image.fromarray(rgb).convert("RGB")
    infrared = Image.fromarray(thermal)
    registration = estimate_registration(visible, infrared, 160)
    assert registration.dx == pytest.approx(-10, abs=1)
    corrected = np.asarray(registration.warp(infrared, 7200))
    assert corrected.dtype == np.uint16
    assert corrected[40, 51] == 193 * 67 + 7200
    assert estimate_registration(visible, Image.new("L", (160, 160)), 160) == Registration()


def test_zoom_and_flip_keep_mask_and_box_in_sync():
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[35:75, 35:85] = 3
    item = dict(rgb=Image.fromarray(mask).convert("RGB"), thermal=Image.fromarray(mask),
                mask=Image.fromarray(mask), labels=[2], boxes_xyxy=[[35, 35, 85, 75]], weather="clear")
    transformed = TransformPipeline(128, "train", hflip_prob=1., geometric=True, seed=4)(item)
    ys, xs = torch.where(transformed["mask"] == 3)
    assert transformed["boxes"][0].tolist() == pytest.approx(
        [xs.min().item(), ys.min().item(), xs.max().item()+1, ys.max().item()+1], abs=1)
    assert transformed["labels"].tolist() == [2]


@pytest.mark.parametrize("width", [64, 96], ids=["zoom", "letterbox-and-zoom"])
def test_thermal_zoom_preserves_16_bit_values_on_pillow_10(monkeypatch, width):
    # Reproduce the workstation's Pillow 10.4 restriction on newer builds too.
    resize = Image.Image.resize

    def legacy_resize(image, size, resample=None, *args, **kwargs):
        if image.mode.startswith("I;16") and image.size != size and resample == Image.Resampling.BILINEAR:
            raise ValueError("image has wrong mode")
        return resize(image, size, resample, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", legacy_resize)
    pixels = np.full((48, width), 32769, dtype=np.uint16)
    pixels[:, :width // 3] = 0
    pixels[:, 2 * width // 3:] = 65535
    transform = TransformPipeline(64, "train", thermal_mean=0., thermal_std=1.,
                                  geometric=True, hflip_prob=1., seed=4)
    item = transform(dict(thermal=Image.fromarray(pixels), labels=[], weather="clear"))
    thermal = item["thermal"]
    assert thermal.shape == (1, 64, 64)
    counts = (thermal[0, 32] * 65535).round().int()
    assert counts[[10, 32, 54]].tolist() == [65535, 32769, 0]
    assert ((counts > 32769) & (counts < 65535)).any()


def test_rare_frames_upweighted_with_equal_total_source_weight():
    samples = [Sample(str(i), "", "", labels=[0], dataset="flir") for i in range(30)]
    samples.append(Sample("rare", "", "", labels=[10], dataset="flir"))
    samples.append(Sample("kaist", "", "", labels=[], dataset="kaist"))
    weights = sampling_weights(samples, "source-class")
    assert sum(weights[:-1]) == pytest.approx(weights[-1])
    assert weights[0] < weights[-2] <= 4 * weights[0]


@pytest.mark.parametrize("loss", ["iou", "diou", "giou"])
def test_p2_supervises_tiny_box_and_masks_semantic_only_images(loss):
    cls = [torch.zeros(2, 2, n, n, requires_grad=True) for n in (8, 4, 2, 1)]
    box = [torch.ones(2, 4, n, n, requires_grad=True) for n in (8, 4, 2, 1)]
    cent = [torch.zeros(2, 1, n, n) for n in (8, 4, 2, 1)]
    targets = [dict(boxes=torch.tensor([[4., 4., 8., 8.]]), labels=torch.tensor([1])),
               dict(boxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.long), annotated_classes=[])]
    criterion = MultiTaskLoss(num_classes=2, dense_detection=True, p2=True, box_loss=loss)
    value, info = criterion.det(cls, box, cent, targets)
    assert info["num_pos"] == 1
    value.backward()
    assert box[0].grad[0].abs().sum() > 0
    assert all(torch.isfinite(x.grad).all() and not x.grad[1].any() for x in cls)


def test_fmb_native_ids_split_and_detection_mask(tmp_path):
    with ZipFile(tmp_path / "train.zip", "w") as bundle:
        for index in range(10):
            for source, mode, value in (("Visible", "RGB", 240), ("Infrared", "L", 51), ("Label", "L", 14)):
                encoded = BytesIO()
                Image.new(mode, (10, 10), value).save(encoded, format="PNG")
                bundle.writestr(f"train/{source}/{index}.png", encoded.getvalue())
    train, val = (FMBPairs(tmp_path, split) for split in ("train", "val"))
    assert {s.sample_id for s in train.samples}.isdisjoint(s.sample_id for s in val.samples)
    assert len(train) + len(val) == 10
    assert train[0]["annotated_classes"] == []
    assert val[0]["mask"].getextrema() == (14, 14)


def test_p2_joint_checkpoint_round_trip(tmp_path):
    model = build_model("E6", pretrained=False, fpn_channels=16, dense_detection=True,
                        p2=True, enable_seg_head=True, seg_classes=15, num_conditions=7).eval()
    path = tmp_path / "joint.pt"
    torch.save({"config": dict(exp="E6", dense_detection=True, p2=True), "model": model.state_dict()}, path)
    restored, _ = inference_model(path)
    with torch.no_grad():
        output = restored(torch.rand(1, 3, 128, 128), torch.rand(1, 1, 128, 128))
    assert restored.detection.strides == [4, 8, 16, 32]
    assert output["cls"][0].shape[-2:] == (32, 32)
    assert output["seg"].shape == (1, 15, 128, 128)
    assert output["cond_logits"].shape == (1, 7)


@pytest.mark.parametrize("stage, variant", [("matched", "E5"), ("references", "yolo-rgb")])
def test_study_holdout_only_scores_completed_validation_winners(tmp_path, monkeypatch, stage, variant):
    commands = []

    def fake_run(script, *args):
        commands.append((script, args))
        out = args[args.index("--output-dir") + 1]
        if script == "compare_detectors":
            out /= variant
        if script == "train" or "--validation-only" in args:
            trial = out / variant if script == "train" else out
            (trial / "checkpoints").mkdir(parents=True)
            (trial / "checkpoints/best.pt").touch()
        if script != "train":
            split = "test" if "--test-only" in args or "test" in args else "val"
            out.mkdir(parents=True, exist_ok=True)
            result = dict.fromkeys(run_v2.METRICS, .5)
            result["num_images"] = 10
            (out / f"flir_{split}_metrics.json").write_text(json.dumps(result))

    monkeypatch.setattr(run_v2, "run", fake_run)
    argv = ["run_v2", stage, "--seeds", "42", "--variants", variant, "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--split", "test"])
    with pytest.raises(SystemExit):
        run_v2.main()
    assert not commands
    monkeypatch.setattr(sys, "argv", argv)
    run_v2.main()
    assert all("test" not in args and "--test-only" not in args for _, args in commands)
    first = commands[0][1]
    if stage == "matched":
        assert first[first.index("--accum-steps") + 1] == 8
    else:
        assert "--accum-steps" not in first
    assert "--prefetch" not in first
    commands.clear()
    monkeypatch.setattr(sys, "argv", argv + ["--split", "test"])
    run_v2.main()
    assert len(commands) == 1
    script, args = commands[0]
    if stage == "matched":
        assert script == "evaluate" and "test" in args
    else:
        assert script == "compare_detectors" and "--test-only" in args
    for split, path in [("val", "summary.json"), ("test", "test/summary.json")]:
        assert json.loads((tmp_path / stage / path).read_text())["runs"][0]["split"] == split


def test_class_coverage_and_unseen_metrics():
    from src.data.class_mapping import class_coverage
    from src.metrics.detection_metrics import coverage_metrics

    counts = class_coverage([
        Sample("a", "", "", labels=[0, 0, 2], dataset="flir"),
        Sample("b", "", "", labels=[0], dataset="fmb", has_boxes=False),
    ])
    assert counts["flir"]["0"] == 2 and counts["flir"]["6"] == 0
    assert sum(counts["fmb"].values()) == 0
    truth = [dict(boxes=torch.tensor([[0., 0., 10., 10.], [20., 20., 30., 30.]]),
                  labels=torch.tensor([0, 6]))]
    pred = [dict(boxes=truth[0]["boxes"][:1], labels=torch.tensor([0]),
                 scores=torch.tensor([.9]))]
    result = coverage_metrics(pred, truth, counts["flir"], [0, 2, 6])
    assert result["trained_classes"]["map@0.5"] == 1.
    assert result["trained_classes"]["fn"] == 0
    assert result["unseen_classes"]["map@0.5"] == 0.
    assert result["unseen_classes"]["fn"] == 1
    empty = coverage_metrics(pred, truth, counts["flir"], [0])
    assert empty["unseen_classes"]["map@0.5"] is None


def test_fold_runner_accepts_isolated_geometry_and_p2(tmp_path, monkeypatch):
    commands = []

    def fake_run(script, *args):
        commands.append((script, args))
        out = args[args.index("--output-dir") + 1]
        if script == "train":
            checkpoint = out / "E6/checkpoints/best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
        else:
            out.mkdir(parents=True, exist_ok=True)
            result = dict.fromkeys(run_v2.METRICS, .5)
            result["num_images"] = 10
            (out / "flir_val_metrics.json").write_text(json.dumps(result))

    monkeypatch.setattr(run_v2, "run", fake_run)
    argv = [
        "run_v2", "folds", "--seeds", "42", "--variants", "control", "geometry", "p2",
        "--output-dir", str(tmp_path), "--batch-size", "8", "--accum-steps", "2", "--prefetch"]
    monkeypatch.setattr(sys, "argv", argv)
    run_v2.main()
    training = [args for script, args in commands if script == "train"]
    assert len(training) == 9
    for script, args in commands:
        assert args[args.index("--batch-size") + 1] == 8
        assert args[args.index("--num-workers") + 1] == 0
        if script == "train":
            assert args[args.index("--accum-steps") + 1] == 2
            assert "--prefetch" in args
        else:
            assert "--accum-steps" not in args and "--prefetch" not in args
    assert sum("--geometric" in args for args in training) == 3
    assert sum("--p2" in args for args in training) == 3
    assert all(not ("--p2" in args and "--geometric" in args) for args in training)
    assert all("test" not in args for _, args in commands)
    assert {args[args.index("--flir-fold") + 1] for args in training} == {0, 1, 2}
    completed = len(commands)
    run_v2.main()
    for changed in (argv[:-1], argv[:-2] + ["4", "--prefetch"]):
        monkeypatch.setattr(sys, "argv", changed)
        with pytest.raises(SystemExit):
            run_v2.main()
    assert len(commands) == completed


def test_prefetch_preserves_order_and_surfaces_reader_errors():
    def batches():
        yield from range(3)
        raise ValueError("invalid thermal frame")

    reader = iter_batches(batches(), prefetch=True)
    assert [next(reader) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(ValueError, match="invalid thermal frame"):
        next(reader)
    assert list(iter_batches([], prefetch=True)) == []


def test_yolo_stride_probe_uses_requested_device(monkeypatch, tmp_path):
    pytest.importorskip("ultralytics")
    from scripts import compare_detectors
    from src.models import comparison

    # The meta device lets CPU-only hosts check placement before the first convolution.
    class ProbeReached(Exception):
        pass

    def check_probe(detector, image):
        assert image.device.type == "meta"
        assert next(detector.parameters()).device == image.device
        raise ProbeReached

    monkeypatch.setattr(comparison.DetectionModel, "forward", check_probe)
    monkeypatch.setattr(sys, "argv", [
        "compare_detectors", "--method", "yolo-rgb", "--device", "meta",
        "--output-dir", str(tmp_path), "--validation-only",
    ])
    original = torch.empty(0).device
    with pytest.raises(ProbeReached):
        compare_detectors.main()
    assert torch.empty(0).device == original


def test_yolo11s_transfers_both_modalities_and_replaces_coco_classes(monkeypatch, tmp_path):
    pytest.importorskip("ultralytics")
    from src.models import comparison

    invalid = tmp_path / "wrong.pt"
    invalid.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="official YOLO11s"):
        comparison.load_yolo11s(invalid)

    # An offline 80-class fixture exercises shape matching without downloading weights.
    source = comparison.DetectionModel("yolo11s.yaml", nc=80, verbose=False)
    monkeypatch.setattr(comparison, "load_yolo11s", lambda path: source)
    paired = comparison.ComparisonDetector("yolo-late", weights="fixture.pt")
    rgb, thermal = paired.detectors
    first = source.model[0].conv.weight
    torch.testing.assert_close(rgb.model[0].conv.weight, first)
    torch.testing.assert_close(thermal.model[0].conv.weight, first.sum(1, keepdim=True))
    for branch in paired.detectors:
        assert branch.model[-1].nc == 15
        torch.testing.assert_close(branch.model[1].conv.weight, source.model[1].conv.weight)
    images = paired.inputs(torch.zeros(1, 3, 1, 3), torch.tensor([[[[-2., 0., 2.]]]]))
    torch.testing.assert_close(images[0], paired.rgb_mean.expand_as(images[0]))
    torch.testing.assert_close(images[1], torch.tensor([[[[0., .5, 1.]]]]))


def test_yolo11s_mid_fusion_starts_at_equal_weight(monkeypatch):
    pytest.importorskip("ultralytics")
    from src.models import comparison

    source = comparison.DetectionModel("yolo11s.yaml", nc=80, verbose=False)
    monkeypatch.setattr(comparison, "load_yolo11s", lambda path: source)
    model = comparison.ComparisonDetector("yolo-mid", weights="fixture.pt").eval()
    stem = model.detectors[0].model[2]
    with torch.no_grad():
        paired = torch.rand(2, 4, 64, 64)
        rgb = stem.rgb(paired[:, :3])
        thermal = stem.thermal(paired[:, 3:].expand(-1, 3, -1, -1))
        torch.testing.assert_close(stem(paired), (rgb + thermal) / 2)
    assert stem.rgb[0].conv.weight.data_ptr() != stem.thermal[0].conv.weight.data_ptr()
