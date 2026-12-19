from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest
from PIL import Image
import torch
import yaml

import train_model
from scripts.kaggle_train import command, EXPS, MARKERS, resolve_roots, zip_artifacts
from src.data.corruptions import corrupt_thermal
from src.data.dataloader import collate_fn
from src.data.transforms import TransformPipeline
from src.metrics.detection_metrics import copy_detection_target, evaluate_detections, precision_recall_f1
from src.metrics.calibration_metrics import ece
from src.engine.checkpoint import (checkpoint_provenance, export_project_model,
                                   inference_model, write_result_provenance)
from src.models.adaptive_rgbt_model import build_model


def test_thermal_only_coordinates_and_display_range():
    sample = {"rgb": None, "thermal": Image.new("L", (100, 50), 128),
              "boxes_xyxy": [[10, 10, 80, 40]], "labels": [2]}
    item = TransformPipeline(200, "val", thermal_mean=.11, thermal_std=.005)(sample)
    assert item["boxes"].tolist() == [[20., 70., 160., 130.]]
    assert item["thermal"].abs().max() < .01
    assert collate_fn([item])["rgb"].shape == (1, 3, 200, 200)


def test_thermal_corruption_preserves_precision_and_severity():
    raw = Image.fromarray(np.arange(4096, dtype=np.uint16).reshape(64, 64))
    low, _ = corrupt_thermal(raw, "contrast_compress", "low")
    high, _ = corrupt_thermal(raw, "contrast_compress", "high")
    assert np.unique(high).size > 256
    assert np.asarray(high).std() < np.asarray(low).std()


def test_calibration_and_class_aware_matching():
    boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]])
    labels = torch.tensor([0, 2])
    gt = [{"boxes": boxes, "labels": labels}]
    pred = [{"boxes": boxes, "labels": labels.flip(0), "scores": torch.tensor([.8, .9])}]
    assert precision_recall_f1(pred, gt, 15)["tp"] == 2
    metrics = evaluate_detections(pred, gt, 15, np.linspace(.5, .95, 10))
    assert metrics["map@0.5:0.95"] == pytest.approx(1.)
    assert metrics["per_class_ap"][1]["ap@0.5"] is None
    assert ece([0., .5, 1.], [1, 1, 1], [1, 0, 1], n_bins=2) == pytest.approx(.5)


def test_metric_targets_release_worker_storage():
    boxes = torch.tensor([[0., 1., 10., 12.]]).share_memory_()
    labels = torch.tensor([2]).share_memory_()
    target = copy_detection_target(boxes, labels)
    for key, original in (("boxes", boxes), ("labels", labels)):
        torch.testing.assert_close(target[key], original)
        assert not target[key].is_shared()


@pytest.mark.parametrize("workers", ["0", "3"])
def test_workstation_forwards_worker_count_to_llvip(tmp_path, monkeypatch, workers):
    commands = []
    monkeypatch.setattr(sys, "argv", ["train_model.py", "--training-data", "m3fd",
                                     "--output-dir", str(tmp_path), "--llvip-root", "datasets/LLVIP",
                                     "--num-workers", workers])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "test GPU")
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr("src.engine.checkpoint.export_project_model", lambda *args: None)
    train_model.main()
    train, evaluate = commands
    assert "scripts/evaluate.py" in evaluate
    assert evaluate[evaluate.index("--checkpoint") + 1] == str(tmp_path / "project_model.pt")
    for cmd in (train, evaluate):
        assert cmd[cmd.index("--num-workers") + 1] == workers


def test_launcher_dispatch_and_zip(tmp_path):
    config = yaml.safe_load(Path("configs/kaggle_t4x2.yaml").read_text())
    config["hardware"]["num_workers"] = 0
    roots = yaml.safe_load(Path("configs/dataset.yaml").read_text())["local"]
    for exp in EXPS:
        cmd = command(exp, roots, tmp_path, config, 2, 3600)
        assert cmd[cmd.index("--num-workers") + 1] == "0"
        if int(exp[1:]) <= 6:
            assert cmd[cmd.index("--nproc_per_node=2") + 1] == "scripts/train.py"
            assert "--local-rank" not in cmd and "--m3fd-root" not in cmd
            assert "--dense-detection" in cmd
        else:
            assert "scripts/train.py" not in cmd and "--checkpoint" in cmd
    with pytest.raises(ValueError):
        zip_artifacts(tmp_path, "E7")
    (tmp_path / "E7").mkdir()
    (tmp_path / "E7/sweep.csv").write_text("setting\n")
    with zipfile.ZipFile(zip_artifacts(tmp_path, "E7")) as bundle:
        assert bundle.namelist() == ["E7/sweep.csv"]
        assert bundle.testzip() is None


@pytest.mark.parametrize("dense", [False, True])
def test_checkpoint_inference_uses_saved_architecture(tmp_path, dense):
    model = build_model("E4", fpn_channels=16, fixed_ratio=.25, enable_condition_head=False,
                        dense_detection=dense, pretrained=False)
    path = tmp_path / "best.pt"
    config = {"exp": "E4", "fixed_ratio": .25}
    if dense:
        config["dense_detection"] = True
    torch.save({"model": model.state_dict(), "config": config}, path)
    restored, _ = inference_model(path)
    assert restored.detection.dense_detection == dense
    assert restored.experiment == "E4" and restored.fusion.fixed_ratio == .25
    assert not restored.enable_condition_head
    with pytest.raises(ValueError, match="checkpoint is E4"):
        inference_model(path, "E6")


def test_kaggle_dataset_mount_and_explicit_paths(tmp_path):
    defaults = {name: tmp_path / "defaults" / name for name in MARKERS}
    mount = tmp_path / "input"
    upload = mount / "flir-upload"
    root = upload / "FLIR_ADAS_v2"
    (root / MARKERS["flir"]).mkdir(parents=True)
    for override in ("", str(upload), str(root)):
        assert resolve_roots(defaults, {"flir": override}, mount)["flir"] == root
    with pytest.raises(FileNotFoundError, match="Attach the extracted"):
        resolve_roots(defaults, {"flir": str(mount / "typo")}, mount)
    (upload / "second-copy" / MARKERS["flir"]).mkdir(parents=True)
    with pytest.raises(ValueError, match="FLIR_DIR"):
        resolve_roots(defaults, {"flir": str(upload)}, mount)
    assert resolve_roots(defaults, {"flir": str(root)}, mount)["flir"] == root


def test_export_e6_model_for_inference(tmp_path):
    best = tmp_path / "best.pt"
    model = tmp_path / "project_model.pt"
    state = {"model": {"module.weight": torch.tensor([2.])}, "config": {"exp": "E6"},
             "epoch": 4, "best_metric": .125, "optimizer": {"unused": 1}}
    torch.save(state, best)
    export_project_model(best, model)
    exported = torch.load(model, weights_only=True)
    assert set(exported) == {"model", "config", "epoch", "best_metric", "provenance", "canonical_checkpoint"}
    assert set(exported["model"]) == {"weight"}
    assert exported["config"]["exported_for_inference"] is True
    assert exported["config"]["canonical_checkpoint"] is True
    assert exported["canonical_checkpoint"] is True
    assert exported["provenance"]["taxonomy_version"] == "flir-active-15-v1"
    torch.testing.assert_close(exported["model"]["weight"], state["model"]["module.weight"])
    assert exported["config"]["exp"] == state["config"]["exp"]
    for key in ("epoch", "best_metric"):
        assert exported[key] == state[key]
    state["config"]["exp"] = "E5"
    torch.save(state, best)
    with pytest.raises(ValueError, match="E6"):
        export_project_model(best, model)


def test_provenance_records_reproducibility_fields(tmp_path):
    config = {
        "dataset": "m3fd",
        "input_size": 640,
        "batch_size": 2,
        "accum_steps": 8,
        "epochs": 20,
        "max_batches": None,
        "thermal_normalization": "by_bit_depth",
        "device": "cuda",
        "time_budget_hours": 11.2,
        "patience": 25,
        "selection_metric": "map50",
        "split_counts": {"train": {"m3fd": 2940}, "val": {"m3fd": 630}},
        "split_definitions": {"m3fd": "sorted filename split at 70/15/15"},
        "seed": 42,
    }
    provenance = checkpoint_provenance(config, 42)
    required = {
        "source_commit", "taxonomy_version", "seed", "input_size", "batch_size",
        "accum_steps", "split_counts", "split_definitions", "thermal_normalization",
        "training_budget", "hardware",
    }
    assert required <= set(provenance)
    written = write_result_provenance(tmp_path, {**config, "provenance": provenance})
    assert written == provenance
    assert (tmp_path / "provenance.json").is_file()


def test_onnx_export_matches_pytorch_when_runtime_is_installed(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    output = tmp_path / "e6.onnx"
    subprocess.run([
        sys.executable, "scripts/export_onnx.py", "--device", "cpu",
        "--input-size", "128", "--output", str(output),
    ], check=True)
    assert output.is_file() and output.stat().st_size > 0
