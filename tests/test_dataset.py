"""Pytest for Milestone B data layer: FLIR dataset + transforms + dataloader."""
import csv
import json
import os

import pytest
import torch
from PIL import Image

from src.data.flir_dataset import FLIRDataset, _sequence_aware_split
from src.data.transforms import TransformPipeline
from src.data.dataloader import collate_fn, make_dataloader

FLIR_ROOT = "./Teledyne FLIR ADAS Dataset"
STATS = "data/thermal_stats.json"
SPLITS = "data/flir_paired_splits.csv"


@pytest.fixture
def paired_ds(tmp_path):
    return FLIRDataset(FLIR_ROOT, mode="paired", split="train", input_size=512,
                       paired_splits_csv=str(tmp_path / "flir_paired_splits.csv"))


def test_thermal_stats_exist():
    assert os.path.isfile(STATS), "data/thermal_stats.json missing"
    with open(STATS) as f:
        s = json.load(f)
    assert "mean" in s and "std" in s and s["std"] > 0


def test_sequence_aware_split_no_overlap():
    ids = [f"v{i:03d}" for i in range(20)]
    tr, va, te = _sequence_aware_split(ids, seed=7)
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert tr | va | te == set(ids)


def test_paired_splits_written(paired_ds):
    assert len(paired_ds) > 0, "paired train split empty"
    split_path = paired_ds.paired_splits_csv
    assert os.path.isfile(split_path), "flir_paired_splits.csv not written"
    with open(paired_ds.paired_splits_csv) as f:
        rows = list(csv.DictReader(f))
    splits = {r["split"] for r in rows}
    assert {"train", "val", "test"} <= splits
    by_split = {}
    for r in rows:
        by_split.setdefault(r["split"], set()).add(r["video_id"])
    vids = {s: set(v) for s, v in by_split.items()}
    assert vids["train"].isdisjoint(vids["val"])
    assert vids["train"].isdisjoint(vids["test"])
    assert vids["val"].isdisjoint(vids["test"])


def test_paired_getitem_shapes_and_boxes(paired_ds):
    sample = paired_ds[0]
    assert set(sample.keys()) >= {"sample_id", "rgb_path", "thermal_path",
                                   "boxes_xyxy", "labels", "scene_condition",
                                   "dataset", "split", "sequence_id",
                                   "has_boxes", "has_mask", "thermal_is_tiff",
                                   "native_size"}
    assert sample["dataset"] == "flir"
    assert sample["split"] == "train"
    assert sample["sequence_id"] is not None
    assert sample["native_size"] is not None
    for b in sample["boxes_xyxy"]:
        assert b[2] > b[0] and b[3] > b[1]
    assert sample["thermal_path"] and os.path.isfile(sample["thermal_path"])
    assert os.path.isfile(sample["rgb_path"])


def test_paired_getitem_loads_images(paired_ds):
    item = paired_ds.__getitem__(0)
    assert item["rgb"] is not None and item["thermal"] is not None
    assert item["rgb"].mode == "RGB"
    assert item["orig_size"] is not None


def test_rgb_only_and_thermal_only_modes():
    ds_r = FLIRDataset(FLIR_ROOT, mode="rgb_only", split="train", input_size=512)
    assert {s.split for s in ds_r.samples} == {"train"}
    assert len(ds_r) > 0
    s = ds_r[0]
    assert s["rgb_path"] and not s["thermal_path"]
    item = ds_r.__getitem__(0)
    assert item["rgb"] is not None and item["thermal"] is None

    ds_t = FLIRDataset(FLIR_ROOT, mode="thermal_only", split="train", input_size=512)
    assert {s.split for s in ds_t.samples} == {"train"}
    assert len(ds_t) > 0
    s = ds_t[0]
    assert s["thermal_path"] and not s["rgb_path"]
    assert s["thermal_is_tiff"] is True
    item = ds_t.__getitem__(0)
    assert item["rgb"] is None and item["thermal"] is not None


def test_transform_pipeline_shapes_and_boxes(paired_ds):
    tf_train = TransformPipeline(input_size=512, split="train",
                                 thermal_mean=0.111, thermal_std=0.0055, seed=123)
    tf_eval = TransformPipeline(input_size=512, split="val",
                                thermal_mean=0.111, thermal_std=0.0055, seed=123)
    raw = paired_ds.__getitem__(2)
    a = tf_train(dict(raw))
    b = tf_eval(dict(raw))
    assert a["rgb"].shape == (3, 512, 512)
    assert a["thermal"].shape == (1, 512, 512)
    assert b["rgb"].shape == (3, 512, 512)
    assert b["thermal"].shape == (1, 512, 512)
    assert torch.isfinite(a["rgb"]).all() and torch.isfinite(a["thermal"]).all()
    if a["boxes"].numel():
        assert (a["boxes"] >= 0).all() and (a["boxes"] <= 512).all()
    b2 = tf_eval(dict(raw))
    assert torch.equal(b["rgb"], b2["rgb"])


def test_collate_fn_stacking(paired_ds):
    tf = TransformPipeline(input_size=512, split="train",
                           thermal_mean=0.111, thermal_std=0.0055, seed=1)
    batch = [tf(dict(paired_ds.__getitem__(i))) for i in range(3)]
    out = collate_fn(batch)
    assert out["rgb"].shape == (3, 3, 512, 512)
    assert out["thermal"].shape == (3, 1, 512, 512)
    assert len(out["boxes"]) == 3 and len(out["labels"]) == 3
    assert len(out["meta"]) == 3


def test_make_dataloader(paired_ds):
    loader, sampler = make_dataloader(paired_ds, batch_size=2, shuffle=True,
                                      num_workers=0, distributed=False)
    batch = next(iter(loader))
    assert batch["rgb"].shape[0] == 2
    assert batch["thermal"].shape[0] == 2
