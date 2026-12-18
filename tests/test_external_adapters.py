"""Pytest for Milestone B external dataset adapters (read-only, real on-disk annotations)."""
import os

import pytest

from src.data.m3fd_dataset import M3FDDataset
from src.data.llvip_dataset import LLVIPDataset
from src.data.kaist_dataset import KAISTDataset
from src.data.flir_dataset import FLIRDataset


def test_m3fd_builds_and_maps_classes(tmp_path):
    ds = M3FDDataset(split="test", input_size=512, build_manifest=True,
                     manifest_out=str(tmp_path / "m3fd.csv"))
    assert len(ds) > 0
    assert os.path.isfile(tmp_path / "m3fd.csv")
    s = ds[0]
    assert s["dataset"] == "m3fd"
    assert s["has_boxes"] in (True, False)
    # mapped labels are within canonical range
    for l in s["labels"]:
        assert 0 <= l < 15
    item = ds.__getitem__(0)
    assert item["rgb"].mode == "RGB"
    assert item["thermal"] is not None


def test_llvip_builds_and_maps_person(tmp_path):
    ds = LLVIPDataset(split="test", input_size=512, build_manifest=True,
                      manifest_out=str(tmp_path / "llvip.csv"))
    assert len(ds) > 0
    assert os.path.isfile(tmp_path / "llvip.csv")
    s = ds[0]
    assert s["dataset"] == "llvip"
    assert s["thermal_path"] and os.path.isfile(s["thermal_path"])
    for l in s["labels"]:
        assert l == 0  # person -> canonical 0


def test_kaist_builds_and_maps_person(tmp_path):
    ds = KAISTDataset(split="test", input_size=512, build_manifest=True,
                      exclude_occluded=True, imageset="test-all-20",
                      manifest_out=str(tmp_path / "kaist.csv"))
    assert len(ds) == 2252
    assert os.path.isfile(tmp_path / "kaist.csv")
    if len(ds) > 0:
        s = ds[0]
        assert s["dataset"] == "kaist"
        assert s["thermal_path"] and os.path.isfile(s["thermal_path"])
        for l in s["labels"]:
            assert l == 0  # person -> canonical 0


def test_direct_training_adapter_split_counts():
    flir_counts = {
        split: len(FLIRDataset("Teledyne FLIR ADAS Dataset", mode="paired", split=split,
                               paired_splits_csv="data/flir_paired_splits.csv"))
        for split in ("train", "val", "test")
    }
    assert flir_counts == {"train": 3185, "val": 338, "test": 226}

    m3fd_counts = {
        split: len(M3FDDataset(split=split, build_manifest=False))
        for split in ("train", "val", "test")
    }
    assert m3fd_counts == {"train": 2940, "val": 630, "test": 630}

    kaist_counts = {
        split: len(KAISTDataset(split=split, build_manifest=False, partition_train=True))
        for split in ("train", "val")
    }
    assert kaist_counts == {"train": 2147, "val": 353}
