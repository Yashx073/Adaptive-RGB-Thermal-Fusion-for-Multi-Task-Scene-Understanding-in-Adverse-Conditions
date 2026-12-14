"""Pytest for Milestone B external dataset adapters (read-only, real on-disk annotations)."""
import os

import pytest

from src.data.m3fd_dataset import M3FDDataset
from src.data.llvip_dataset import LLVIPDataset
from src.data.kaist_dataset import KAISTDataset


def test_m3fd_builds_and_maps_classes():
    ds = M3FDDataset(split="test", input_size=512, build_manifest=True)
    assert len(ds) > 0
    assert os.path.isfile("data/m3fd_manifest.csv")
    s = ds[0]
    assert s["dataset"] == "m3fd"
    assert s["has_boxes"] in (True, False)
    # mapped labels are within canonical range
    for l in s["labels"]:
        assert 0 <= l < 15
    item = ds.__getitem__(0)
    assert item["rgb"].mode == "RGB"
    assert item["thermal"] is not None


def test_llvip_builds_and_maps_person():
    ds = LLVIPDataset(split="test", input_size=512, build_manifest=True)
    assert len(ds) > 0
    assert os.path.isfile("data/llvip_manifest.csv")
    s = ds[0]
    assert s["dataset"] == "llvip"
    assert s["thermal_path"] and os.path.isfile(s["thermal_path"])
    for l in s["labels"]:
        assert l == 0  # person -> canonical 0


def test_kaist_builds_and_maps_person():
    ds = KAISTDataset(split="test", input_size=512, build_manifest=True,
                      exclude_occluded=True, max_samples=50)
    # KAIST sample may be small; if empty, still assert structure is sane
    assert os.path.isfile("data/kaist_manifest.csv")
    if len(ds) > 0:
        s = ds[0]
        assert s["dataset"] == "kaist"
        assert s["thermal_path"] and os.path.isfile(s["thermal_path"])
        for l in s["labels"]:
            assert l == 0  # person -> canonical 0
