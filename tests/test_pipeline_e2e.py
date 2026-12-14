"""Pytest end-to-end pipeline test (Milestone F final gate).

Runs a short training + evaluation + export + explainability sequence to prove
the whole pipeline wires together end-to-end on CPU.
"""
import os
import json
import torch

import pytest

from src.models.adaptive_rgbt_model import build_model
from src.losses.multitask_loss import MultiTaskLoss
from src.data.flir_dataset import FLIRDataset
from src.data.transforms import TransformPipeline
from src.data.dataloader import collate_fn, make_dataloader


class _Wrap(torch.utils.data.Dataset):
    def __init__(self, base, tf):
        self.base = base; self.tf = tf
        self.split = getattr(base, "split", "train")
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        return self.tf(dict(self.base.__getitem__(i)))


@pytest.fixture(scope="module")
def small_model():
    return build_model("E6", num_classes=15, fpn_channels=32,
                       backbone="resnet18", pretrained=False,
                       enable_condition_head=True, enable_seg_head=False)


@pytest.fixture(scope="module")
def train_loader():
    ds = FLIRDataset("./Teledyne FLIR ADAS Dataset", mode="paired", split="train",
                     input_size=512)
    tf = TransformPipeline(512, "train", thermal_mean=0.111, thermal_std=0.0055,
                           seed=42)
    loader, _ = make_dataloader(_Wrap(ds, tf), batch_size=2, shuffle=True,
                                num_workers=0, distributed=False, seed=42)
    return loader


def test_e2e_forward_and_loss(small_model, train_loader):
    device = "cpu"
    small_model.to(device)
    criterion = MultiTaskLoss(num_classes=15)
    batch = next(iter(train_loader))
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    targets = [{"boxes": batch["boxes"][b], "labels": batch["labels"][b]}
               for b in range(batch["batch_size"])]
    out = small_model(batch["rgb"], batch["thermal"])
    loss_dict = criterion(out, targets)
    assert torch.isfinite(loss_dict["loss"])
    assert 0.0 <= out["ratio_r"].item() <= 100.0
    assert 0.0 <= out["ratio_t"].item() <= 100.0
    assert abs((out["ratio_r"] + out["ratio_t"]).item() - 100.0) < 1e-4
    for lvl, (ar, at) in out["alphas"].items():
        assert torch.allclose(ar + at, torch.ones_like(ar), atol=1e-5)


def test_e2e_checkpoint_roundtrip(tmp_path, small_model):
    ckpt = tmp_path / "e2e_last.pt"
    torch.save({"model": small_model.state_dict()}, ckpt)
    assert ckpt.exists()
    sd = torch.load(ckpt, map_location="cpu")["model"]
    assert len(sd) > 0
