"""Custom collate_fn + DataLoader factory with DistributedSampler support.

num_workers defaults to 2 (Kaggle's 4 CPU cores). Works for single-GPU local
sanity runs and multi-GPU PyTorch DDP on Kaggle T4 x2.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler, WeightedRandomSampler


def iter_batches(loader, *, prefetch=False):
    """Overlap CPU decoding with training without multiprocessing or shared memory."""
    if not prefetch:
        yield from loader
        return

    # One reader preserves sampler order and the transform's per-epoch RNG stream.
    batches = iter(loader)
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(next, batches, None)
        while (batch := pending.result()) is not None:
            pending = reader.submit(next, batches, None)
            yield batch


def _first_shape(batch: List[Dict], key: str, default_channels: int):
    for b in batch:
        t = b.get(key)
        if t is not None and torch.is_tensor(t):
            return tuple(t.shape)
    return None


def collate_fn(batch: List[Dict]) -> Dict:
    """Collate a list of transformed samples into a batch.

    rgb/thermal are stacked (missing modality -> zeros). boxes/labels are kept
    as a list of 1-D tensors (variable per image). Metadata is kept as lists.
    """
    bs = len(batch)
    if bs == 0:
        return {"rgb": None, "thermal": None, "boxes": [], "labels": [], "meta": []}

    rgb_shape = _first_shape(batch, "rgb", 3)
    th_shape = _first_shape(batch, "thermal", 1)
    if rgb_shape is None:
        rgb_shape = (3, *th_shape[1:]) if th_shape else (3, 512, 512)
    if th_shape is None:
        th_shape = (1, *rgb_shape[1:])

    rgb = torch.zeros((bs,) + rgb_shape, dtype=torch.float32)
    thermal = torch.zeros((bs,) + th_shape, dtype=torch.float32)
    boxes: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    meta: List[Dict] = []

    for i, b in enumerate(batch):
        r = b.get("rgb")
        t = b.get("thermal")
        if r is not None and torch.is_tensor(r):
            rgb[i] = r
        if t is not None and torch.is_tensor(t):
            thermal[i] = t
        boxes.append(b.get("boxes", torch.zeros((0, 4), dtype=torch.float32)))
        labels.append(b.get("labels", torch.zeros((0,), dtype=torch.int64)))
        m = {k: b.get(k) for k in
             ("sample_id", "rgb_path", "thermal_path", "scene_condition",
              "dataset", "split", "sequence_id", "has_boxes", "has_mask", "annotated_classes",
              "weather", "visibility", "orig_size", "native_size", "thermal_is_tiff",
              "corruption_rgb", "corruption_thermal", "corruption_severity")}
        meta.append(m)

    masks = None
    if any(b.get("mask") is not None for b in batch):
        masks = torch.stack([b["mask"] if b.get("mask") is not None else
                             torch.full(rgb_shape[1:], 255, dtype=torch.long) for b in batch])

    return {
        "mask": masks,
        "rgb": rgb,
        "thermal": thermal,
        "boxes": boxes,
        "labels": labels,
        "meta": meta,
        "batch_size": bs,
    }


def sampling_weights(samples, mode):
    """Balance sources in expectation. Cap rare-class oversampling at fourfold."""
    sizes = Counter(s.dataset for s in samples)
    frequencies = Counter((s.dataset, label) for s in samples for label in set(s.labels))
    raw = []
    for sample in samples:
        weight = 1.
        if mode == "source-class":
            for label in set(sample.labels):
                frequency = frequencies[sample.dataset, label] / sizes[sample.dataset]
                weight = max(weight, min(4., math.sqrt(.1 / frequency)))
        raw.append(weight)
    totals = Counter()
    for sample, weight in zip(samples, raw):
        totals[sample.dataset] += weight
    return [weight / totals[sample.dataset] for sample, weight in zip(samples, raw)]


def make_dataloader(dataset, batch_size: int = 4, shuffle: bool = True,
                    num_workers: int = 2, distributed: bool = False,
                    seed: int = 42, drop_last: bool = None,
                    persistent_workers: bool = False, sampling="shuffle"):
    """Build a DataLoader for an RGBTBaseDataset.

    If `distributed`, uses DistributedSampler (Kaggle DDP). Otherwise uses
    RandomSampler (train) or SequentialSampler (val/test).
    """
    if drop_last is None:
        drop_last = (dataset.split == "train")

    if sampling != "shuffle":
        if distributed or not shuffle or dataset.split != "train":
            raise ValueError("Balanced sampling requires a single training process")
        weights = sampling_weights(dataset.base.samples, sampling)
        sampler = WeightedRandomSampler(weights, len(dataset), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    elif distributed:
        sampler = DistributedSampler(
            dataset, shuffle=shuffle, seed=seed, drop_last=drop_last)
    else:
        if shuffle:
            sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
        else:
            sampler = SequentialSampler(dataset)

    # num_workers=0 on Windows / when dataset opens PIL images lazily is safest;
    # default 2 matches Kaggle's 4 CPU cores.
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # sampler handles shuffling
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        # PyTorch 2.10 deprecates the device argument used by its pinning
        # worker. Leave pinning off until the supported baseline provides a
        # stable device-neutral API.
        pin_memory=False,
        drop_last=drop_last,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    return loader, sampler
