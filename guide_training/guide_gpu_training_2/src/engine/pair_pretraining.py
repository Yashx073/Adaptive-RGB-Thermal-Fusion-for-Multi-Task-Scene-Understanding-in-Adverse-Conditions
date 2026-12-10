"""Self-supervised alignment of the two encoders before supervised detection."""
import hashlib
from itertools import chain, islice
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from src.data.dataloader import collate_fn
from src.data.visual_pairs import VisualPairs


def pretrain_encoders(model, roots, transform, device, epochs, batch_size, lr, seed, max_batches=None):
    sources = []
    seen = set()
    for name, root in roots.items():
        ds = VisualPairs(name, root, split="train")
        indices = []
        for index, sample in enumerate(ds.samples):
            # Some RoadScene filenames contain byte-identical pairs.
            signature = tuple(hashlib.sha256(Path(p).read_bytes()).digest() for p in (sample.rgb_path, sample.thermal_path))
            if signature not in seen:
                seen.add(signature)
                indices.append(index)
        sources.append(Subset(ds, indices))
        print(f"Unlabeled {name} pretraining: {len(indices)} distinct pairs", flush=True)
    if batch_size < 2 or batch_size > len(seen):
        raise ValueError(f"Contrastive pretraining needs a batch size between 2 and {len(seen)}")
    def collate(samples):
        return collate_fn([transform(s) for s in samples])
    loader = DataLoader(ConcatDataset(sources), batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), collate_fn=collate)
    optimizer = torch.optim.AdamW(chain(model.rgb_encoder.parameters(), model.thermal_encoder.parameters()), lr=lr)
    model.train()
    for epoch in range(epochs):
        total = 0.
        for step, batch in enumerate(islice(loader, max_batches), start=1):
            rgb = model.rgb_encoder(batch["rgb"].to(device))["P5"].mean((2, 3))
            ir = model.thermal_encoder(batch["thermal"].to(device))["P5"].mean((2, 3))
            similarity = F.normalize(rgb) @ F.normalize(ir).T / 0.07
            paired = torch.arange(len(ir), device=device)
            loss = (F.cross_entropy(similarity, paired) + F.cross_entropy(similarity.T, paired)) * 0.5
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Paired encoder pretraining epoch {epoch + 1}/{epochs}, contrastive loss {total / step:.4f}", flush=True)
