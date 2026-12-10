"""Efficiency metrics: parameters, model size, VRAM, latency, FPS."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(state_dict) -> float:
    total = 0
    for k, v in state_dict.items():
        if torch.is_tensor(v):
            total += v.numel() * v.element_size()
    return total / (1024.0 * 1024.0)


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def reset_peak_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def measure_latency(model: torch.nn.Module, input_fn: Callable,
                    n_warmup: int = 10, n_iters: int = 50,
                    device: str = "cuda") -> Dict[str, float]:
    """Measure inference latency (ms) and FPS. input_fn() returns model inputs."""
    model.eval()
    model.to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            inputs = input_fn()
            model(**inputs) if isinstance(inputs, dict) else model(*inputs)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        import time
        t0 = time.perf_counter()
        images = 0
        for _ in range(n_iters):
            inputs = input_fn()
            tensors = inputs.values() if isinstance(inputs, dict) else inputs
            images += next(x for x in tensors if torch.is_tensor(x)).shape[0]
            model(**inputs) if isinstance(inputs, dict) else model(*inputs)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
    ms = 1000.0 * dt / n_iters
    fps = images / dt
    return {"latency_ms": float(ms), "fps": float(fps)}
