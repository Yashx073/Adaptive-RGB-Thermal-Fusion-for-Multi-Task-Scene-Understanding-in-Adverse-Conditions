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

@torch.inference_mode()
def profile_pipeline(model, dataset, device, score_threshold, nms_threshold, iterations=30, warmup=5):
    """Time a sequential batch-one pipeline, including file reads and host transfers."""
    import statistics
    import time

    gpu = torch.device(device).type == "cuda"

    def stamp():
        if gpu:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    measurements = []
    model.eval()
    for i in range(iterations + warmup):
        if gpu and i == warmup:
            torch.cuda.reset_peak_memory_stats(device)
        start = stamp()
        sample = dataset[i % len(dataset)]
        pair = [sample[k][None].to(device) for k in ("rgb", "thermal")]
        ready = stamp()
        output = model(*pair)
        forwarded = stamp()
        decoded = model.detection.decode(output["cls"], output["box"], output["cent"],
                                         model.detection.strides, score_threshold, nms_threshold)
        for tensor in decoded[0]:
            tensor.cpu()
        finished = stamp()
        del pair, output, decoded
        if i >= warmup:
            measurements.append((ready - start, forwarded - ready, finished - forwarded, finished - start))
    timings = {key: 1000 * statistics.mean(values) for key, values in zip(
        ("preprocess_ms", "forward_ms", "decode_ms", "end_to_end_ms"), zip(*measurements))}
    return dict(timings, latency_ms=timings["forward_ms"], fps=1000 / timings["end_to_end_ms"],
                device=torch.cuda.get_device_name(device) if gpu else "cpu", batch_size=1,
                precision=str(next(model.parameters()).dtype), iterations=iterations, warmup=warmup,
                parameters=count_parameters(model), model_size_mb=model_size_mb(model.state_dict()),
                peak_vram_mb=torch.cuda.max_memory_allocated(device) / 1024**2 if gpu else None)
