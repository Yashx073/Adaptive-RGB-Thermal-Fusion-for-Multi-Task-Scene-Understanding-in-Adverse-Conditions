#!/usr/bin/env python3
"""scripts/export_onnx.py — export dual-stream E6 model to ONNX + validate equivalence."""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.engine.checkpoint import inference_model
import argparse
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description="Export E6 model to ONNX")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--input-size", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", default="outputs/e6_model.onnx")
    ap.add_argument("--require-parity", action="store_true", help="Fail if ONNX Runtime is unavailable")
    args = ap.parse_args()

    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    model, config = inference_model(args.checkpoint, getattr(args, "exp", None), device)
    args.input_size = args.input_size or config.get("input_size", 512)
    if not args.checkpoint:
        print("Sanity run using randomly initialized weights")




    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    rgb = torch.randn(1, 3, args.input_size, args.input_size, device=device)
    thermal = torch.randn(1, 1, args.input_size, args.input_size, device=device)

    names = [f"{kind}_{level}" for kind in ("cls", "box", "cent") for level in model.detection.levels]
    names.extend(["ratio_rgb", "ratio_thermal"])
    extras = []
    if model.enable_seg_head:
        extras.append("seg")
    if model.enable_condition_head:
        extras.extend(["cond_logits", "visibility"])
    names.extend(extras)

    class ONNXWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, rgb, thermal):
            out = self.model(rgb, thermal)
            tensors = [tensor for kind in ("cls", "box", "cent") for tensor in out[kind]]
            return tuple(tensors + [out["sample_ratio_r"], out["sample_ratio_t"]] + [out[k] for k in extras])

    wrapper = ONNXWrapper(model).to(device).eval()
    with torch.no_grad():
        reference = wrapper(rgb, thermal)
    torch.onnx.export(
        wrapper, (rgb, thermal), args.output,
        input_names=["rgb", "thermal"],
        output_names=names,
        dynamic_axes={name: {0: "batch"} for name in ["rgb", "thermal", *names]},
        opset_version=18,
        dynamo=False,
    )
    print(f"[ONNX] exported to {args.output}")

    # Validate equivalence with ONNX Runtime if available
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"rgb": rgb.cpu().numpy(),
                                  "thermal": thermal.cpu().numpy()})
        for name, actual, expected in zip(names, ort_out, reference, strict=True):
            np.testing.assert_allclose(actual, expected.cpu().numpy(), rtol=1e-4, atol=1e-4, err_msg=name)
        print("[ONNX] equivalence validated against ONNX Runtime")
    except ImportError:
        if args.require_parity:
            raise
        print("[ONNX] onnxruntime not installed; skipping equivalence check")
    print("[ONNX] DONE")


if __name__ == "__main__":
    main()
