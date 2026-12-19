#!/usr/bin/env python3
"""app.py — Gradio interactive demo for the RGB–Thermal adaptive fusion model.

Loads the canonical exported checkpoint (`outputs/project_model.pt`) or runs in
demo mode with freshly-initialized weights if no checkpoint exists. Accepts a
paired RGB + Thermal image upload (or sample pairs from FLIR, M3FD, LLVIP and KAIST), applies live synthetic adverse-weather sliders, and displays
detections, scene condition, the dynamic RGB:Thermal ratio, gate heatmaps,
Grad-CAM overlay, and inference latency.
"""
from __future__ import annotations

import csv
import os, sys, glob, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import torch
from PIL import Image


from src.data.transforms import TransformPipeline
from src.data.corruptions import RGB_CORRUPTIONS, corrupt_rgb, corrupt_thermal
from src.models.weather_gate import WeatherGatePrior
from src.engine.checkpoint import inference_model
from src.data.corruptions import CONDITIONS
from src.utils.explainability import (
    GradCAM, _denorm_rgb, _denorm_thermal, _overlay_heatmap, _boxes_on_image,
    CONDITION_NAMES,
)
from src.data.dataloader import collate_fn


def default_checkpoint():
    explicit = os.environ.get("RGBTHERMAL_CHECKPOINT")
    if explicit:
        return explicit
    for pattern in ("outputs/project_model.pt", "outputs/kaggle/*/project_model.pt"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return None


def held_out_example():
    """Preload a verified pair when the local FLIR extract is available."""
    root = Path(os.environ.get("FLIR_ROOT", "Teledyne FLIR ADAS Dataset"))
    manifest = Path("data/flir_paired_splits.csv")
    pairing_map = Path("rgb_to_thermal_vid_map.json")
    if not (manifest.is_file() and pairing_map.is_file() and root.is_dir()):
        return None, None
    with manifest.open() as stream:
        row = next((item for item in csv.DictReader(stream) if item["split"] == "test"), None)
    if row is None or json.loads(pairing_map.read_text()).get(row["rgb_file"]) != row["thermal_file"]:
        return None, None
    rgb = root / "video_rgb_test/data" / row["rgb_file"]
    thermal = root / "video_thermal_test/analyticsData" / Path(row["thermal_file"]).with_suffix(".tiff")
    if not thermal.is_file():
        thermal = root / "video_thermal_test/data" / row["thermal_file"]
    if not (rgb.is_file() and thermal.is_file()):
        return None, None
    with Image.open(rgb) as visible, Image.open(thermal) as infrared:
        return visible.convert("RGB"), infrared.copy()


DEFAULT_CKPT = default_checkpoint()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_SIZE = 512
with open("data/thermal_stats.json") as f:
    _stats = json.load(f)
TMEAN, TSTD = _stats["mean"], _stats["std"]

_MODEL = None
_MODEL_CKPT = None
_TF = None


def load_model(ckpt_path, exp="E6"):
    global _MODEL, _MODEL_CKPT, _TF
    if _MODEL is not None and _MODEL_CKPT == ckpt_path:
        return _MODEL
    model, config = inference_model(ckpt_path or None, None if ckpt_path else exp, DEVICE)
    model.weather_preview = model.experiment == "E6" and model.weather_gate is None
    if model.weather_preview:
        model.weather_gate = WeatherGatePrior().to(DEVICE).eval()
    normalization = config.get("thermal_normalization", "legacy" if ckpt_path else "by_bit_depth")
    _TF = TransformPipeline(config.get("input_size", INPUT_SIZE), "val", thermal_mean=TMEAN, thermal_std=TSTD,
                            thermal_normalization=normalization,
                            align_flir=config.get("align_flir", False),
                            include_gate_thermal=model.weather_preview and normalization == "legacy")
    model.demo_config = config
    _MODEL, _MODEL_CKPT = model, ckpt_path
    return model


import yaml
with open("configs/class_mappings.yaml") as f:
    taxonomy = yaml.safe_load(f)["canonical"]
CLASS_NAMES = [taxonomy[i] for i in range(len(taxonomy))]


def _run_inference(model, rgb_pil, thermal_pil, rgb_corr, th_corr, sev, ckpt_path, confidence=.25, nms_iou=.5, flir=True):
    """Returns (rgb_disp, thermal_disp, det_img, gate_img, ratio_txt, cond_txt,
    latency_ms, mode_note)."""
    import json
    # apply corruptions to raw PIL images, then transform
    rgb_c, _ = corrupt_rgb(rgb_pil.convert("RGB"), rgb_corr, sev, seed=7)
    th_c, _ = corrupt_thermal(thermal_pil, th_corr, sev, seed=7)
    sample = {"rgb": rgb_c.convert("RGB"), "thermal": th_c,
              "boxes_xyxy": [], "labels": [], "orig_size": rgb_c.size,
              "scene_condition": "clear_day", "sample_id": "demo", "dataset": "flir" if flir else "demo",
              "split": "demo", "sequence_id": None, "has_boxes": False, "has_mask": False,
              "thermal_is_tiff": False}
    item = _TF(dict(sample))
    gate_thermal = item.get("thermal_for_gate")
    if gate_thermal is not None:
        gate_thermal = gate_thermal.unsqueeze(0).to(DEVICE)
    batch = collate_fn([item])
    rgb = batch["rgb"].to(DEVICE)
    thermal = batch["thermal"].to(DEVICE)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(rgb, thermal, thermal_for_gate=gate_thermal)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0

    strides = model.detection.strides
    dets = model.detection.decode(out["cls"], out["box"], out["cent"], strides, score_thr=confidence, nms_thr=nms_iou)
    boxes, scores, labels = dets[0]

    rgb_img = _denorm_rgb(rgb)[0]
    th_img = _denorm_thermal(thermal)[0]
    H, W = rgb_img.shape[:2]

    # Grad-CAM: fused P3 driven by top detection score
    activation = out["fused"]["P3"]
    gradient, = torch.autograd.grad(out["cls"][model.detection.levels.index("P3")][0].max(), activation)
    alpha = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (alpha * activation.detach()).sum(dim=1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, size=(H,W), mode="bilinear",
                                          align_corners=False)[0,0].cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    fused_cam = _overlay_heatmap(rgb_img, cam)

    # gate maps
    alphas = out["alphas"]
    ar_maps, at_maps = [], []
    for lvl in model.detection.levels:
        ar, at = alphas[lvl]
        ar_maps.append(torch.nn.functional.interpolate(ar, size=(H,W), mode="bilinear",
                                                       align_corners=False)[0,0].detach().cpu().numpy())
        at_maps.append(torch.nn.functional.interpolate(at, size=(H,W), mode="bilinear",
                                                       align_corners=False)[0,0].detach().cpu().numpy())
    ar_avg = np.mean(ar_maps, axis=0); at_avg = np.mean(at_maps, axis=0)
    gate_img = np.stack([ar_avg, at_avg, np.zeros_like(ar_avg)], axis=-1)
    gate_img = np.clip(gate_img, 0, 1)

    # ratio + condition
    rr = float(out["ratio_r"].item()); rt = float(out["ratio_t"].item())
    ratio_txt = f"RGB {rr:.1f}% / thermal {rt:.1f}%"
    config = model.demo_config
    cond_txt = "No supervised scene prediction in this checkpoint"
    if config.get("condition_supervision") == "synthetic":
        cond_txt = "Synthetic condition: " + CONDITIONS[out["cond_logits"][0].argmax().item()]
    if config.get("condition_supervision") == "simulated_weather":
        from src.data.supervision import SIMULATED
        score, index = out["cond_logits"][0].softmax(0).max(0)
        cond_txt = f"Simulated condition model: {SIMULATED[index.item()]} ({score.item():.1%})"
    if config.get("condition_supervision") == "audited":
        from src.data.supervision import WEATHER
        score, index = out["cond_logits"][0].softmax(0).max(0)
        cond_txt = f"{WEATHER[index.item()]} ({score.item():.1%}), visibility {out['visibility'].item():.2f}/1"
    mask = None
    if config.get("segmentation_supervision") in ("indexed_masks", "fmb"):
        ids = out["seg"][0].detach().argmax(0).cpu().numpy()
        # VOC palette, with index zero reserved for background.
        colors = [[sum(((i >> (3 * bit + channel)) & 1) << (7 - bit) for bit in range(3))
                   for channel in range(3)] for i in range(len(CLASS_NAMES) + 1)]
        mask = np.asarray(colors, dtype=np.uint8)[ids]
    mode_note = f"Checkpoint {ckpt_path}" if ckpt_path else "Demo with randomly initialized weights"
    if config.get("segmentation_supervision") == "fmb":
        mode_note += " · Native FMB mask IDs (0–14)"
    if item.get("registration") is not None:
        mode_note += " · FLIR thermal registration enabled"
    if model.weather_preview:
        mode_note += " · Image-quality gate applied to legacy weights for this preview"

    # detection overlay
    det_img = _boxes_on_image(rgb_img, boxes, labels, scores, class_names=CLASS_NAMES)

    return det_img, fused_cam, gate_img, ratio_txt, cond_txt, str(round(dt, 1)), mode_note, mask


def build_demo():
    import gradio as gr
    ckpt_info = DEFAULT_CKPT or "(none — demo mode)"
    example_rgb, example_thermal = held_out_example()
    with gr.Blocks(title="RGB–Thermal Adaptive Fusion Demo") as demo:
        gr.Markdown("# RGB–Thermal Adaptive Fusion — Live Demo")
        prompt = "Run the preloaded FLIR pair or upload your own pair." if example_rgb is not None else "Upload a paired RGB and thermal image."
        gr.Markdown(f"Checkpoint: `{ckpt_info}`  |  Device: `{DEVICE}`  |  {prompt}")

        with gr.Row():
            rgb_in = gr.Image(label="RGB image", type="pil", value=example_rgb)
            th_in = gr.Image(label="Thermal image", type="pil", image_mode=None, format="png", value=example_thermal)

        with gr.Row():
            rgb_corr = gr.Dropdown(["none", *RGB_CORRUPTIONS],
                                   value="none", label="RGB corruption")
            th_corr = gr.Dropdown(["none","contrast_compress","blur","sensor_noise","saturate_invert","dropout"],
                                  value="none", label="Thermal corruption")
            sev = gr.Dropdown(["low","medium","high"], value="medium", label="Severity")
            run_btn = gr.Button("Run inference", variant="primary")

        with gr.Row():
            confidence = gr.Slider(.05, .95, value=.25, step=.01, label="Detection confidence")
            nms_iou = gr.Slider(.1, .95, value=.5, step=.05, label="NMS overlap")
            flir = gr.Checkbox(value=True, label="FLIR input (use checkpoint alignment)")

        with gr.Row():
            ratio_out = gr.Textbox(label="Dynamic ratio", interactive=False)
            cond_out = gr.Textbox(label="Scene condition & visibility", interactive=False)
            lat_out = gr.Textbox(label="Latency (ms)", interactive=False)

        with gr.Row():
            det_out = gr.Image(label="Detections (RGB)")
            cam_out = gr.Image(label="Grad-CAM (fused P3)")
            gate_out = gr.Image(label="Gate heatmap (R=alpha_r, G=alpha_t)")

        seg_out = gr.Image(label="Semantic classes (requires a mask-trained checkpoint)")
        mode_note = gr.Textbox(label="Mode", interactive=False)

        def on_run(rgb, thermal, rc, tc, sv, conf, nms, is_flir):
            ckpt = DEFAULT_CKPT
            if rgb is None or thermal is None:
                return (None,)*6 + ("Please upload both RGB and Thermal images.", None)
            try:
                load_model(ckpt, "E6")
            except Exception as e:
                return (None,)*6 + (f"Model load error: {e}", None)
            try:
                res = _run_inference(_MODEL, rgb, thermal, rc, tc, sv, ckpt, conf, nms, is_flir)
                return res
            except Exception as e:
                return (None,)*6 + (f"Inference error: {e}", None)

        run_btn.click(on_run,
                      inputs=[rgb_in, th_in, rgb_corr, th_corr, sev, confidence, nms_iou, flir],
                      outputs=[det_out, cam_out, gate_out, ratio_out, cond_out, lat_out, mode_note, seg_out])

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
