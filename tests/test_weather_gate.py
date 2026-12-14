import numpy as np
import pytest
import torch
from PIL import Image

from src.data.corruptions import RGB_WEATHER_EFFECTS, corrupt_rgb, corrupt_thermal
from src.data.transforms import TransformPipeline
from src.engine.checkpoint import inference_model
from src.models.adaptive_rgbt_model import build_model


def test_weather_changes_applied_gate_per_image():
    torch.manual_seed(31)
    model = build_model("E6", pretrained=False, fpn_channels=16).eval()
    y, x = np.indices((96, 128))
    pattern = (55 + 150 * ((x // 6 + y // 7) % 2)).astype(np.uint8)
    ir = Image.fromarray(pattern)
    rgb = ir.convert("RGB")
    transform = TransformPipeline(96, "val")
    settings = [("none", "none"), *((op, "none") for op in RGB_WEATHER_EFFECTS),
                ("none", "contrast_compress"), ("blackout", "dropout")]
    items = [transform({"rgb": corrupt_rgb(rgb, rc, "high")[0],
                        "thermal": corrupt_thermal(ir, tc, "high")[0]}) for rc, tc in settings]
    with torch.no_grad():
        output = model(torch.stack([s["rgb"] for s in items]), torch.stack([s["thermal"] for s in items]))
        original = model(items[0]["rgb"][None], items[0]["thermal"][None])
    weights = output["sample_ratio_r"]
    assert torch.isfinite(weights).all()
    assert torch.all(weights[1:1 + len(RGB_WEATHER_EFFECTS)] < weights[0])
    assert weights[-2] > weights[0]
    torch.testing.assert_close(weights[0], original["ratio_r"])
    torch.testing.assert_close(weights + output["sample_ratio_t"], torch.full_like(weights, 100))
    assert model.fusion.dynamic_ratio() == pytest.approx((float(weights[0]), float(100 - weights[0])))


def test_audited_weather_and_visibility_can_steer_detection_and_roundtrip(tmp_path):
    torch.manual_seed(7)
    model = build_model("E6", fpn_channels=16, pretrained=False, enable_condition_head=True,
                        audited_weather=True, num_conditions=6).eval()
    rgb = torch.randn(2, 3, 96, 96)
    ir = torch.randn(2, 1, 96, 96)
    output = model(rgb, ir)
    gradient, = torch.autograd.grad(output["cls"][0].sum(), model.weather_gate.weather_offset.weight)
    assert gradient.isfinite().all() and gradient.abs().sum() > 0
    with torch.no_grad():
        # A learned preference for one class steers the applied ratio for the same pixels.
        model.weather_gate.weather_offset.weight[0, 2] = 4.
        changed = model(rgb, ir)
        assert torch.all(changed["sample_ratio_r"] > output["sample_ratio_r"])
        assert not torch.equal(output["cls"][0], changed["cls"][0])
        path = tmp_path / "joint.pt"
        torch.save({"model": model.state_dict(), "config": {"exp": "E6"}}, path)
        restored, _ = inference_model(path)
        torch.testing.assert_close(restored(rgb, ir)["sample_ratio_r"], changed["sample_ratio_r"])


def test_legacy_ir_preview_preserves_encoder_input():
    rgb = Image.new("RGB", (32, 32))
    ir = Image.fromarray(np.tile(np.arange(110, 142, dtype=np.uint8), (32, 1)))
    options = dict(input_size=32, split="val", thermal_mean=.11, thermal_std=.005)
    legacy = TransformPipeline(**options, thermal_normalization="legacy", include_gate_thermal=True)
    ordinary = TransformPipeline(**options, thermal_normalization="legacy")
    item = legacy({"thermal": ir, "rgb": rgb})
    torch.testing.assert_close(item["thermal"], ordinary({"thermal": ir, "rgb": rgb})["thermal"])
    assert item["thermal"].std() == 0
    assert item["thermal_for_gate"].std() > 0
