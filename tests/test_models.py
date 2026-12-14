"""Pytest for Milestone C models: encoders, heads, full E1-E6 model."""
import torch
import pytest

from src.models.adaptive_rgbt_model import build_model
from src.models.encoders import RGBEncoder, ThermalEncoder
from src.models.fusion import FusionFactory
from src.models.heads import DetectionHead, SceneConditionHead, SegmentationHead
from src.models.quality_estimator import QualityEstimator


@pytest.mark.parametrize("exp", ["E1", "E2", "E3", "E4", "E5", "E6"])
def test_all_experiments_forward(exp):
    m = build_model(exp, fpn_channels=64, backbone="resnet18", pretrained=False,
                    enable_condition_head=True, enable_seg_head=False)
    rgb = torch.randn(2, 3, 512, 512)
    th = torch.randn(2, 1, 512, 512)
    out = m(rgb, th)
    assert out["cls"][0].shape == (2, 15, 64, 64)
    assert out["box"][0].shape == (2, 4, 64, 64)
    assert out["cent"][0].shape == (2, 1, 64, 64)
    assert 0.0 <= out["ratio_r"].item() <= 100.0
    assert 0.0 <= out["ratio_t"].item() <= 100.0
    assert abs((out["ratio_r"] + out["ratio_t"]).item() - 100.0) < 1e-4
    assert torch.isfinite(out["gate_reg"])


def test_e1_e2_single_modality():
    m_r = build_model("E1", fpn_channels=64, backbone="resnet18", pretrained=False)
    m_t = build_model("E2", fpn_channels=64, backbone="resnet18", pretrained=False)
    rgb = torch.randn(1, 3, 512, 512); th = torch.randn(1, 1, 512, 512)
    out_r = m_r(rgb, None)
    out_t = m_t(None, th)
    assert out_r["ratio_r"].item() == 100.0
    assert out_t["ratio_t"].item() == 100.0


def test_e6_alpha_sums_to_one():
    m = build_model("E6", fpn_channels=64, backbone="resnet18", pretrained=False,
                    use_cross_attention=True, use_residual=True)
    rgb = torch.randn(2, 3, 512, 512); th = torch.randn(2, 1, 512, 512)
    out = m(rgb, th)
    for lvl, (ar, at) in out["alphas"].items():
        assert torch.allclose(ar + at, torch.ones_like(ar), atol=1e-5)
    assert abs((out["ratio_r"] + out["ratio_t"]).item() - 100.0) < 1e-4


def test_gradient_flow_encoders_quality():
    m = build_model("E6", fpn_channels=64, backbone="resnet18", pretrained=False)
    rgb = torch.randn(2, 3, 512, 512); th = torch.randn(2, 1, 512, 512)
    out = m(rgb, th)
    loss = out["cls"][0].abs().sum() + out["box"][0].abs().sum() + out["gate_reg"]
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.rgb_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.thermal_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.quality.parameters())


def test_condition_head_and_seg_head():
    m = build_model("E6", fpn_channels=64, backbone="resnet18", pretrained=False,
                    enable_condition_head=True, enable_seg_head=True)
    rgb = torch.randn(1, 3, 512, 512); th = torch.randn(1, 1, 512, 512)
    out = m(rgb, th)
    assert out["cond_logits"].shape == (1, 5)
    assert 0.0 <= out["visibility"].item() <= 1.0
    assert out["seg"].shape == (1, 16, 512, 512)


def test_encoders_return_p3_p4_p5():
    re = RGBEncoder("resnet18", pretrained=False, fpn_channels=64)
    te = ThermalEncoder("resnet18", pretrained=False, fpn_channels=64, in_channels=1)
    rgb = torch.randn(1, 3, 512, 512); th = torch.randn(1, 1, 512, 512)
    fr = re(rgb); ft = te(th)
    assert set(fr) == {"P3", "P4", "P5"} and set(ft) == {"P3", "P4", "P5"}
    # strides: P3 1/8, P4 1/16, P5 1/32
    assert fr["P3"].shape[2] == 64 and fr["P4"].shape[2] == 32 and fr["P5"].shape[2] == 16


def test_quality_estimator_outputs():
    qe = QualityEstimator(64, 64, embed_dim=16)
    rgb = torch.randn(2, 3, 512, 512); th = torch.randn(2, 1, 512, 512)
    fr = {"P3": torch.randn(2, 64, 64, 64), "P4": torch.randn(2, 64, 32, 32),
          "P5": torch.randn(2, 64, 16, 16)}
    ft = {"P3": torch.randn(2, 64, 64, 64), "P4": torch.randn(2, 64, 32, 32),
          "P5": torch.randn(2, 64, 16, 16)}
    q = qe(rgb, th, fr, ft)
    assert q["rel_r"].shape == (2,) and q["rel_t"].shape == (2,)
    assert ((q["rel_r"] >= 0) & (q["rel_r"] <= 1)).all()
    assert ((q["rel_t"] >= 0) & (q["rel_t"] <= 1)).all()
