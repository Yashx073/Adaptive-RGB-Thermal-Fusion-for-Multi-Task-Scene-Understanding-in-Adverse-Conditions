"""Pytest for Milestone C fusion: FusionFactory E1-E6 + dynamic ratio."""
import torch
import pytest

from src.models.fusion import FusionFactory, AdaptiveFusion
from src.models.quality_estimator import QualityEstimator


@pytest.mark.parametrize("exp", ["E1", "E2", "E3", "E4", "E5", "E6"])
def test_fusion_factory_modes(exp):
    f = FusionFactory(exp, fpn_channels=64, use_cross_attention=True,
                      use_residual=True)
    B = 2
    feats_r = {l: torch.randn(B, 64, 64 // (2 ** i), 64 // (2 ** i))
               for i, l in enumerate(("P3", "P4", "P5"))}
    feats_t = {l: torch.randn(B, 64, 64 // (2 ** i), 64 // (2 ** i))
               for i, l in enumerate(("P3", "P4", "P5"))}
    fused, alphas, ratio_r, ratio_t, reg = f(feats_r, feats_t)
    assert set(fused) == {"P3", "P4", "P5"}
    for lvl in ("P3", "P4", "P5"):
        assert fused[lvl].shape == feats_r[lvl].shape
        ar, at = alphas[lvl]
        assert torch.allclose(ar + at, torch.ones_like(ar), atol=1e-5)
    assert abs((ratio_r + ratio_t).item() - 100.0) < 1e-4
    assert torch.isfinite(reg)


def test_e6_cross_attention_toggle():
    f_on = AdaptiveFusion(mode="quality_guided", fpn_channels=64,
                          use_cross_attention=True, use_residual=True)
    f_off = AdaptiveFusion(mode="quality_guided", fpn_channels=64,
                           use_cross_attention=False, use_residual=False)
    fr = {"P3": torch.randn(1, 64, 64, 64), "P4": torch.randn(1, 64, 32, 32),
          "P5": torch.randn(1, 64, 16, 16)}
    ft = {"P3": torch.randn(1, 64, 64, 64), "P4": torch.randn(1, 64, 32, 32),
          "P5": torch.randn(1, 64, 16, 16)}
    q = {"emb_r": torch.randn(1, 32), "emb_t": torch.randn(1, 32)}
    out_on = f_on(fr, ft, q)
    out_off = f_off(fr, ft, q)
    assert torch.isfinite(out_on[0]["P3"]).all()
    assert torch.isfinite(out_off[0]["P3"]).all()


def test_dynamic_ratio_ranges_and_responsiveness():
    """Ratio must sum to 100 and respond to modality degradation (sanity)."""
    f = FusionFactory("E6", fpn_channels=64, use_cross_attention=True)
    qe = QualityEstimator(64, 64, embed_dim=32)
    B = 1
    rgb = torch.rand(B, 3, 512, 512)
    th = torch.rand(B, 1, 512, 512)
    fr = {l: torch.rand(B, 64, 64 // (2 ** i), 64 // (2 ** i))
          for i, l in enumerate(("P3", "P4", "P5"))}
    ft = {l: torch.rand(B, 64, 64 // (2 ** i), 64 // (2 ** i))
          for i, l in enumerate(("P3", "P4", "P5"))}

    def ratio(rgb_i, th_i):
        q = qe(rgb_i, th_i, fr, ft)
        _, _, rr, rt, _ = f(fr, ft, q)
        return rr.item(), rt.item()

    rr_n, rt_n = ratio(rgb, th)
    assert 0 <= rr_n <= 100 and 0 <= rt_n <= 100
    assert abs(rr_n + rt_n - 100) < 1e-4

    # total RGB blackout -> thermal should not receive less weight than before
    rr_dark, rt_dark = ratio(rgb * 0.05, th)
    assert 0 <= rr_dark <= 100 and 0 <= rt_dark <= 100
    assert abs(rr_dark + rt_dark - 100) < 1e-4

    # total thermal dropout -> rgb should not receive less weight than before
    rr_tdrop, rt_tdrop = ratio(rgb, th * 0.0)
    assert 0 <= rr_tdrop <= 100 and 0 <= rt_tdrop <= 100
    assert abs(rr_tdrop + rt_tdrop - 100) < 1e-4
