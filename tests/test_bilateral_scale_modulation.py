#!/usr/bin/env python3
"""Unit tests for Edge-Aware Bilateral Scale Modulation (synthetic geometry + outlier QA)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from continual_gs.bilateral_scale_modulation import (
    BilateralModulationConfig,
    bilateral_modulate_depth,
)


class TestBilateralScaleModulation(unittest.TestCase):
    def test_nonrigid_rectification_and_sky_rejection(self):
        torch.manual_seed(0)
        H, W = 128, 160
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, H), torch.linspace(0.0, 1.0, W), indexing="ij"
        )

        # Synthetic oblique UAV scene:
        #   - Top 25% (y < 0.25): Sky (unanchored, inv_d01 ~ 0.01, bright luma ~ 0.90)
        #   - Foreground building block (0.35 <= x <= 0.65, 0.35 <= y <= 0.80): Z_true = 95m
        #   - Sloped ground plane elsewhere (y >= 0.25): Z_true spans 140m (bottom) -> 260m (horizon)
        sky = yy < 0.25
        bldg = (xx >= 0.35) & (xx <= 0.65) & (yy >= 0.35) & (yy <= 0.80)
        z_ground = 260.0 - 120.0 * ((yy - 0.25) / 0.75).clamp(0.0, 1.0)
        z_true = torch.where(bldg, torch.full_like(z_ground, 95.0), z_ground)

        # Monocular prediction has strong non-rigid spatial distortion (+18% left-right warp,
        # +12% building scale bias) that no single global (s0, b0) can remove!
        nu_true = 1.0 / z_true
        warp = (1.0 + 0.18 * (xx - 0.5)) * torch.where(
            bldg, torch.full_like(xx, 1.12), torch.ones_like(xx)
        )
        raw_mono = torch.where(sky, torch.full_like(nu_true, 0.0005), nu_true * warp)
        inv_d01 = (raw_mono - raw_mono.min()) / (raw_mono.max() - raw_mono.min())

        luma01 = torch.where(
            sky,
            torch.full_like(xx, 0.92),
            torch.where(bldg, 0.35 + 0.05 * xx, 0.58 + 0.08 * yy),
        )

        # Sample 300 sparse SfM points strictly on non-sky surfaces (leaving interior roof textureless!)
        valid_surface = (~sky) & (~((xx > 0.42) & (xx < 0.58) & (yy > 0.45) & (yy < 0.70)))
        cand_idx = torch.nonzero(valid_surface, as_tuple=False)
        perm = torch.randperm(cand_idx.shape[0])[:300]
        picked = cand_idx[perm]
        uv_sfm = torch.stack([picked[:, 1].float(), picked[:, 0].float()], dim=-1)
        z_sfm = z_true[picked[:, 0], picked[:, 1]]

        # Global MAD affine fit
        pred_k = inv_d01[picked[:, 0], picked[:, 1]]
        ref_k = 1.0 / z_sfm
        t_m, t_c = pred_k.median(), ref_k.median()
        s0 = float(((ref_k - t_c).abs().mean() / (pred_k - t_m).abs().mean()).item())
        b0 = float((t_c - s0 * t_m).item())

        c_sfm = torch.full_like(z_sfm, 4.0)
        out = bilateral_modulate_depth(
            inv_d01, luma01, s0, b0, uv_sfm, z_sfm, c_sfm,
            cfg=BilateralModulationConfig(grid_shape=(20, 16, 16, 8)),
        )

        eval_mask = ~sky
        mae_global = float((out["z_global"][eval_mask] - z_true[eval_mask]).abs().mean().item())
        mae_mod = float((out["z_modulated"][eval_mask] - z_true[eval_mask]).abs().mean().item())

        # Also check the completely unseeded textureless roof center!
        roof_hole = (xx > 0.42) & (xx < 0.58) & (yy > 0.45) & (yy < 0.70)
        mae_roof_global = float((out["z_global"][roof_hole] - z_true[roof_hole]).abs().mean().item())
        mae_roof_mod = float((out["z_modulated"][roof_hole] - z_true[roof_hole]).abs().mean().item())

        conf_sky = float(out["confidence"][sky].mean().item())
        conf_surf = float(out["confidence"][eval_mask].mean().item())

        self.assertTrue(torch.isfinite(out["z_modulated"]).all())
        self.assertTrue((out["z_modulated"] > 0).all())
        self.assertLess(mae_mod, mae_global * 0.25, f"Expected >75% MAE drop: {mae_mod} vs {mae_global}")
        self.assertLess(mae_roof_mod, mae_roof_global * 0.25)
        self.assertLess(conf_sky, 0.05, f"Expected sky confidence near 0, got {conf_sky}")
        self.assertGreater(conf_surf, 0.70, f"Expected surface confidence > 0.70, got {conf_surf}")

    def test_huber_irls_suppresses_occluded_outliers(self):
        torch.manual_seed(42)
        H, W = 96, 128
        inv_d01 = torch.full((H, W), 0.6, dtype=torch.float32)
        luma01 = torch.full((H, W), 0.5, dtype=torch.float32)
        # True uniform plane Z = 100m, baseline Z0 = 115m
        s0, b0 = 0.005, 1.0 / 115.0 - 0.005 * 0.6

        K = 200
        uv_sfm = torch.stack([
            torch.rand(K) * (W - 1),
            torch.rand(K) * (H - 1),
        ], dim=-1)
        z_sfm = torch.full((K,), 100.0)
        # Corrupt 5% of anchors with severe occluded background points (Z = 240m)
        z_sfm[:10] = 240.0
        c_sfm = torch.full((K,), 5.0)

        out = bilateral_modulate_depth(
            inv_d01, luma01, s0, b0, uv_sfm, z_sfm, c_sfm,
            cfg=BilateralModulationConfig(grid_shape=(16, 12, 8, 4), irls_steps=3),
        )
        mae_mod = float((out["z_modulated"] - 100.0).abs().mean().item())
        self.assertLess(mae_mod, 1.2, f"Huber IRLS failed to suppress outliers: MAE={mae_mod}")


if __name__ == "__main__":
    unittest.main()
