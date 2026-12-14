#!/usr/bin/env python3
"""Unit tests for Exact 3DGS Beer-Lambert Volumetric Occupancy Deficit Integration:
  1. Exact numerical equivalence (`max_abs_diff < 1e-5`) between `1 - t_inf` of our
     Triton kernel and native `gsplat.rasterization` `ed_alpha` on random overlapping 3D Gaussians.
  2. Exact verification of all 5 physical regimes in the paper table:
     - Sky (`W=0` -> `D_occ = 0`)
     - Shared saturated surface (`Z_hat ≈ Z_old` -> `T_fg ≈ 1, alpha_slab ≈ 1` -> `D_occ ≈ 0`)
     - New_Pure empty region (no old Gaussians -> `T_fg = 1, alpha_slab = 0` -> `D_occ = 1`)
     - New_Weak false-opaque facade (`Z_hat = 60m` in front of opaque old ground at `Z_old = 140m`,
       where 2D `1 - alpha_B(inf) ≈ 0` fails, while `T_fg = 1, alpha_slab = 0` -> `D_occ ≈ 1`!)
     - Foreground-occluded region (`Z_hat = 140m` behind opaque old foreground at `Z_old = 60m`
       -> `T_fg ≈ 0` -> `D_occ ≈ 0`).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from continual_gs.deficit.volumetric_deficit import (
    DeficitConfig,
    query_volumetric_occupancy_deficit,
)


class TestVolumetricDeficit(unittest.TestCase):
    def test_exact_gsplat_transmittance_and_multiplicative_identity(self):
        torch.manual_seed(42)
        device = torch.device("cuda:0")
        N = 4000
        W, H = 160, 120
        means = torch.empty((N, 3), device=device)
        means[:, 0].uniform_(-25.0, 25.0)
        means[:, 1].uniform_(-18.0, 18.0)
        means[:, 2].uniform_(40.0, 180.0)
        quats = F.normalize(torch.randn((N, 4), device=device), dim=-1)
        scales = torch.empty((N, 3), device=device).uniform_(0.3, 2.2)
        opacities = torch.empty((N,), device=device).uniform_(0.05, 0.95)
        dummy_color = torch.zeros((N, 1), device=device)

        geom = {"means": means, "quats": quats, "scales": scales, "opacities": opacities}
        viewmat = torch.eye(4, device=device)
        K = torch.tensor([[180.0, 0.0, W / 2.0], [0.0, 180.0, H / 2.0], [0.0, 0.0, 1.0]], device=device)

        z_hat = torch.empty((H, W), device=device).uniform_(50.0, 160.0)
        valid_z = torch.ones((H, W), device=device, dtype=torch.bool)
        conf_w = torch.ones((H, W), device=device)

        out = query_volumetric_occupancy_deficit(
            geom, dummy_color, viewmat, K, W, H, z_hat, valid_z, conf_w
        )
        alpha_from_triton = 1.0 - out["t_inf"]
        max_diff = float((alpha_from_triton - out["alpha_base_inf"]).abs().max().item())
        self.assertLess(max_diff, 1e-5, f"Triton vs gsplat alpha mismatch: {max_diff}")

        # Verify multiplicative identity: D_occ == W * T_fg * (1 - alpha_slab)
        recon = conf_w * out["t_fg"] * (1.0 - out["alpha_slab"])
        id_diff = float((recon - out["d_occ"]).abs().max().item())
        self.assertLess(id_diff, 1e-6)

    def test_five_physical_regimes(self):
        device = torch.device("cuda:0")
        W, H = 128, 64
        viewmat = torch.eye(4, device=device)
        K = torch.tensor([[120.0, 0.0, 64.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]], device=device)

        # Place two dense opaque Gaussian walls:
        #   Wall A (left half, x < -2): Z = 60.0 m (opaque foreground / shared surface)
        #   Wall B (middle-right, 2 < x < 25): Z = 140.0 m (distant old ground)
        #   Far-right (x > 30): completely empty (New_Pure)
        xs_a, ys_a = torch.meshgrid(
            torch.linspace(-35.0, -4.0, 32, device=device),
            torch.linspace(-18.0, 18.0, 24, device=device),
            indexing="xy",
        )
        means_a = torch.stack([xs_a.reshape(-1), ys_a.reshape(-1), torch.full_like(xs_a.reshape(-1), 60.0)], dim=-1)

        xs_b, ys_b = torch.meshgrid(
            torch.linspace(6.0, 35.0, 28, device=device),
            torch.linspace(-40.0, 40.0, 28, device=device),
            indexing="xy",
        )
        means_b = torch.stack([xs_b.reshape(-1), ys_b.reshape(-1), torch.full_like(xs_b.reshape(-1), 140.0)], dim=-1)

        means = torch.cat([means_a, means_b], dim=0)
        M = means.shape[0]
        quats = torch.zeros((M, 4), device=device)
        quats[:, 0] = 1.0
        scales = torch.cat(
            [
                torch.full((means_a.shape[0], 3), 1.8, device=device),
                torch.full((means_b.shape[0], 3), 3.8, device=device),
            ],
            dim=0,
        )
        opacities = torch.full((M,), 0.98, device=device)
        geom = {"means": means, "quats": quats, "scales": scales, "opacities": opacities}
        dummy_color = torch.zeros((M, 1), device=device)

        z_hat = torch.full((H, W), 60.0, device=device)
        conf_w = torch.ones((H, W), device=device)
        valid_z = torch.ones((H, W), device=device, dtype=torch.bool)

        # Top 10 rows = Sky (W = 0)
        conf_w[:10, :] = 0.0
        # Left upper-mid (rows 20:35, cols 10:40): Shared surface at Z_hat = 60m (matches Wall A at 60m)
        z_hat[20:35, 10:40] = 60.0
        # Left lower-mid (rows 40:55, cols 10:40): Occluded behind Wall A (Z_hat = 120m behind Wall A at 60m)
        z_hat[40:55, 10:40] = 120.0
        # Middle-right (rows 20:50, cols 72:96): New_Weak false-opaque facade at Z_hat = 70m in front of Wall B at 140m!
        z_hat[20:50, 72:96] = 70.0
        # Far-right (rows 20:50, cols 112:126): New_Pure empty space at Z_hat = 80m
        z_hat[20:50, 112:126] = 80.0

        out = query_volumetric_occupancy_deficit(
            geom, dummy_color, viewmat, K, W, H, z_hat, valid_z, conf_w, cfg=DeficitConfig(delta_min_sfm=1.5)
        )

        # 1. Sky -> D_occ == 0
        self.assertAlmostEqual(float(out["d_occ"][:10, :].max().item()), 0.0, places=6)
        # 2. Shared -> alpha_slab > 0.99, D_occ < 0.01
        self.assertGreater(float(out["alpha_slab"][25:32, 18:32].mean().item()), 0.99)
        self.assertLess(float(out["d_occ"][25:32, 18:32].mean().item()), 0.01)
        # 3. Occluded behind foreground Wall A -> T_fg < 0.01, D_occ < 0.01
        self.assertLess(float(out["t_fg"][44:52, 18:32].mean().item()), 0.01)
        self.assertLess(float(out["d_occ"][44:52, 18:32].mean().item()), 0.01)
        # 4. New_Weak False-Opaque: 2D alpha_base_inf > 0.99 (2D transmittance < 0.01 FAILS!),
        #    yet our T_fg == 1.0, alpha_slab == 0.0, and D_occ > 0.99!
        self.assertGreater(float(out["alpha_base_inf"][28:42, 78:90].mean().item()), 0.99)
        self.assertLess(float((1.0 - out["alpha_base_inf"][28:42, 78:90]).mean().item()), 0.01)
        self.assertGreater(float(out["d_occ"][28:42, 78:90].mean().item()), 0.99)
        # 5. New_Pure Empty -> alpha_base_inf == 0, D_occ == 1.0
        self.assertLess(float(out["alpha_base_inf"][28:42, 116:124].mean().item()), 0.01)
        self.assertGreater(float(out["d_occ"][28:42, 116:124].mean().item()), 0.99)


if __name__ == "__main__":
    unittest.main()
