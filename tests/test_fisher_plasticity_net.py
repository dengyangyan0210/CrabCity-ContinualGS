#!/usr/bin/env python3
"""Unit tests for the 5-D Fisher Bi-Directional Stability-Plasticity Network (`Fisher NSP-Net`)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from continual_gs.plasticity.fisher_plasticity_net import (
    FisherNSPConfig,
    FisherPlasticityNet,
    build_fisher_nsp_features,
    compute_fisher_densification_scores,
    compute_fisher_nsp_potentials,
    compute_fisher_quantities,
    compute_fisher_variational_loss,
)


class TestFisherPlasticityNet(unittest.TestCase):
    def test_5d_parameter_count_and_feature_shape(self) -> None:
        cfg = FisherNSPConfig()
        net = FisherPlasticityNet(cfg)
        n_params = sum(p.numel() for p in net.parameters())
        # LayerNorm(5): 10 + Linear(5,32): 192 + Linear(32,32): 1056 + Linear(32,1): 33 = 1,291
        self.assertEqual(cfg.in_dim, 5)
        self.assertEqual(n_params, 1291)

        z = build_fisher_nsp_features(
            opacity=torch.tensor([0.95, 0.50]),
            log_max_scale=torch.tensor([-2.3, -0.5]),
            fisher_b=torch.tensor([150.0, 0.0]),
            fisher_u=torch.tensor([0.0, 180.0]),
            eta_u=torch.tensor([0.0, 0.8]),
        )
        self.assertEqual(tuple(z.shape), (2, 5))
        p0 = net(z)
        self.assertTrue(torch.all((p0 > 0.35) & (p0 < 0.65)))

    def test_four_regime_separation_and_tiny_grad_immunity(self) -> None:
        torch.manual_seed(42)
        cfg = FisherNSPConfig()
        net = FisherPlasticityNet(cfg)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-4)

        # 6 prototypes:
        #   0: Pure_B (seen in B only) -> p -> 0
        #   1: Shared-Consistent (equal distance, oscillating texture noise) -> p -> 0
        #   2: Shared-SmoothWall (equal distance, microscopic 1e-7 coherent exposure drift) -> p -> 0
        #   3: Shared-Underresolved (Update 2.5x closer => J_U = 6.25 * J_B) -> p -> 1
        #   4: New Seed seen in Update (b_i = 0, J_B = 0, cnt_u = 6) -> p -> 1
        #   5: Newly Spawned Child not yet hit by Update (b_i = 0, J_B = 0, cnt_u = 0) -> p -> 1
        is_hist = torch.tensor([True, True, True, True, False, False])
        op = torch.tensor([0.95, 0.92, 0.95, 0.80, 0.55, 0.45])
        log_sc = torch.tensor([-2.3, -2.2, -1.8, 0.7, -0.5, -1.2])
        jb = torch.tensor([160.0, 160.0, 160.0, 25.0, 0.0, 0.0])
        ju = torch.tensor([0.0, 158.0, 162.0, 160.0, 150.0, 0.0])
        cnt_u = torch.tensor([0, 10, 10, 8, 6, 0])

        # Steady-state Base empirical Fisher variance ~ (1e-4)^2 = 1e-8
        vb_ref = torch.tensor(1e-8)
        ema_gu = torch.tensor([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],           # Pure_B
            [8e-6, 0.0, 0.0, 0.0, 0.0, 0.0],          # Shared-Consistent (oscillating)
            [1e-7, 0.0, 0.0, 0.0, 0.0, 0.0],          # Shared-SmoothWall (tiny 1e-7 drift!)
            [1.5e-4, 0.0, 0.0, -2.5e-4, 0.0, 0.0],    # Shared-Underresolved
            [3.0e-4, 1.0e-4, 0.0, -1.0e-4, 0.0, 0.0], # New Seed
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],           # Newly Spawned Child (cnt_u = 0)
        ])
        ema_vu = torch.tensor([0.0, 1.2e-8, 1e-14, 1.0e-7, 1.2e-7, 0.0])

        fb, fu, eta = compute_fisher_quantities(is_hist, op, jb, ju, cnt_u, ema_gu, ema_vu, vb_ref)
        # Verify SmoothWall tiny 1e-7 drift does NOT trigger high SNR
        self.assertLess(float(eta[2].item()), 0.01)
        z = build_fisher_nsp_features(op, log_sc, fb, fu, eta)
        omega_b, s_u = compute_fisher_nsp_potentials(is_hist, op, cnt_u, fb, fu, eta, alpha_snr=cfg.alpha_snr)

        for _ in range(250):
            opt.zero_grad()
            logits = net.forward_logits(z)
            loss = compute_fisher_variational_loss(logits, omega_b, s_u, cfg=cfg)
            loss.backward()
            opt.step()

        with torch.no_grad():
            p = net(z)
        self.assertLess(float(p[0].item()), 0.05)     # Pure_B locked
        self.assertLess(float(p[1].item()), 0.25)     # Shared-Consistent stabilized
        self.assertLess(float(p[2].item()), 0.20)     # Shared-SmoothWall immune to 1e-7 drift
        self.assertGreater(float(p[3].item()), 0.90)  # Shared-Underresolved unlocked
        self.assertGreater(float(p[4].item()), 0.98)  # New Seed fully plastic
        self.assertGreater(float(p[5].item()), 0.98)  # Newly Spawned Child (cnt_u=0) fully plastic

    def test_pure_b_zero_densification_and_quota_invariance(self) -> None:
        p = torch.tensor([0.15, 0.99])
        win_g_u = torch.tensor([[0.0], [0.004]])
        win_a_u = torch.tensor([[0.0], [0.005]])
        win_n_u = torch.tensor([[0], [4]], dtype=torch.int32)
        dc1, ds1 = compute_fisher_densification_scores(p, win_g_u, win_a_u, win_n_u)
        dc2, ds2 = compute_fisher_densification_scores(p, win_g_u * 3.0, win_a_u * 3.0, win_n_u * 3)
        self.assertEqual(float(dc1[0].item()), 0.0)
        self.assertEqual(float(ds1[0].item()), 0.0)
        self.assertAlmostEqual(float(dc1[1].item()), float(dc2[1].item()), places=7)
        self.assertAlmostEqual(float(ds1[1].item()), float(ds2[1].item()), places=7)


if __name__ == "__main__":
    unittest.main()
