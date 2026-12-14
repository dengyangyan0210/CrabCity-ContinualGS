#!/usr/bin/env python3
"""5-D Fisher Information Bi-Directional Stability-Plasticity Network (`Fisher NSP-Net`).

Replaces the ad-hoc 8-D rasterizer feature soup (`r_B, r_U, tau_grad, 15th-power weights,
kappa_nyq, unconsolidated_prior`) with a clean 5-D input vector grounded in photogrammetric /
continual-learning Fisher Information:

    z_i = [ o_i,  ln(s_{i,max}),  ln(1 + F_{i,B}),  ln(1 + F_{i,U}),  eta_{i,U} ]^T in R^5

where:
  - `o_i in (0, 1)`          : intrinsic Gaussian opacity;
  - `ln(s_{i,max})`          : intrinsic 3D maximum log-scale;
  - `F_{i,B}`                : historical per-view positional Fisher precision `o_i^2 E_B[(f_v / z_{i,v})^2]`
                               (`0` for newly seeded & spawned primitives);
  - `F_{i,U}`                : incremental per-view positional Fisher precision `o_i^2 E_U[(f_v / z_{i,v})^2]`
                               (`0` for pure historical primitives unseen in UPDATE);
  - `eta_{i,U} in [0, 1)`    : multi-view 3D geometric gradient SNR (Fisher Score directional consistency)
                               on UPDATE views, self-calibrated against the historical steady-state Fisher floor.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

from continual_gs.plasticity.plasticity_net import gdags_pool_scores


@dataclass(frozen=True)
class FisherNSPConfig:
    in_dim: int = 5
    hidden_dim: int = 32
    lr: float = 3e-3
    weight_decay: float = 1e-4
    # Fisher competition trade-off & binary entropy temperature
    lambda_stab: float = 0.80
    tau_ent: float = 0.20
    alpha_snr: float = 1.00
    # Bi-directional geometric step scaling:
    #   - 3D center `mu_i`: [0.25, 3.50] quadratic damping-to-acceleration
    #   - 3D covariance `(s_i, q_i)`: [0.25, 1.00] sub-unitary damping
    gamma_geo_min: float = 0.25
    gamma_pos_max: float = 3.50
    gamma_cov_max: float = 1.00
    # Quota-invariant UPDATE topological densification gain
    eta_topo_max: float = 1.00
    # Online running EMA smoothing factor
    ema_alpha: float = 0.25
    # Subsample size per optimizer step for training `FisherPlasticityNet` (< 0.15 ms/step)
    train_sample_size: int = 65536


class FisherPlasticityNet(nn.Module):
    """Compact 3-layer MLP (`1,297` parameters) mapping 5-D Gaussian + Fisher state `z_i`
    to continuous plasticity `p_i in (0, 1)`.
    """

    def __init__(self, cfg: FisherNSPConfig = FisherNSPConfig()):
        super().__init__()
        self.cfg = cfg
        h = int(cfg.hidden_dim)
        self.norm = nn.LayerNorm(int(cfg.in_dim))
        self.fc1 = nn.Linear(int(cfg.in_dim), h)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, 1)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.2)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.2)
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc3.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.fc3.bias)

    def forward_logits(self, z: torch.Tensor) -> torch.Tensor:
        x = self.norm(z)
        x = F.silu(self.fc1(x))
        x = F.silu(self.fc2(x))
        return self.fc3(x).squeeze(-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(z))


@torch.no_grad()
def compute_fisher_quantities(
    is_hist: torch.Tensor,
    opacity: torch.Tensor,
    jb: torch.Tensor,
    ju: torch.Tensor,
    cnt_u: torch.Tensor,
    ema_gu_3d: torch.Tensor,
    ema_vu_3d: torch.Tensor,
    vb_ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-primitive positional Fisher informations `(F_{i,B}, F_{i,U})`
    and multi-view 3D geometric gradient SNR `eta_{i,U} in [0, 1)`.
    """
    op_sq = opacity.float().clamp(0.0, 1.0).square()
    hist_f = is_hist.float()
    fisher_b = hist_f * op_sq * jb.float().clamp_min(0.0)
    fisher_u = op_sq * ju.float().clamp_min(0.0)

    cu = cnt_u.float()
    # Multi-view degrees-of-freedom shrinkage `(C_U - 1)_+ / (C_U + 1)` prevents single-view false SNR=1
    mv_dof = (cu - 1.0).clamp_min(0.0) / (cu + 1.0)
    gu_norm = torch.linalg.vector_norm(ema_gu_3d.float(), dim=-1)
    denom = torch.sqrt((ema_vu_3d.float().clamp_min(0.0) + hist_f * vb_ref.float().clamp_min(0.0))) + 1e-12
    eta_u = (mv_dof * (gu_norm / denom)).clamp(0.0, 1.0)
    return fisher_b, fisher_u, eta_u


@torch.no_grad()
def build_fisher_nsp_features(
    opacity: torch.Tensor,
    log_max_scale: torch.Tensor,
    fisher_b: torch.Tensor,
    fisher_u: torch.Tensor,
    eta_u: torch.Tensor,
) -> torch.Tensor:
    """Assemble clean, zero-magic-constant 5-D feature vector `[M, 5]`:
        `[o_i, ln(s_{i,max}), ln(1 + F_{i,B}), ln(1 + F_{i,U}), eta_{i,U}]`.
    """
    z1 = opacity.float().clamp(0.0, 1.0)
    z2 = log_max_scale.float().clamp(-7.0, 4.6)
    z3 = torch.log1p(fisher_b.float().clamp_min(0.0))
    z4 = torch.log1p(fisher_u.float().clamp_min(0.0))
    z5 = eta_u.float().clamp(0.0, 1.0)
    return torch.stack((z1, z2, z3, z4, z5), dim=-1)


@torch.no_grad()
def compute_fisher_nsp_potentials(
    is_hist: torch.Tensor,
    op0: torch.Tensor,
    cnt_u: torch.Tensor,
    fisher_b: torch.Tensor,
    fisher_u: torch.Tensor,
    eta_u: torch.Tensor,
    alpha_snr: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dimensionless Fisher precision competition signals:
      - Historical stability cost : `Omega_{i,B} = b_i * o_i^(0) * F_{i,B} / (F_{i,B} + F_{i,U} + eps)`
      - Update reshaping gain     :
          * For historical primitives (`b_i = 1`): `1(C_{i,U} > 0) * ( [(F_{i,U} - F_{i,B}) / (F_{i,B} + F_{i,U} + eps)]_+ + alpha * eta_{i,U} )`
          * For newly seeded / spawned primitives (`b_i = 0`, where `F_{i,B} == 0`): `1.0 + alpha * eta_{i,U}`
            (zero historical Fisher constraint => full unconsolidated freedom even before next camera hit).
    """
    hist_f = is_hist.float()
    op0_f = op0.float().clamp(0.0, 1.0)
    fb = fisher_b.float().clamp_min(0.0)
    fu = fisher_u.float().clamp_min(0.0)
    tot_f = fb + fu + 1e-6

    omega_b = hist_f * op0_f * (fb / tot_f)
    res_gain = torch.relu(fu - fb) / tot_f
    has_u = (cnt_u > 0).float()
    eta_term = float(alpha_snr) * eta_u.float().clamp(0.0, 1.0)
    s_u_hist = has_u * (res_gain + eta_term)
    s_u_new = 1.0 + eta_term
    s_u = hist_f * s_u_hist + (1.0 - hist_f) * s_u_new
    return omega_b, s_u


def compute_fisher_variational_loss(
    logits: torch.Tensor,
    omega_b: torch.Tensor,
    s_u: torch.Tensor,
    cfg: FisherNSPConfig = FisherNSPConfig(),
    mask_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Variational competition objective `E[ p_i (lambda_stab * Omega_B - S_U) - tau_ent * H(p_i) ]`."""
    p = torch.sigmoid(logits)
    net_cost = float(cfg.lambda_stab) * omega_b.detach() - s_u.detach()
    neg_entropy = p * logits - F.softplus(logits)
    loss = p * net_cost + float(cfg.tau_ent) * neg_entropy
    if mask_weights is not None:
        w = mask_weights.float()
        return (loss * w).sum() / w.sum().clamp_min(1.0)
    return loss.mean()


@torch.no_grad()
def predict_fisher_plasticity_chunked(
    net: FisherPlasticityNet,
    is_hist: torch.Tensor,
    opacity: torch.Tensor,
    log_max_scale: torch.Tensor,
    jb: torch.Tensor,
    ju: torch.Tensor,
    cnt_u: torch.Tensor,
    ema_gu_3d: torch.Tensor,
    ema_vu_3d: torch.Tensor,
    vb_ref: torch.Tensor,
    chunk_size: int = 1_048_576,
) -> torch.Tensor:
    """Evaluate `p_i = f_theta(z_i)` across all `N` primitives in low-VRAM chunks."""
    n = int(is_hist.shape[0])
    out = torch.empty((n,), device=is_hist.device, dtype=torch.float32)
    was_training = net.training
    net.eval()
    try:
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            vb_s = vb_ref if vb_ref.ndim == 0 else vb_ref[s:e]
            fb, fu, eta = compute_fisher_quantities(
                is_hist[s:e],
                opacity[s:e],
                jb[s:e],
                ju[s:e],
                cnt_u[s:e],
                ema_gu_3d[s:e],
                ema_vu_3d[s:e],
                vb_s,
            )
            z = build_fisher_nsp_features(
                opacity[s:e],
                log_max_scale[s:e],
                fb,
                fu,
                eta,
            )
            out[s:e] = net(z)
    finally:
        if was_training:
            net.train()
    return out


@torch.no_grad()
def compute_fisher_densification_scores(
    p: torch.Tensor,
    win_grad_u: torch.Tensor,
    win_abs_u: torch.Tensor,
    win_denom_u: torch.Tensor,
    eta_topo_max: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simplified quota-invariant densification gate:
        `d_hat^* = eta_topo_max * p_i * d_{i,U}^*`
    Driven solely by UPDATE observations (`Pure_B` has `N_{i,U}^win = 0 => d_hat = 0`),
    eliminating historical window accumulators and replay-quota coupling.
    """
    eta = float(eta_topo_max) * p.clamp(0.0, 1.0)
    du_clone, du_split = gdags_pool_scores(win_grad_u, win_abs_u, win_denom_u)
    return eta * du_clone, eta * du_split
