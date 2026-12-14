#!/usr/bin/env python3
"""Lightweight Neural Stability-Plasticity Gate (`NSP-Net` / `PlasticityNet`) for Continual 3DGS.

Replaces hand-crafted region thresholds, multi-parameter excess subtraction rules, and
parent-retaining split heuristics with a single ~1.4k-parameter MLP `f_theta(z_i) -> p_i in (0, 1)`
trained online directly from the alternating `BASE` / `UPDATE` camera stream.

A single continuous scalar plasticity `p_i = f_theta(z_i)` unifies all primitive regimes:
  (1) Pure Historical (`Pure_B`): `p_i -> 0` -> stabilizes 3D geometry & suppresses bloat;
  (2a) Consistent Co-Visible (`Shared`): free SH appearance adaptation while `p_i -> 0`
       anchors 3D geometry & prevents redundant cloning/splitting;
  (2b) Discrepant or Under-Resolved Co-Visible (`Shared` / horizon coarse splats): `p_i -> 1`
       unlocks full 3D geometric reshaping and clean LAS delete-parent splitting;
  (3) Newly Seeded Extension (`G_seed` & spawned children): `p_i -> 1` recovers full
       `GDAGS + LAS` densification for high-frequency detail reconstruction.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NSPConfig:
    in_dim: int = 8
    hidden_dim: int = 32
    lr: float = 3e-3
    weight_decay: float = 1e-4
    # Continual variational trade-off: historical stability weight & entropy temperature
    lambda_stab: float = 1.0
    tau_ent: float = 0.20
    # Bi-directional geometric Adam step modulation (`gamma_geo_min` brake -> `gamma_pos_max` accelerator)
    gamma_geo_min: float = 0.35
    gamma_pos_max: float = 1.00
    gamma_cov_max: float = 1.00
    # Bi-directional topological densification gain (`eta_topo_max > 1` reinvests freed capacity into UPDATE)
    eta_topo_max: float = 1.00
    # Natural unconsolidated plasticity drive for 0-iter seeds & newly spawned primitives (`1 - is_hist`)
    unconsolidated_prior: float = 0.00
    # Online running EMA smoothing factor for per-primitive view statistics
    ema_alpha: float = 0.25
    # Subsample size per optimizer step for training `PlasticityNet` (< 0.2 ms/step)
    train_sample_size: int = 65536
    # Native 3DGS densification threshold reference scale
    grad_threshold: float = 0.0002
    # Route-1 consolidated historical protection switches (default False for exact legacy reproduction)
    protect_consolidated_split: bool = False
    protect_consolidated_prune: bool = False


class PlasticityNet(nn.Module):
    """Compact 3-layer MLP (`1,393` parameters) mapping 8-D primitive physical state `z_i`
    to continuous geometric & topological plasticity `p_i in (0, 1)`.
    """

    def __init__(self, cfg: NSPConfig = NSPConfig()):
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
        # Small final layer init so initial plasticity starts smoothly near p_i ≈ 0.5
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
def build_nsp_features(
    is_hist: torch.Tensor,
    op0: torch.Tensor,
    cnt_b: torch.Tensor,
    cnt_u: torch.Tensor,
    rad_b: torch.Tensor,
    rad_u: torch.Tensor,
    ema_gu: torch.Tensor,
    ema_au: torch.Tensor,
    ema_ab: torch.Tensor,
    max_scale_3d: torch.Tensor,
    grad_threshold: float = 0.0002,
) -> torch.Tensor:
    """Assemble smooth, bounded, threshold-free 8-D physical state tensor `[M, 8]`."""
    tau_g = max(float(grad_threshold), 1e-8)
    cb = cnt_b.float()
    cu = cnt_u.float()
    rb = rad_b.float()
    ru = rad_u.float()
    gu = ema_gu.float()
    au = ema_au.float()
    ab = ema_ab.float()

    # 1. Historical optical anchor prior (0 for Stage-2 seeds & newly spawned primitives)
    z1 = is_hist.float() * op0.float().clamp(0.0, 1.0)
    # 2. Continuous incremental exposure share in [0, 1)
    z2 = cu / (cb + cu + 1.0)
    # 3. Log multi-view UPDATE support
    z3 = torch.log1p(cu) * 0.25
    # 4. 3D metric log-scale (clamped to avoid -inf)
    z4 = torch.log(max_scale_3d.float().clamp(1e-3, 100.0)) * 0.5
    # 5. Cross-phase 2D pixel footprint magnification log((r_U + 1) / (r_B + 1))
    z5 = torch.log((ru + 1.0) / (rb + 1.0)).clamp(-3.0, 3.0)
    # 6. Normalized UPDATE absolute gradient intensity
    z6 = torch.log1p((au / tau_g).clamp(0.0, 50.0))
    # 7. UPDATE gradient directional coherence g_U / a_U in [0, 1] (low on coarse blobs needing split)
    coh_u = torch.where(cu > 0, (gu / (au + 1e-8)).clamp(0.0, 1.0), torch.ones_like(gu))
    z7 = coh_u
    # 8. Cross-phase absolute gradient log-ratio
    eps_g = 0.2 * tau_g
    z8 = torch.log((au + eps_g) / (ab + eps_g)).clamp(-4.0, 4.0)

    return torch.stack((z1, z2, z3, z4, z5, z6, z7, z8), dim=-1)


@torch.no_grad()
def compute_nsp_potentials(
    is_hist: torch.Tensor,
    op0: torch.Tensor,
    cnt_u: torch.Tensor,
    rad_b: torch.Tensor,
    rad_u: torch.Tensor,
    ema_gu: torch.Tensor,
    ema_au: torch.Tensor,
    ema_ab: torch.Tensor,
    grad_threshold: float = 0.0002,
    unconsolidated_prior: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dimensionless historical stability potential `Omega_B >= 0` and
    Nyquist-calibrated incremental geometric reshaping demand `S_U >= 0`.
    """
    tau_g = max(float(grad_threshold), 1e-8)
    hist_f = is_hist.float()
    op0_f = op0.float().clamp(0.0, 1.0)
    cu = cnt_u.float()
    rb = rad_b.float().clamp_min(0.0)
    ru = rad_u.float().clamp_min(0.0)
    gu = ema_gu.float().clamp_min(0.0)
    au = ema_au.float().clamp_min(0.0)
    ab = ema_ab.float().clamp_min(0.0)

    # Historical spatial resolution adequacy: 1.0 in Pure_B (ru=0), ~0.5 at equal GSD,
    # and drops smoothly toward 0 when UPDATE resolves a coarse horizon splat much closer (ru >> rb).
    res_share_b = (rb + 1.0) / (rb + ru + 1.0)
    omega_b = hist_f * op0_f * res_share_b

    # Nyquist frequency coverage of BASE relative to UPDATE in [0, 1]
    kappa_nyquist = (rb / (ru + 1.0)).clamp(0.0, 1.0)

    # GDAGS directional-cancellation-aware effective drive on UPDATE
    coh_u = (gu / (au + 1e-8)).clamp(0.0, 1.0)
    w_u = 0.8 + 25.0 * (1.0 - coh_u).pow(15)
    eff_drive_u = torch.maximum(au, gu * w_u)

    # Deduct steady-state BASE texture/foliage noise only up to BASE's Nyquist coverage
    excess_u = torch.relu(eff_drive_u - hist_f * kappa_nyquist * ab)
    s_u_obs = torch.where(cu > 0, (excess_u / tau_g).clamp(0.0, 6.0), torch.zeros_like(au))
    s_u = (s_u_obs + (1.0 - hist_f) * float(unconsolidated_prior)).clamp(0.0, 6.0)
    return omega_b, s_u


def compute_nsp_variational_loss(
    logits: torch.Tensor,
    omega_b: torch.Tensor,
    s_u: torch.Tensor,
    cfg: NSPConfig = NSPConfig(),
    mask_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact numerically-stable continual variational objective:
        E[ p_i * (lambda_stab * Omega_B - S_U) - tau_ent * H(p_i) ]
    using exact log-space identity `-H(sigma(l)) = sigma(l) * l - softplus(l)`.
    Supports optional `mask_weights` for zero-sync fixed-size GPU sampling.
    """
    p = torch.sigmoid(logits)
    net_cost = float(cfg.lambda_stab) * omega_b.detach() - s_u.detach()
    neg_entropy = p * logits - F.softplus(logits)
    loss = p * net_cost + float(cfg.tau_ent) * neg_entropy
    if mask_weights is not None:
        w = mask_weights.float()
        return (loss * w).sum() / w.sum().clamp_min(1.0)
    return loss.mean()


@torch.no_grad()
def predict_plasticity_chunked(
    net: PlasticityNet,
    is_hist: torch.Tensor,
    op0: torch.Tensor,
    cnt_b: torch.Tensor,
    cnt_u: torch.Tensor,
    rad_b: torch.Tensor,
    rad_u: torch.Tensor,
    ema_gu: torch.Tensor,
    ema_au: torch.Tensor,
    ema_ab: torch.Tensor,
    max_scale_3d: torch.Tensor,
    grad_threshold: float = 0.0002,
    chunk_size: int = 1_048_576,
) -> torch.Tensor:
    """Evaluate `p_i = f_theta(z_i)` across all `N` primitives in low-VRAM chunks (`< 40 MB`)."""
    n = int(is_hist.shape[0])
    out = torch.empty((n,), device=is_hist.device, dtype=torch.float32)
    was_training = net.training
    net.eval()
    try:
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            z = build_nsp_features(
                is_hist[s:e],
                op0[s:e],
                cnt_b[s:e],
                cnt_u[s:e],
                rad_b[s:e],
                rad_u[s:e],
                ema_gu[s:e],
                ema_au[s:e],
                ema_ab[s:e],
                max_scale_3d[s:e],
                grad_threshold=grad_threshold,
            )
            out[s:e] = net(z)
    finally:
        if was_training:
            net.train()
    return out


@torch.no_grad()
def gdags_pool_scores(
    grad_accum: torch.Tensor,
    abs_accum: torch.Tensor,
    denom: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute native GDAGS `(d_clone, d_split)` for a single pool (`U` or `B`)."""
    d = denom.squeeze(-1)
    has_obs = d > 0
    df = d.clamp_min(1).float()
    g = torch.where(has_obs, grad_accum.squeeze(-1) / df, torch.zeros_like(df))
    a = torch.where(has_obs, abs_accum.squeeze(-1) / df, torch.zeros_like(df))
    c = torch.where(has_obs, ((g + 1e-12) / (a + 1e-12)).clamp(0.0, 1.0), torch.ones_like(df))
    w = torch.where(has_obs, 0.8 + 25.0 * (1.0 - c).pow(15), torch.ones_like(df))
    d_clone = torch.where(has_obs, g / w, torch.zeros_like(df))
    d_split = torch.where(has_obs, g * w, torch.zeros_like(df))
    return d_clone, d_split


@torch.no_grad()
def compute_nsp_densification_scores(
    p: torch.Tensor,
    win_grad_u: torch.Tensor,
    win_abs_u: torch.Tensor,
    win_denom_u: torch.Tensor,
    win_grad_b: torch.Tensor,
    win_abs_b: torch.Tensor,
    win_denom_b: torch.Tensor,
    eta_topo_max: float = 1.0,
    is_hist: torch.Tensor | None = None,
    protect_consolidated_split: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth, branch-free, quota-invariant bi-directional GDAGS score modulation:
        d_hat = (eta_topo_max * p_i) * ( has_U * d_U + w_B_only * d_B )
    When `protect_consolidated_split=True`, historical primitives (`is_hist`) use cubic
    suppression `p_i^3` so GDAGS directional weight `w <= 25.8` cannot falsely split
    consolidated Base surfaces (`p_i ~ 0.15-0.30`).
    """
    p_c = p.clamp(0.0, 1.0)
    if protect_consolidated_split and is_hist is not None:
        p_eff = torch.where(is_hist, p_c * p_c * p_c, p_c)
    else:
        p_eff = p_c
    eta = float(eta_topo_max) * p_eff
    du_clone, du_split = gdags_pool_scores(win_grad_u, win_abs_u, win_denom_u)
    db_clone, db_split = gdags_pool_scores(win_grad_b, win_abs_b, win_denom_b)

    nu = win_denom_u.squeeze(-1).float()
    nb = win_denom_b.squeeze(-1).float()
    has_u = nu / (nu + 1e-6)
    w_b_only = (1.0 - has_u) * (nb / (nb + 2.0))

    d_clone = eta * (has_u * du_clone + w_b_only * db_clone)
    d_split = eta * (has_u * du_split + w_b_only * db_split)
    return d_clone, d_split
