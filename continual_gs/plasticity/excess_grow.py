#!/usr/bin/env python3
"""Core operators for Evidence-Protected Excess Grow (Innovation 2).

Unifies four heterogeneous Gaussian behaviors during incremental 3DGS updates
under two continuous per-primitive physical states (rho_i, g_{i,B}^{(0)}):

1. Evidence-Revocable Protection Weight:
       rho_i = h_i * (1 - c_i * e_i)  in [0, 1]
   - h_i in [0, 1]: pre-seeding historical Beer-Lambert effective rendering
     contribution on I_B, saturated at W_anchor (h_i = 0 for new seeds).
   - e_i in [0, 1]: post-seeding geometric discrepancy intensity against
     Part 1's bilaterally modulated surface Z_hat(u) +/- delta(u) on I_U.
   - c_i in [0, 1]: multi-view corroboration confidence across I_U (single-view
     votes capped at 1 so >= 2 distinct confident views are required to begin
     revoking historical protection).

2. Quota-Decoupled Excess Gradient Score:
       d_i = lambda_U * g_bar_{i,U} + lambda_B * [g_bar_{i,B} - rho_i * g_{i,B}^{(0)}]_+
   (plus diagnostic symmetric shared-texture baseline variant:
       d_i^sym = lambda_U * [g_bar_{i,U} - rho_i * g_{i,B}^{(0)}]_+
               + lambda_B * [g_bar_{i,B} - rho_i * g_{i,B}^{(0)}]_+ )

3. Nominal Optical-Thickness Partition Split & Viability Gate:
       alpha_i^parent = 1 - (1 - alpha_i)^{w_p},
       alpha_i^child  = 1 - (1 - alpha_i)^{(1 - w_p) / 2},   w_p = rho_i
   satisfying exact center Beer-Lambert transmittance factor conservation:
       (1 - alpha_i^parent) * (1 - alpha_i^child)^2 == 1 - alpha_i.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class GrowConfig:
    # Historical rendering weight saturation (in effective full-opacity pixels across I_B)
    w_anchor: float = 20.0
    # Per-view confidence-weighted visibility unit for multi-view vote capping
    m0_view: float = 2.0
    # Effective multi-view count for full conflict confidence (c_i = 0 at <=1 view, 1 at >=n_mv views)
    n_mv: float = 4.0
    # Relative excess conflict ramp beyond +/- delta(u)
    kappa_conflict: float = 2.0
    # Decoupled excess score weights
    lambda_u: float = 1.0
    lambda_b: float = 1.0
    # Densification thresholds (matching CLM-GS native defaults)
    grad_threshold: float = 0.0002
    percent_dense: float = 0.001
    min_opacity: float = 0.005
    # LAS geometry & parent-removal boundary
    las_split_distance: float = 0.45
    las_opacity_reduction: float = 0.60
    rho_delete_max: float = 0.05
    # Grow-v2/v3: boundary-consistent cancellation-aware plasticity (exact GDAGS+LAS at rho_eff=0)
    enable_absgrad_u: bool = False
    w_split_prot_max: float = 4.0
    gamma_u_deduct: float = 0.50
    wp_retain_max: float = 1.0
    align_plastic_las_opacity: bool = False
    tau_u_exposure: float = 0.0
    convex_pool_weights: bool = False


@triton.jit
def _beer_lambert_contrib_kernel(
    means2d_ptr,        # [nnz, 2] float32
    conics_ptr,         # [nnz, 3] float32
    opacities_ptr,      # [nnz] float32
    isect_offsets_ptr,  # [tile_h, tile_w] int32
    flatten_ids_ptr,    # [n_isects] int32
    out_w_ptr,          # [nnz] float32 atomic accum: sum_u T(u, <gid) * alpha_gid(u)
    H: tl.constexpr,
    W: tl.constexpr,
    tile_w: tl.constexpr,
    tile_h: tl.constexpr,
    n_isects,
    TILE_SIZE: tl.constexpr,
):
    """Exact Beer-Lambert per-Gaussian rendering contribution accumulator."""
    tx = tl.program_id(0)
    ty = tl.program_id(1)

    ox = tx * TILE_SIZE + tl.arange(0, TILE_SIZE)
    oy = ty * TILE_SIZE + tl.arange(0, TILE_SIZE)
    px_i = ox[None, :]
    py_i = oy[:, None]
    inside = (px_i < W) & (py_i < H)

    px = px_i.to(tl.float32) + 0.5
    py = py_i.to(tl.float32) + 0.5

    tile_id = ty * tile_w + tx
    start = tl.load(isect_offsets_ptr + tile_id)
    end = tl.where(
        tile_id + 1 < tile_h * tile_w,
        tl.load(isect_offsets_ptr + tile_id + 1),
        n_isects,
    )

    T_cur = tl.full((TILE_SIZE, TILE_SIZE), 1.0, dtype=tl.float32)
    alive = inside

    for idx in range(start, end):
        gid = tl.load(flatten_ids_ptr + idx)
        mx = tl.load(means2d_ptr + gid * 2 + 0)
        my = tl.load(means2d_ptr + gid * 2 + 1)
        ca = tl.load(conics_ptr + gid * 3 + 0)
        cb = tl.load(conics_ptr + gid * 3 + 1)
        cc = tl.load(conics_ptr + gid * 3 + 2)
        gop = tl.load(opacities_ptr + gid)

        dx = mx - px
        dy = my - py
        sigma = 0.5 * (ca * dx * dx + cc * dy * dy) + cb * dx * dy
        raw_alpha = gop * tl.exp(-tl.maximum(sigma, 0.0))
        alpha = tl.minimum(0.999, raw_alpha)
        valid_splat = alive & (sigma >= 0.0) & (alpha >= (1.0 / 255.0))

        one_minus_a = tl.where(valid_splat, 1.0 - alpha, 1.0)
        next_T = T_cur * one_minus_a
        stop_now = valid_splat & (next_T < 1e-4)

        accept = valid_splat & (~stop_now)
        w_pix = tl.where(accept, T_cur * alpha, 0.0)
        w_tile = tl.sum(w_pix)
        if w_tile > 0.0:
            tl.atomic_add(out_w_ptr + gid, w_tile)

        T_cur = tl.where(accept, next_T, T_cur)
        alive = alive & (~stop_now)


@triton.jit
def _beer_lambert_conflict_kernel(
    means2d_ptr,        # [nnz, 2] float32
    conics_ptr,         # [nnz, 3] float32
    depths_ptr,         # [nnz] float32
    opacities_ptr,      # [nnz] float32
    isect_offsets_ptr,  # [tile_h, tile_w] int32
    flatten_ids_ptr,    # [n_isects] int32
    z_hat_ptr,          # [H * W] float32
    delta_ptr,          # [H * W] float32
    conf_w_ptr,         # [H * W] float32
    out_w_vis_ptr,      # [nnz] float32: sum_u omega_{i,v}(u)
    out_m_conf_ptr,     # [nnz] float32: sum_u omega_{i,v}(u) * W(u)
    out_err_num_ptr,    # [nnz] float32: sum_u omega_{i,v}(u) * W(u) * eps(u)
    out_front_num_ptr,  # [nnz] float32: foreground floater part (gz < z_hat - delta)
    inv_kappa: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    tile_w: tl.constexpr,
    tile_h: tl.constexpr,
    n_isects,
    TILE_SIZE: tl.constexpr,
):
    """Exact Beer-Lambert per-Gaussian geometric conflict accumulator against Z_hat(u)."""
    tx = tl.program_id(0)
    ty = tl.program_id(1)

    ox = tx * TILE_SIZE + tl.arange(0, TILE_SIZE)
    oy = ty * TILE_SIZE + tl.arange(0, TILE_SIZE)
    px_i = ox[None, :]
    py_i = oy[:, None]
    inside = (px_i < W) & (py_i < H)

    pix_idx = py_i * W + px_i
    px = px_i.to(tl.float32) + 0.5
    py = py_i.to(tl.float32) + 0.5

    z_target = tl.load(z_hat_ptr + pix_idx, mask=inside, other=0.0)
    delta = tl.load(delta_ptr + pix_idx, mask=inside, other=1.0)
    w_conf = tl.load(conf_w_ptr + pix_idx, mask=inside, other=0.0)
    has_target = inside & (z_target > 1e-4) & (w_conf > 1e-5)

    tile_id = ty * tile_w + tx
    start = tl.load(isect_offsets_ptr + tile_id)
    end = tl.where(
        tile_id + 1 < tile_h * tile_w,
        tl.load(isect_offsets_ptr + tile_id + 1),
        n_isects,
    )

    T_cur = tl.full((TILE_SIZE, TILE_SIZE), 1.0, dtype=tl.float32)
    alive = inside

    for idx in range(start, end):
        gid = tl.load(flatten_ids_ptr + idx)
        mx = tl.load(means2d_ptr + gid * 2 + 0)
        my = tl.load(means2d_ptr + gid * 2 + 1)
        ca = tl.load(conics_ptr + gid * 3 + 0)
        cb = tl.load(conics_ptr + gid * 3 + 1)
        cc = tl.load(conics_ptr + gid * 3 + 2)
        gz = tl.load(depths_ptr + gid)
        gop = tl.load(opacities_ptr + gid)

        dx = mx - px
        dy = my - py
        sigma = 0.5 * (ca * dx * dx + cc * dy * dy) + cb * dx * dy
        raw_alpha = gop * tl.exp(-tl.maximum(sigma, 0.0))
        alpha = tl.minimum(0.999, raw_alpha)
        valid_splat = alive & (sigma >= 0.0) & (alpha >= (1.0 / 255.0))

        one_minus_a = tl.where(valid_splat, 1.0 - alpha, 1.0)
        next_T = T_cur * one_minus_a
        stop_now = valid_splat & (next_T < 1e-4)

        accept = valid_splat & (~stop_now)
        omega = tl.where(accept, T_cur * alpha, 0.0)
        w_tile = tl.sum(omega)
        if w_tile > 0.0:
            tl.atomic_add(out_w_vis_ptr + gid, w_tile)

            m_pix = tl.where(accept & has_target, omega * w_conf, 0.0)
            m_tile = tl.sum(m_pix)
            if m_tile > 0.0:
                tl.atomic_add(out_m_conf_ptr + gid, m_tile)
                diff = tl.abs(gz - z_target) - delta
                eps_val = tl.minimum(1.0, tl.maximum(0.0, diff * inv_kappa / tl.maximum(delta, 1e-4)))
                err_tile = tl.sum(m_pix * eps_val)
                if err_tile > 0.0:
                    tl.atomic_add(out_err_num_ptr + gid, err_tile)
                    front_pix = tl.where(gz < (z_target - delta), m_pix * eps_val, 0.0)
                    front_tile = tl.sum(front_pix)
                    if front_tile > 0.0:
                        tl.atomic_add(out_front_num_ptr + gid, front_tile)

        T_cur = tl.where(accept, next_T, T_cur)
        alive = alive & (~stop_now)


@torch.no_grad()
def query_view_gaussian_contribution(
    means2d_packed: torch.Tensor,
    conics_packed: torch.Tensor,
    opacities_packed: torch.Tensor,
    isect_offsets: torch.Tensor,
    flatten_ids: torch.Tensor,
    width: int,
    height: int,
) -> torch.Tensor:
    """Return exact per-visible-Gaussian Beer-Lambert rendering weight [nnz]."""
    nnz = int(means2d_packed.shape[0])
    out_w = torch.zeros((nnz,), device=means2d_packed.device, dtype=torch.float32)
    n_isects = int(flatten_ids.numel())
    if nnz == 0 or n_isects == 0:
        return out_w

    tile_h, tile_w = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    _beer_lambert_contrib_kernel[(tile_w, tile_h)](
        means2d_packed.contiguous(),
        conics_packed.contiguous(),
        opacities_packed.contiguous(),
        isect_offsets.reshape(tile_h, tile_w).contiguous(),
        flatten_ids.contiguous(),
        out_w,
        H=height,
        W=width,
        tile_w=tile_w,
        tile_h=tile_h,
        n_isects=n_isects,
        TILE_SIZE=16,
    )
    return out_w


@torch.no_grad()
def query_view_gaussian_conflict(
    means2d_packed: torch.Tensor,
    conics_packed: torch.Tensor,
    depths_packed: torch.Tensor,
    opacities_packed: torch.Tensor,
    isect_offsets: torch.Tensor,
    flatten_ids: torch.Tensor,
    z_hat: torch.Tensor,
    valid_z: torch.Tensor,
    conf_w: torch.Tensor,
    delta: torch.Tensor,
    kappa_conflict: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Return per-visible-Gaussian visibility and depth-conflict stats [nnz]."""
    nnz = int(means2d_packed.shape[0])
    device = means2d_packed.device
    out_w_vis = torch.zeros((nnz,), device=device, dtype=torch.float32)
    out_m_conf = torch.zeros((nnz,), device=device, dtype=torch.float32)
    out_err_num = torch.zeros((nnz,), device=device, dtype=torch.float32)
    out_front_num = torch.zeros((nnz,), device=device, dtype=torch.float32)

    n_isects = int(flatten_ids.numel())
    if nnz == 0 or n_isects == 0:
        return {
            "w_vis": out_w_vis,
            "m_conf": out_m_conf,
            "err_num": out_err_num,
            "front_num": out_front_num,
        }

    height, width = int(z_hat.shape[0]), int(z_hat.shape[1])
    z_query = torch.where(valid_z, z_hat, torch.zeros_like(z_hat)).contiguous()
    w_query = torch.where(valid_z, conf_w.clamp(0.0, 1.0), torch.zeros_like(conf_w)).contiguous()
    tile_h, tile_w = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])

    _beer_lambert_conflict_kernel[(tile_w, tile_h)](
        means2d_packed.contiguous(),
        conics_packed.contiguous(),
        depths_packed.contiguous(),
        opacities_packed.contiguous(),
        isect_offsets.reshape(tile_h, tile_w).contiguous(),
        flatten_ids.contiguous(),
        z_query.reshape(-1),
        delta.contiguous().reshape(-1),
        w_query.reshape(-1),
        out_w_vis,
        out_m_conf,
        out_err_num,
        out_front_num,
        inv_kappa=1.0 / max(float(kappa_conflict), 1e-4),
        H=height,
        W=width,
        tile_w=tile_w,
        tile_h=tile_h,
        n_isects=n_isects,
        TILE_SIZE=16,
    )
    return {
        "w_vis": out_w_vis,
        "m_conf": out_m_conf,
        "err_num": out_err_num,
        "front_num": out_front_num,
    }


def compute_protection_weights(
    w_hist_base: torch.Tensor,
    m_conf_sum_u: torch.Tensor,
    err_num_sum_u: torch.Tensor,
    n_eff_views_u: torch.Tensor,
    is_seed: torch.Tensor,
    cfg: GrowConfig = GrowConfig(),
) -> dict[str, torch.Tensor]:
    """Synthesize h_i, c_i, e_i, and rho_i = h_i * (1 - c_i * e_i) in [0, 1]."""
    h = (w_hist_base / max(float(cfg.w_anchor), 1e-6)).clamp(0.0, 1.0)
    h = torch.where(is_seed, torch.zeros_like(h), h)

    e = (err_num_sum_u / (m_conf_sum_u + 1e-8)).clamp(0.0, 1.0)
    c = ((n_eff_views_u - 1.0) / max(float(cfg.n_mv) - 1.0, 1e-6)).clamp(0.0, 1.0)
    rho = (h * (1.0 - c * e)).clamp(0.0, 1.0)
    return {"h": h, "c": c, "e": e, "rho": rho}


def compute_excess_densification_score(
    g_bar_u: torch.Tensor,
    g_bar_b: torch.Tensor,
    g0_b: torch.Tensor,
    rho: torch.Tensor,
    cfg: GrowConfig = GrowConfig(),
    deduct_on_u: bool = False,
) -> torch.Tensor:
    """Compute decoupled excess gradient score d_i.

    Default (`deduct_on_u=False`):
        d_i = lambda_U * g_bar_{i,U} + lambda_B * relu(g_bar_{i,B} - rho_i * g_{i,B}^{(0)})
    Symmetric diagnostic (`deduct_on_u=True`):
        d_i = lambda_U * relu(g_bar_{i,U} - rho_i * g_{i,B}^{(0)})
            + lambda_B * relu(g_bar_{i,B} - rho_i * g_{i,B}^{(0)})
    """
    baseline = rho * g0_b
    excess_b = torch.relu(g_bar_b - baseline)
    term_u = torch.relu(g_bar_u - baseline) if deduct_on_u else g_bar_u
    return float(cfg.lambda_u) * term_u + float(cfg.lambda_b) * excess_b


def quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    """Convert normalized wxyz quaternions [N, 4] to 3x3 rotation matrices [N, 3, 3]."""
    q = torch.nn.functional.normalize(quats, dim=-1)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.empty((q.shape[0], 3, 3), device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - r * z)
    R[:, 0, 2] = 2.0 * (x * z + r * y)
    R[:, 1, 0] = 2.0 * (x * y + r * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - r * x)
    R[:, 2, 0] = 2.0 * (x * z - r * y)
    R[:, 2, 1] = 2.0 * (y * z + r * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def nominal_optical_partition(
    alpha: torch.Tensor,
    w_parent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact nominal optical-thickness partition across 1 parent + 2 children.

    Given activated opacity alpha in (0, 1) and parent share w_p in [0, 1]:
        alpha_parent = 1 - (1 - alpha)^{w_p}
        alpha_child  = 1 - (1 - alpha)^{(1 - w_p) / 2}
    Exact identity:
        (1 - alpha_parent) * (1 - alpha_child)^2 == 1 - alpha
    Computed in log1p space for numerical precision across small & large alpha.
    """
    a = alpha.clamp(1e-7, 1.0 - 1e-6)
    wp = w_parent.clamp(0.0, 1.0)
    wc = 0.5 * (1.0 - wp)
    log_trans = torch.log1p(-a)  # -tau_i <= 0
    alpha_parent = -torch.expm1(wp * log_trans)
    alpha_child = -torch.expm1(wc * log_trans)
    return alpha_parent, alpha_child


def las_child_geometry(
    xyz: torch.Tensor,
    scales: torch.Tensor,
    quats: torch.Tensor,
    split_distance: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct deterministic Long-Axis Split (+axis, then -axis) child geometry.

    Matches `training/clm_gs/long_axis_split.py::long_axis_children` in activated
    parameter space:
      - child centers shift by +/- 3 * d * s_long along local longest axis;
      - longest scale *= (1 - d); other two scales *= sqrt(1 - d^2).
    """
    d = float(split_distance)
    longest, axis = scales.max(dim=1, keepdim=True)
    axis_mask = torch.zeros_like(scales, dtype=torch.bool).scatter(1, axis, True)
    offsets = scales * axis_mask * (3.0 * d)
    offsets = torch.cat((offsets, -offsets), dim=0)
    rots = quat_to_rotmat(quats).repeat(2, 1, 1)
    child_xyz = torch.bmm(rots, offsets.unsqueeze(-1)).squeeze(-1) + xyz.repeat(2, 1)

    rate_h = math.sqrt(max(1.0 - d * d, 1e-6))
    rate_w = max(1.0 - d, 1e-6)
    mod_scales = scales.clone().scatter(1, axis, longest * (rate_w / rate_h)) * rate_h
    child_scales = mod_scales.repeat(2, 1)
    child_quats = quats.repeat(2, 1)
    return child_xyz, child_scales, child_quats


@torch.no_grad()
def execute_split_operator(
    state: dict[str, torch.Tensor],
    split_mask: torch.Tensor,
    mode: str,
    rho: torch.Tensor | None = None,
    cfg: GrowConfig = GrowConfig(),
    rng_seed: int = 0,
    apply_ordinary_prune: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, int | float]]:
    """Apply a Split operator to activated Gaussian tensors without optimizer steps.

    `state` keys:
      - `means`: [N, 3] float32 (GPU)
      - `scales`: [N, 3] float32 activated >0 (GPU)
      - `quats`: [N, 4] float32 normalized wxyz (GPU)
      - `opacities`: [N] float32 activated in (0, 1) (GPU)
      - `shs`: [N, K, 3] float16/float32 (CPU or GPU)

    Supported `mode`:
      - `"original_random"`: native 3DGS Gaussian sampling, scale / 1.6, alpha_child = alpha, delete parent
      - `"las_r06"`: LAS geometry, alpha_child = 0.6 * alpha, delete parent
      - `"las_opt_2way"`: LAS geometry, alpha_child = 1 - sqrt(1 - alpha) (w_p = 0), delete parent
      - `"protected_no_gate"`: w_p = rho_i (delete parent if rho_i <= rho_delete_max, else keep parent
        in-place with alpha_parent and spawn 2 LAS children with alpha_child; no min_opacity gate)
      - `"protected_viable_gate"`: same as `"protected_no_gate"`, but parents with rho_i > rho_delete_max
        whose child opacity would fall below `cfg.min_opacity` skip splitting (zero opacity bleed)
    """
    N_before = int(state["means"].shape[0])
    sel_idx = torch.nonzero(split_mask, as_tuple=False).squeeze(-1)
    n_candidates = int(sel_idx.numel())
    device = state["means"].device
    sh_dev = state["shs"].device

    if n_candidates == 0:
        out = {k: v.clone() for k, v in state.items()}
        pruned_total = 0
        if apply_ordinary_prune:
            keep = out["opacities"] >= float(cfg.min_opacity)
            pruned_total = int((~keep).sum().item())
            keep_sh = keep.to(sh_dev)
            out = {
                "means": out["means"][keep],
                "scales": out["scales"][keep],
                "quats": out["quats"][keep],
                "opacities": out["opacities"][keep],
                "shs": out["shs"][keep_sh],
            }
        return out, {
            "n_before": N_before,
            "n_candidates": 0,
            "skipped_by_viability_gate": 0,
            "active_split_parents": 0,
            "parents_retained": 0,
            "parents_deleted": 0,
            "spawned_children": 0,
            "children_below_min_opacity": 0,
            "weakened_orphan_parents": 0,
            "ordinary_pruned_total": pruned_total,
            "n_after": int(out["means"].shape[0]),
        }

    skipped_gate = 0
    if mode in ("original_random", "las_r06", "las_opt_2way"):
        active_idx = sel_idx
        p_alpha = state["opacities"][active_idx]
        if mode == "original_random":
            gen = torch.Generator(device=device)
            gen.manual_seed(int(rng_seed))
            p_scales = state["scales"][active_idx]
            stds = p_scales.repeat(2, 1)
            samples = torch.normal(mean=torch.zeros_like(stds), std=stds, generator=gen)
            rots = quat_to_rotmat(state["quats"][active_idx]).repeat(2, 1, 1)
            c_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + state["means"][active_idx].repeat(2, 1)
            c_scales = p_scales.repeat(2, 1) / 1.6
            c_quats = state["quats"][active_idx].repeat(2, 1)
            c_alpha_single = p_alpha
        elif mode == "las_r06":
            c_xyz, c_scales, c_quats = las_child_geometry(
                state["means"][active_idx],
                state["scales"][active_idx],
                state["quats"][active_idx],
                split_distance=cfg.las_split_distance,
            )
            c_alpha_single = (p_alpha * float(cfg.las_opacity_reduction)).clamp(1e-7, 1.0 - 1e-6)
        else:
            c_xyz, c_scales, c_quats = las_child_geometry(
                state["means"][active_idx],
                state["scales"][active_idx],
                state["quats"][active_idx],
                split_distance=cfg.las_split_distance,
            )
            _, c_alpha_single = nominal_optical_partition(p_alpha, torch.zeros_like(p_alpha))

        c_alpha = c_alpha_single.repeat(2)
        c_shs = state["shs"][active_idx.to(sh_dev)].repeat(2, 1, 1)

        keep_parent_mask = torch.ones((N_before,), device=device, dtype=torch.bool)
        keep_parent_mask[active_idx] = False
        new_opacities_base = state["opacities"]

        parents_retained = 0
        parents_deleted = int(active_idx.numel())
        weakened_orphans = 0

    elif mode in ("protected_no_gate", "protected_viable_gate"):
        if rho is None:
            raise ValueError(f"rho is required for mode={mode}")
        p_rho_raw = rho[sel_idx].clamp(0.0, 1.0)
        p_alpha_raw = state["opacities"][sel_idx]
        is_plastic = p_rho_raw <= float(cfg.rho_delete_max)
        wp_raw = torch.where(is_plastic, torch.zeros_like(p_rho_raw), p_rho_raw)
        _, c_alpha_preview = nominal_optical_partition(p_alpha_raw, wp_raw)

        if mode == "protected_viable_gate":
            # Protected anchors whose remaining child share cannot clear min_opacity skip splitting
            viable = is_plastic | (c_alpha_preview >= float(cfg.min_opacity))
            skipped_gate = int((~viable).sum().item())
            active_idx = sel_idx[viable]
            wp = wp_raw[viable]
            is_plastic_act = is_plastic[viable]
        else:
            active_idx = sel_idx
            wp = wp_raw
            is_plastic_act = is_plastic

        if active_idx.numel() == 0:
            out = {k: v.clone() for k, v in state.items()}
            pruned_total = 0
            if apply_ordinary_prune:
                keep = out["opacities"] >= float(cfg.min_opacity)
                pruned_total = int((~keep).sum().item())
                keep_sh = keep.to(sh_dev)
                out = {
                    "means": out["means"][keep],
                    "scales": out["scales"][keep],
                    "quats": out["quats"][keep],
                    "opacities": out["opacities"][keep],
                    "shs": out["shs"][keep_sh],
                }
            return out, {
                "n_before": N_before,
                "n_candidates": n_candidates,
                "skipped_by_viability_gate": skipped_gate,
                "active_split_parents": 0,
                "parents_retained": 0,
                "parents_deleted": 0,
                "spawned_children": 0,
                "children_below_min_opacity": 0,
                "weakened_orphan_parents": 0,
                "ordinary_pruned_total": pruned_total,
                "n_after": int(out["means"].shape[0]),
            }

        p_alpha = state["opacities"][active_idx]
        p_alpha_new, c_alpha_single = nominal_optical_partition(p_alpha, wp)
        c_xyz, c_scales, c_quats = las_child_geometry(
            state["means"][active_idx],
            state["scales"][active_idx],
            state["quats"][active_idx],
            split_distance=cfg.las_split_distance,
        )
        c_alpha = c_alpha_single.repeat(2)
        c_shs = state["shs"][active_idx.to(sh_dev)].repeat(2, 1, 1)

        new_opacities_base = state["opacities"].clone()
        retained_sub = ~is_plastic_act
        retained_idx = active_idx[retained_sub]
        deleted_idx = active_idx[is_plastic_act]
        if retained_idx.numel() > 0:
            new_opacities_base[retained_idx] = p_alpha_new[retained_sub]

        keep_parent_mask = torch.ones((N_before,), device=device, dtype=torch.bool)
        if deleted_idx.numel() > 0:
            keep_parent_mask[deleted_idx] = False

        parents_retained = int(retained_idx.numel())
        parents_deleted = int(deleted_idx.numel())
        weakened_orphans = int((retained_sub & (c_alpha_single < float(cfg.min_opacity))).sum().item())
    else:
        raise ValueError(f"Unknown split mode: {mode}")

    children_below_min = int((c_alpha < float(cfg.min_opacity)).sum().item())
    spawned_children = int(c_alpha.numel())

    keep_sh_base = keep_parent_mask.to(sh_dev)
    out = {
        "means": torch.cat([state["means"][keep_parent_mask], c_xyz], dim=0),
        "scales": torch.cat([state["scales"][keep_parent_mask], c_scales], dim=0),
        "quats": torch.cat([state["quats"][keep_parent_mask], c_quats], dim=0),
        "opacities": torch.cat([new_opacities_base[keep_parent_mask], c_alpha], dim=0),
        "shs": torch.cat([state["shs"][keep_sh_base], c_shs], dim=0),
    }

    pruned_total = 0
    if apply_ordinary_prune:
        keep_final = out["opacities"] >= float(cfg.min_opacity)
        pruned_total = int((~keep_final).sum().item())
        keep_final_sh = keep_final.to(sh_dev)
        out = {
            "means": out["means"][keep_final],
            "scales": out["scales"][keep_final],
            "quats": out["quats"][keep_final],
            "opacities": out["opacities"][keep_final],
            "shs": out["shs"][keep_final_sh],
        }

    stats = {
        "n_before": N_before,
        "n_candidates": n_candidates,
        "skipped_by_viability_gate": skipped_gate,
        "active_split_parents": int(active_idx.numel()),
        "parents_retained": parents_retained,
        "parents_deleted": parents_deleted,
        "spawned_children": spawned_children,
        "children_below_min_opacity": children_below_min,
        "children_below_min_opacity_pct": 100.0 * children_below_min / max(spawned_children, 1),
        "weakened_orphan_parents": weakened_orphans,
        "ordinary_pruned_total": pruned_total,
        "n_after": int(out["means"].shape[0]),
    }
    return out, stats
