#!/usr/bin/env python3
"""Closed-loop `CityGS-MVS + CLM-GS` lifecycle hooks for the 5-D Fisher Information
Bi-Directional Stability-Plasticity Network (`Fisher NSP-Net`).

Input vector per Gaussian `g_i`:
    z_i = [ o_i,  ln(s_{i,max}),  ln(1 + F_{i,B}),  ln(1 + F_{i,U}),  eta_{i,U} ]^T in R^5

Lifecycle:
  1. Stage-2 Volumetric Deficit Seed injection at `load_tensors`;
  2. ~1.1s image-free pose-only frustum scan on `BASE` cameras (`fully_fused_projection`, `0` disk I/O)
     initializing exact historical per-view positional Fisher sensitivity `J_{i,B} = E_B[(f_v / z_{i,v})^2]`;
  3. Online tracking of UPDATE positional Fisher sensitivity `J_{i,U}` and 3D geometric gradient
     SNR `eta_{i,U}` (world-frame whitened 3D position + 3D log-scale gradients), with `absgrad`
     enabled ONLY on UPDATE views (`0` rasterizer `absgrad` overhead on BASE replay views);
  4. Online `FisherPlasticityNet` (`1,297` params) variational update & zero-copy fused CUDA
     bi-directional geometric Adam step scaling (`0.25x <-> 3.50x`);
  5. Simplified quota-invariant UPDATE densification gate `d_hat = p_i * d_{i,U}`, followed by
     `fp16` plasticity caching (`~50 MB`) and full buffer release at `iter = densify_until_iter`.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import time
import torch

from continual_gs.utils.long_axis_split import densify_and_split_long_axis
from continual_gs.plasticity.fisher_plasticity_net import (
    FisherNSPConfig,
    FisherPlasticityNet,
    build_fisher_nsp_features,
    compute_fisher_densification_scores,
    compute_fisher_nsp_potentials,
    compute_fisher_quantities,
    compute_fisher_variational_loss,
    predict_fisher_plasticity_chunked,
)
from continual_gs.closed_loop.grow_hooks import (
    _append_seeds_to_loaded_model,
    _assert_row_counts_consistent,
)


FISHER_NSP_RUNNING_ATTRS = (
    "fnsp_is_hist",
    "fnsp_op0",
    "fnsp_cnt_b",
    "fnsp_online_cnt_b",
    "fnsp_cnt_u",
    "fnsp_jb",
    "fnsp_ju",
    "fnsp_ema_gu_3d",
    "fnsp_ema_vu_3d",
    "fnsp_ema_vb_3d",
    "fnsp_win_grad_u",
    "fnsp_win_abs_u",
    "fnsp_win_denom_u",
)


@torch.no_grad()
def fast_pose_only_base_fisher_scan(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    base_views: list[dict],
) -> tuple[torch.Tensor, torch.Tensor]:
    """~1.1s image-free geometric frustum scan across `base_train` camera poses to initialize
    `BASE` visibility counts `cnt_b0` and mean per-view projection Fisher sensitivity
    `jb0 = E_{v in I_B}[(f_v / z_{i,v})^2]` (`0` image disk I/O).
    """
    from gsplat import fully_fused_projection

    n = int(means.shape[0])
    dev = means.device
    cnt_b0 = torch.zeros((n,), device=dev, dtype=torch.int32)
    sum_jb = torch.zeros((n,), device=dev, dtype=torch.float32)

    for v in base_views:
        H_v, W_v = int(v["height"]), int(v["width"])
        K_np = v["K"]
        f_v = 0.5 * (float(K_np[0][0]) + float(K_np[1][1]))
        viewmat = torch.as_tensor(v["T_w2c"], dtype=torch.float32, device=dev).unsqueeze(0)
        K = torch.as_tensor(K_np, dtype=torch.float32, device=dev).unsqueeze(0)
        _, gids, _, _, depths_p, _, _ = fully_fused_projection(
            means=means,
            covars=None,
            quats=quats,
            scales=scales,
            viewmats=viewmat,
            Ks=K,
            width=W_v,
            height=H_v,
            packed=True,
        )
        if gids.numel() > 0:
            z_1d = depths_p.reshape(-1).float().clamp_min(0.5)
            j_1d = (f_v / z_1d).square()
            cnt_b0.scatter_add_(0, gids, torch.ones_like(gids, dtype=torch.int32))
            sum_jb.scatter_add_(0, gids, j_1d)

    jb0 = torch.where(cnt_b0 > 0, sum_jb / cnt_b0.clamp_min(1).float(), torch.zeros_like(sum_jb))
    return cnt_b0, jb0


def _assert_fnsp_rows(model, expected_n: int, require_running: bool = True) -> None:
    _assert_row_counts_consistent(model, expected_n, check_grow=False, require_adam_state=False)
    if require_running:
        for attr in FISHER_NSP_RUNNING_ATTRS:
            t = getattr(model, attr, None)
            if t is None or int(t.shape[0]) != int(expected_n):
                raise RuntimeError(
                    f"Fisher-NSP buffer row mismatch on model.{attr}: "
                    f"{None if t is None else int(t.shape[0])} != {expected_n}"
                )
    cached = getattr(model, "nsp_cached_p", None)
    if cached is not None and int(cached.shape[0]) != int(expected_n):
        raise RuntimeError(f"Row mismatch on model.nsp_cached_p: {int(cached.shape[0])} != {expected_n}")
    live_p = getattr(model, "nsp_live_p", None)
    if live_p is not None and int(live_p.shape[0]) != int(expected_n):
        raise RuntimeError(f"Row mismatch on model.nsp_live_p: {int(live_p.shape[0])} != {expected_n}")


@contextmanager
def fisher_nsp_grow_hooks(
    model_class,
    engine,
    utils,
    base_stems: set[str],
    update_stems: set[str],
    seed_pack: dict | None,
    expected_events: list[int],
    state: dict,
    cfg: FisherNSPConfig = FisherNSPConfig(),
    base_views: list[dict] | None = None,
    citygsmvs_rendering=None,
    save_net_dir: Path | None = None,
):
    """Unified Stage 1/2 Seeding + Stage 3 5-D Fisher Bi-Dir NSP-Net hooks."""
    model_names = (
        "load_tensors",
        "training_setup",
        "densification_postfix",
        "prune_points",
        "densify_and_clone",
        "densify_and_split",
        "densify_and_prune",
    )
    inherited = {name: name not in model_class.__dict__ for name in model_names}
    original = {name: getattr(model_class, name) for name in model_names}

    orig_forward = engine.pipeline_forward_one_step_shs_inplace
    orig_rgb_raster = engine.rasterize_to_pixels
    orig_geo_raster = (
        getattr(citygsmvs_rendering, "rasterize_to_pixels", None)
        if citygsmvs_rendering is not None
        else None
    )
    orig_stats = engine.update_densification_stats_offload_accum_grads

    pending_view: list[dict] = []
    pending_abs: list[torch.Tensor] = []
    context: dict = {}
    wrapped_adam_holder: dict = {}

    state.setdefault("events", [])
    state.setdefault("tracked_views", {"base": 0, "update": 0})
    state.setdefault("running_base_vb", 1e-8)
    state.setdefault("gate_loss_ema", 0.0)
    state.setdefault("gate_train_steps", 0)

    def active() -> bool:
        a = utils.get_args()
        return (not a.disable_auto_densification) and (utils.get_cur_iter() <= a.densify_until_iter)

    def _reset_window_accums(model) -> None:
        n = int(model.get_xyz.shape[0])
        dev = model.device
        model.fnsp_win_grad_u = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.fnsp_win_abs_u = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.fnsp_win_denom_u = torch.zeros((n, 1), device=dev, dtype=torch.int32)

    def _effective_vb_ref(model, idx: torch.Tensor | slice | None = None) -> torch.Tensor:
        vb = model.fnsp_ema_vb_3d if idx is None else model.fnsp_ema_vb_3d[idx]
        on_b = model.fnsp_online_cnt_b if idx is None else model.fnsp_online_cnt_b[idx]
        med_t = model.fnsp_running_base_vb_t
        # Self-calibrated historical empirical Fisher floor: max(per-Gaussian Base Fisher, global Base median)
        return torch.where(on_b > 0, torch.maximum(vb.float(), med_t), med_t.expand_as(vb))

    def _evaluate_all_p(model) -> torch.Tensor:
        cur_op = model.get_opacity.detach().squeeze(-1)
        log_max_sc = model._scaling.detach().amax(dim=-1)
        vb_ref = _effective_vb_ref(model)
        return predict_fisher_plasticity_chunked(
            model.fnsp_net,
            model.fnsp_is_hist,
            cur_op,
            log_max_sc,
            model.fnsp_jb,
            model.fnsp_ju,
            model.fnsp_cnt_u,
            model.fnsp_ema_gu_3d,
            model.fnsp_ema_vu_3d,
            vb_ref,
        )

    def _finalize_and_cache_plasticity(model) -> None:
        if getattr(model, "nsp_cached_p", None) is not None:
            return
        with torch.no_grad():
            if getattr(model, "fnsp_loss_ema_t", None) is not None:
                state["gate_loss_ema"] = float(model.fnsp_loss_ema_t.item())
            if getattr(model, "fnsp_running_base_vb_t", None) is not None:
                state["running_base_vb"] = float(model.fnsp_running_base_vb_t.item())
            p_all = _evaluate_all_p(model)
            cur_op = model.get_opacity.detach().squeeze(-1)
            log_max_sc = model._scaling.detach().amax(dim=-1)
            vb_ref = _effective_vb_ref(model)
            fb_all, fu_all, eta_all = compute_fisher_quantities(
                model.fnsp_is_hist,
                cur_op,
                model.fnsp_jb,
                model.fnsp_ju,
                model.fnsp_cnt_u,
                model.fnsp_ema_gu_3d,
                model.fnsp_ema_vu_3d,
                vb_ref,
            )

            is_h = model.fnsp_is_hist
            cu = model.fnsp_cnt_u > 0
            cb = model.fnsp_cnt_b > 0
            # 2x closer spatial resolution <=> 4x Fisher precision gain ((f/z_U)^2 / (f/z_B)^2 >= 4)
            coarse_h = is_h & cu & ((fu_all + 1.0) / (fb_all + 1.0) >= 4.0)
            pure_b_m = is_h & cb & (~cu)
            covis_m = is_h & cb & cu & (~coarse_h)
            new_m = ~is_h

            def _stat(mask: torch.Tensor) -> dict:
                cnt = int(mask.sum().item())
                if cnt == 0:
                    return {"count": 0, "mean": None, "p10": None, "p50": None, "p90": None}
                sub = p_all[mask]
                step = max(cnt // 200_000, 1) if cnt > 200_000 else 1
                sub_q = sub[::step]
                qs = torch.quantile(sub_q, torch.tensor([0.10, 0.50, 0.90], device=sub.device))
                return {
                    "count": cnt,
                    "mean": round(float(sub.mean().item()), 4),
                    "p10": round(float(qs[0].item()), 4),
                    "p50": round(float(qs[1].item()), 4),
                    "p90": round(float(qs[2].item()), 4),
                    "z_means": {
                        "o_i": round(float(cur_op[mask][::step].float().mean().item()), 3),
                        "ln_s_max": round(float(log_max_sc[mask][::step].float().mean().item()), 3),
                        "ln1p_F_B": round(float(torch.log1p(fb_all[mask][::step]).mean().item()), 3),
                        "ln1p_F_U": round(float(torch.log1p(fu_all[mask][::step]).mean().item()), 3),
                        "eta_U": round(float(eta_all[mask][::step].mean().item()), 3),
                    },
                }

            diag = {
                "variant": "5D_Fisher_NSP_Net",
                "in_dim": int(cfg.in_dim),
                "param_count": int(state.get("nsp_param_count", 0)),
                "gate_train_steps": int(state["gate_train_steps"]),
                "final_gate_loss_ema": round(float(state["gate_loss_ema"]), 6),
                "running_base_vb": float(state["running_base_vb"]),
                "regimes": {
                    "1_pure_historical": _stat(pure_b_m),
                    "2a_covis_regular": _stat(covis_m),
                    "2b_covis_underresolved_2x": _stat(coarse_h),
                    "3_seeds_and_spawned": _stat(new_m),
                },
            }
            state["nsp_final_diagnostics"] = diag
            print(f"[Fisher-NSP] Finalized 5-D plasticity cache & regime summary: {json.dumps(diag)}", flush=True)

            if save_net_dir is not None:
                save_net_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"state_dict": model.fnsp_net.state_dict(), "config": cfg.__dict__, "diagnostics": diag},
                    save_net_dir / "fisher_plasticity_net.pt",
                )

            model.nsp_cached_p = p_all.to(dtype=torch.float16).contiguous()
            model.nsp_live_p = model.nsp_cached_p
            for attr in FISHER_NSP_RUNNING_ATTRS:
                setattr(model, attr, None)
            state["nsp_buffers_released"] = True
            torch.cuda.empty_cache()

    def load_with_seeds(model, *args, **kwargs):
        res = original["load_tensors"](model, *args, **kwargs)
        if seed_pack is not None:
            n_base, n_tot = _append_seeds_to_loaded_model(model, seed_pack)
            state["n_base_before_seed"] = n_base
            state["seeded_count"] = int(seed_pack["count"])
            state["n_after_seed"] = n_tot
        else:
            state["n_base_before_seed"] = int(model._xyz.shape[0])
            state["seeded_count"] = 0
            state["n_after_seed"] = int(model._xyz.shape[0])
        return res

    def setup(model, *args, **kwargs):
        res = original["training_setup"](model, *args, **kwargs)
        n_tot = int(model.get_xyz.shape[0])
        n_base = int(state.get("n_base_before_seed", n_tot - int(state.get("seeded_count", 0))))
        dev = model.device

        t_scan = time.perf_counter()
        is_hist = torch.zeros((n_tot,), device=dev, dtype=torch.bool)
        is_hist[:n_base] = True
        op0 = torch.zeros((n_tot,), device=dev, dtype=torch.float16)
        with torch.no_grad():
            op0[:n_base] = model.get_opacity[:n_base].squeeze(-1).to(torch.float16)

        cnt_b = torch.zeros((n_tot,), device=dev, dtype=torch.int32)
        jb = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        if base_views is not None and n_base > 0:
            cb0, jb0 = fast_pose_only_base_fisher_scan(
                model.get_xyz[:n_base].detach(),
                model.get_rotation[:n_base].detach(),
                model.get_scaling[:n_base].detach(),
                base_views,
            )
            cnt_b[:n_base] = cb0
            jb[:n_base] = jb0
        scan_sec = time.perf_counter() - t_scan
        state["base_footprint_scan_sec"] = round(scan_sec, 3)

        model.fnsp_is_hist = is_hist
        model.fnsp_op0 = op0
        model.fnsp_cnt_b = cnt_b
        model.fnsp_online_cnt_b = torch.zeros((n_tot,), device=dev, dtype=torch.int32)
        model.fnsp_cnt_u = torch.zeros((n_tot,), device=dev, dtype=torch.int32)
        model.fnsp_jb = jb
        model.fnsp_ju = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        model.fnsp_ema_gu_3d = torch.zeros((n_tot, 6), device=dev, dtype=torch.float32)
        model.fnsp_ema_vu_3d = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        model.fnsp_ema_vb_3d = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        model.fnsp_running_base_vb_t = torch.tensor(float(state["running_base_vb"]), device=dev, dtype=torch.float32)
        model.fnsp_loss_ema_t = torch.tensor(0.0, device=dev, dtype=torch.float32)
        model.nsp_cached_p = None
        model.nsp_live_p = torch.ones((n_tot,), device=dev, dtype=torch.float16)
        if n_base > 0:
            model.nsp_live_p[:n_base] = 0.25
        _reset_window_accums(model)

        model.fnsp_net = FisherPlasticityNet(cfg).to(dev)
        model.fnsp_opt = torch.optim.AdamW(
            model.fnsp_net.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )
        n_params = sum(p.numel() for p in model.fnsp_net.parameters())
        state["nsp_param_count"] = int(n_params)

        from clm_kernels import selective_adam_update
        from continual_gs.plasticity.plasticity_adam_ext import get_plasticity_adam_ext

        plast_ext = get_plasticity_adam_ext()
        gamma_min = float(cfg.gamma_geo_min)
        g_pos_max = float(cfg.gamma_pos_max)
        g_cov_max = float(cfg.gamma_cov_max)
        quad_pos = g_pos_max > 1.0001
        span_pos = g_pos_max - gamma_min
        span_cov = g_cov_max - gamma_min

        gpu_adam = model.optimizer.gpu_adam
        orig_gpu_step = gpu_adam.step
        wrapped_adam_holder["gpu_adam"] = gpu_adam
        wrapped_adam_holder["orig_step"] = orig_gpu_step

        def gated_gpu_adam_step(*s_args, **s_kwargs):
            vis_mask = s_kwargs.get("visibility", s_args[0] if s_args else None)
            is_act = active()
            if not is_act and getattr(model, "nsp_cached_p", None) is None and getattr(model, "fnsp_is_hist", None) is not None:
                _finalize_and_cache_plasticity(model)

            # 1. Online variational update of 5-D `FisherPlasticityNet` during active window
            if is_act and getattr(model, "fnsp_is_hist", None) is not None:
                n_cur = int(model._xyz.shape[0])
                m_sample = min(max(int(cfg.train_sample_size) * 2, 8192), n_cur)
                tr_idx = torch.randint(0, n_cur, (m_sample,), device=dev)
                with torch.no_grad():
                    is_h_tr = model.fnsp_is_hist[tr_idx]
                    cu_tr = model.fnsp_cnt_u[tr_idx]
                    on_b_tr = model.fnsp_online_cnt_b[tr_idx]
                    obs_w = torch.where(is_h_tr, (on_b_tr + cu_tr) > 0, torch.ones_like(is_h_tr)).float()

                    cur_op_tr = model.opacity_activation(model._opacity.detach()[tr_idx]).squeeze(-1)
                    log_sc_tr = model._scaling.detach()[tr_idx].amax(dim=-1)
                    vb_ref_tr = _effective_vb_ref(model, tr_idx)

                    fb_tr, fu_tr, eta_tr = compute_fisher_quantities(
                        is_h_tr,
                        cur_op_tr,
                        model.fnsp_jb[tr_idx],
                        model.fnsp_ju[tr_idx],
                        cu_tr,
                        model.fnsp_ema_gu_3d[tr_idx],
                        model.fnsp_ema_vu_3d[tr_idx],
                        vb_ref_tr,
                    )
                    z_tr = build_fisher_nsp_features(cur_op_tr, log_sc_tr, fb_tr, fu_tr, eta_tr)
                    omega_b, s_u = compute_fisher_nsp_potentials(
                        is_h_tr,
                        model.fnsp_op0[tr_idx],
                        cu_tr,
                        fb_tr,
                        fu_tr,
                        eta_tr,
                        alpha_snr=cfg.alpha_snr,
                    )

                model.fnsp_opt.zero_grad(set_to_none=True)
                logits_tr = model.fnsp_net.forward_logits(z_tr)
                g_loss = compute_fisher_variational_loss(logits_tr, omega_b, s_u, cfg=cfg, mask_weights=obs_w)
                g_loss.backward()
                model.fnsp_opt.step()
                with torch.no_grad():
                    if state["gate_train_steps"] == 0:
                        model.fnsp_loss_ema_t.copy_(g_loss.detach())
                    else:
                        model.fnsp_loss_ema_t.lerp_(g_loss.detach(), 0.05)
                state["gate_train_steps"] += 1

                if state["gate_train_steps"] == 1 or (state["gate_train_steps"] % 8 == 0):
                    with torch.no_grad():
                        model.nsp_live_p = _evaluate_all_p(model).to(dtype=torch.float16).contiguous()

            if vis_mask is None:
                return orig_gpu_step(*s_args, **s_kwargs)

            # 2. Fused zero-sync selective Adam update (`~0.14 ms` async host launch)
            p_half = model.nsp_cached_p if getattr(model, "nsp_cached_p", None) is not None else model.nsp_live_p
            n_rows = int(vis_mask.numel())
            with torch.no_grad():
                for group in gpu_adam.param_groups:
                    param = group["params"][0]
                    if param.grad is None:
                        continue
                    g_state = gpu_adam.state[param]
                    if len(g_state) == 0:
                        g_state["step"] = torch.tensor(0.0, dtype=torch.float32)
                        g_state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                        g_state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    exp_avg = g_state["exp_avg"]
                    exp_avg_sq = g_state["exp_avg_sq"]
                    lr = float(group["lr"])
                    eps = float(group["eps"])
                    beta1, beta2 = group["betas"]
                    m_cols = int(param.numel() // n_rows)
                    gname = group.get("name", "")

                    if gname == "xyz":
                        plast_ext.plasticity_selective_adam_update(
                            param, param.grad, exp_avg, exp_avg_sq, vis_mask, p_half,
                            lr, float(beta1), float(beta2), eps,
                            gamma_min, span_pos, quad_pos, n_rows, m_cols,
                        )
                    elif gname in ("scaling", "rotation"):
                        plast_ext.plasticity_selective_adam_update(
                            param, param.grad, exp_avg, exp_avg_sq, vis_mask, p_half,
                            lr, float(beta1), float(beta2), eps,
                            gamma_min, span_cov, False, n_rows, m_cols,
                        )
                    else:
                        selective_adam_update(
                            param, param.grad, exp_avg, exp_avg_sq, vis_mask,
                            lr, float(beta1), float(beta2), eps, n_rows, m_cols,
                        )
            return None

        gpu_adam.step = gated_gpu_adam_step
        _assert_fnsp_rows(model, n_tot, require_running=True)
        print(
            f"[Fisher-NSP] Initialized {n_params:,}-param 5-D FisherPlasticityNet on {n_tot:,} Gaussians "
            f"(base={n_base:,}, seeds={state.get('seeded_count', 0):,}, fisher_scan={scan_sec:.2f}s)",
            flush=True,
        )
        return res

    def postfix(model, *args, **kwargs):
        new_xyz = args[0] if args else kwargs["new_xyz"]
        cap = utils.get_args().prealloc_capacity
        if cap > 0 and len(model.get_xyz) + len(new_xyz) > cap:
            raise RuntimeError("Fisher-NSP append exceeds prealloc_capacity")

        old_n = None if getattr(model, "fnsp_is_hist", None) is None else int(model.fnsp_is_hist.shape[0])
        old_live_n = None if getattr(model, "nsp_live_p", None) is None else int(model.nsp_live_p.shape[0])
        res = original["densification_postfix"](model, *args, **kwargs)
        new_n = int(model.get_xyz.shape[0])
        if old_n is not None:
            added = new_n - old_n
            if added < 0:
                raise RuntimeError("densification_postfix unexpectedly reduced row count")
            if added > 0:
                dev = model.device
                z_bool = torch.zeros((added,), device=dev, dtype=torch.bool)
                z_f16 = torch.zeros((added,), device=dev, dtype=torch.float16)
                z_f32_6 = torch.zeros((added, 6), device=dev, dtype=torch.float32)
                z_i32 = torch.zeros((added,), device=dev, dtype=torch.int32)
                z_f32 = torch.zeros((added,), device=dev, dtype=torch.float32)
                model.fnsp_is_hist = torch.cat([model.fnsp_is_hist, z_bool], dim=0)
                model.fnsp_op0 = torch.cat([model.fnsp_op0, z_f16], dim=0)
                model.fnsp_cnt_b = torch.cat([model.fnsp_cnt_b, z_i32], dim=0)
                model.fnsp_online_cnt_b = torch.cat([model.fnsp_online_cnt_b, z_i32], dim=0)
                model.fnsp_cnt_u = torch.cat([model.fnsp_cnt_u, z_i32], dim=0)
                model.fnsp_jb = torch.cat([model.fnsp_jb, z_f32], dim=0)
                model.fnsp_ju = torch.cat([model.fnsp_ju, z_f32], dim=0)
                model.fnsp_ema_gu_3d = torch.cat([model.fnsp_ema_gu_3d, z_f32_6], dim=0)
                model.fnsp_ema_vu_3d = torch.cat([model.fnsp_ema_vu_3d, z_f32], dim=0)
                model.fnsp_ema_vb_3d = torch.cat([model.fnsp_ema_vb_3d, z_f32], dim=0)
            _reset_window_accums(model)
        if getattr(model, "nsp_cached_p", None) is not None:
            added_c = new_n - int(model.nsp_cached_p.shape[0])
            if added_c > 0:
                ones_f16 = torch.ones((added_c,), device=model.device, dtype=torch.float16)
                model.nsp_cached_p = torch.cat([model.nsp_cached_p, ones_f16], dim=0)
                model.nsp_live_p = model.nsp_cached_p
        elif old_live_n is not None:
            added_l = new_n - old_live_n
            if added_l > 0:
                ones_f16 = torch.ones((added_l,), device=model.device, dtype=torch.float16)
                model.nsp_live_p = torch.cat([model.nsp_live_p, ones_f16], dim=0)
        return res

    def prune(model, mask):
        has_run = getattr(model, "fnsp_is_hist", None) is not None
        has_cache = getattr(model, "nsp_cached_p", None) is not None
        has_live = getattr(model, "nsp_live_p", None) is not None
        keep = ~mask
        saved_run = tuple(getattr(model, a)[keep] for a in FISHER_NSP_RUNNING_ATTRS) if has_run else None
        saved_cache = model.nsp_cached_p[keep].contiguous() if has_cache else None
        saved_live = model.nsp_live_p[keep].contiguous() if (has_live and not has_cache) else None
        res = original["prune_points"](model, mask)
        if has_run:
            for a, v in zip(FISHER_NSP_RUNNING_ATTRS, saved_run):
                setattr(model, a, v)
        if has_cache:
            model.nsp_cached_p = saved_cache
            model.nsp_live_p = saved_cache
        elif saved_live is not None:
            model.nsp_live_p = saved_live
        return res

    def wrapped_forward(*f_args, **f_kwargs):
        if torch.is_grad_enabled() and active():
            cam = f_kwargs.get("camera", f_args[5] if len(f_args) > 5 else None)
            if cam is None:
                raise RuntimeError("Missing camera in pipeline_forward_one_step_shs_inplace")
            if pending_view:
                raise RuntimeError("Unconsumed camera view in Fisher-NSP forward hook")
            stem = Path(cam.image_name).stem
            is_u = stem in update_stems
            sc_v = f_kwargs.get("filtered_scaling_gpu", f_args[1])
            xyz_v = f_kwargs.get("filtered_xyz_gpu", f_args[3])

            with torch.no_grad():
                viewmat = cam.world_view_transform.transpose(0, 1)
                K = cam.K
                f_v = 0.5 * (K[0, 0] + K[1, 1])
                z_v = (xyz_v.detach() @ viewmat[2, :3] + viewmat[2, 3]).clamp_min(0.5)
                j_v = (f_v / z_v).square()
                r_xy = viewmat[:2, :3].detach()
                sc_det = sc_v.detach()

            info = {"stem": stem, "is_u": is_u, "j_v": j_v, "r_xy": r_xy, "g_logsc": None}
            if sc_v.requires_grad:
                def _capture_logsc_grad(g, _sc=sc_det, _info=info):
                    if _info["g_logsc"] is None:
                        _info["g_logsc"] = _sc * g.detach()

                sc_v.register_hook(_capture_logsc_grad)
            pending_view.append(info)
        return orig_forward(*f_args, **f_kwargs)

    def _wrap_raster(orig_fn, is_primary_rgb: bool):
        def wrapped(*r_args, **r_kwargs):
            means = r_kwargs.get("means2d", r_args[0] if r_args else None)
            # Only collect `absgrad` on UPDATE views (`is_u == True`), zero overhead on BASE views
            if (
                torch.is_grad_enabled()
                and means is not None
                and means.requires_grad
                and active()
                and pending_view
                and pending_view[-1]["is_u"]
            ):
                if is_primary_rgb and pending_abs:
                    raise RuntimeError("Unconsumed Fisher-NSP absgrad tensor from previous UPDATE view")
                if not is_primary_rgb and not pending_abs:
                    raise RuntimeError("Auxiliary geometry render invoked without primary RGB render")
                means_view = means.clone().contiguous()
                if "means2d" in r_kwargs:
                    r_kwargs["means2d"] = means_view
                else:
                    r_args = (means_view, *r_args[1:])
                r_kwargs["absgrad"] = True
                out = orig_fn(*r_args, **r_kwargs)
                pending_abs.append(means_view)
                return out
            return orig_fn(*r_args, **r_kwargs)

        return wrapped

    def wrapped_stats(scene, model, height, width, indices, means_grad, radii):
        if active():
            if len(pending_view) != 1:
                raise RuntimeError(f"Mismatched Fisher-NSP pending view queue: len={len(pending_view)}")
            info = pending_view.pop()
            stem = info["stem"]
            is_u = bool(info["is_u"])
            j_v = info["j_v"]
            r_xy = info["r_xy"]
            g_logsc = info["g_logsc"]
            info.clear()

            with torch.no_grad():
                mg_2d = means_grad.squeeze(0) if means_grad.ndim == 3 else means_grad
                scale_wh = mg_2d.new_tensor([width * 0.5, height * 0.5])
                g_2d_px = mg_2d * scale_wh  # [M_vis, 2] dimensionless Loss/px
                # Fisher-whitened 3D world-space positional gradient (z_v / f_v) * R^T * grad_cam_xy
                g_pos_3d = g_2d_px @ r_xy  # [M_vis, 3]
                if g_logsc is None:
                    g_logsc = torch.zeros_like(g_pos_3d)
                g_geo_6d = torch.cat((g_pos_3d, g_logsc), dim=-1)  # [M_vis, 6]
                v_geo_1d = (g_geo_6d * g_geo_6d).sum(dim=-1)  # [M_vis]
                alpha_e = float(cfg.ema_alpha)

                if not is_u:
                    if stem not in base_stems:
                        raise ValueError(f"Camera stem '{stem}' not in BASE or UPDATE pools")
                    if pending_abs:
                        raise RuntimeError("Unexpected absgrad buffer on BASE view")
                    prev_on = model.fnsp_online_cnt_b[indices]
                    prev_tot = model.fnsp_cnt_b[indices]
                    w_vb = torch.where(prev_on == 0, torch.ones_like(v_geo_1d), torch.full_like(v_geo_1d, alpha_e))
                    w_jb = torch.where(prev_tot == 0, torch.ones_like(j_v), torch.full_like(j_v, alpha_e))
                    model.fnsp_ema_vb_3d[indices] = (1.0 - w_vb) * model.fnsp_ema_vb_3d[indices] + w_vb * v_geo_1d
                    model.fnsp_jb[indices] = (1.0 - w_jb) * model.fnsp_jb[indices] + w_jb * j_v
                    model.fnsp_online_cnt_b[indices] = prev_on + 1
                    model.fnsp_cnt_b[indices] = prev_tot + 1

                    if v_geo_1d.numel() > 0:
                        step_s = max(int(v_geo_1d.numel() // 4096), 1)
                        med_t = v_geo_1d[::step_s].median()
                        if state["tracked_views"]["base"] == 0:
                            model.fnsp_running_base_vb_t.copy_(med_t.clamp_min(1e-12))
                        else:
                            model.fnsp_running_base_vb_t.lerp_(med_t.clamp_min(1e-12), 0.05)
                    state["tracked_views"]["base"] += 1
                else:
                    if not pending_abs:
                        raise RuntimeError("Missing absgrad queue on active UPDATE view")
                    total_abs = None
                    for m_a in pending_abs:
                        ab = getattr(m_a, "absgrad", None)
                        if ab is not None:
                            total_abs = ab if total_abs is None else (total_abs + ab)
                            del m_a.absgrad
                    pending_abs.clear()
                    if total_abs is None:
                        raise RuntimeError("gsplat did not populate .absgrad during active UPDATE view")

                    g_norm = torch.linalg.vector_norm(g_2d_px, dim=-1, keepdim=True)
                    g_abs_norm = torch.linalg.vector_norm(total_abs.reshape(-1, 2) * scale_wh, dim=-1, keepdim=True)
                    ones_i = torch.ones((indices.numel(), 1), device=model.device, dtype=torch.int32)
                    model.fnsp_win_grad_u[indices] += g_norm
                    model.fnsp_win_abs_u[indices] += g_abs_norm
                    model.fnsp_win_denom_u[indices] += ones_i
                    del total_abs

                    prev_u = model.fnsp_cnt_u[indices]
                    w_u = torch.where(prev_u == 0, torch.ones_like(j_v), torch.full_like(j_v, alpha_e))
                    old_gu = model.fnsp_ema_gu_3d[indices]
                    model.fnsp_ema_gu_3d[indices] = (1.0 - w_u.unsqueeze(-1)) * old_gu + w_u.unsqueeze(-1) * g_geo_6d
                    model.fnsp_ema_vu_3d[indices] = (1.0 - w_u) * model.fnsp_ema_vu_3d[indices] + w_u * v_geo_1d
                    model.fnsp_ju[indices] = (1.0 - w_u) * model.fnsp_ju[indices] + w_u * j_v
                    model.fnsp_cnt_u[indices] = prev_u + 1
                    state["tracked_views"]["update"] += 1
        elif pending_view or pending_abs:
            raise RuntimeError("Pending Fisher-NSP state leaked past densification window")

        return orig_stats(scene, model, height, width, indices, means_grad, radii)

    def clone(model, grads, threshold, extent):
        before = int(model.get_xyz.shape[0])
        res = original["densify_and_clone"](model, context["d_clone"], threshold, extent)
        context["cloned"] = int(model.get_xyz.shape[0]) - before
        return res

    def split(model, grads, threshold, extent, N=2):
        before = int(model.get_xyz.shape[0])
        densify_and_split_long_axis(model, context["d_split"], threshold, extent, N=N)
        context["split_parents"] = int(model.get_xyz.shape[0]) - before
        utils.get_log_file().write(f"Number of split gaussians: {context['split_parents']}\n")

    def densify(model, threshold, min_opacity, extent, max_screen_size):
        iteration = utils.get_cur_iter()
        if len(state["events"]) >= len(expected_events) or iteration != expected_events[len(state["events"])]:
            raise ValueError(f"Unexpected Fisher-NSP density event at iter={iteration} (expected {expected_events})")
        if context or pending_view or pending_abs:
            raise RuntimeError("Dirty Fisher-NSP context before densify_and_prune")

        before_n = int(model.get_xyz.shape[0])
        opt_ref = model.optimizer

        with torch.no_grad():
            p_all = _evaluate_all_p(model)
            is_h = model.fnsp_is_hist
            d_clone, d_split = compute_fisher_densification_scores(
                p_all,
                model.fnsp_win_grad_u,
                model.fnsp_win_abs_u,
                model.fnsp_win_denom_u,
                eta_topo_max=cfg.eta_topo_max,
            )
            obs_win = int((model.fnsp_win_denom_u.squeeze(-1) > 0).sum().item())
            cu = model.fnsp_cnt_u > 0
            cb = model.fnsp_cnt_b > 0
            mean_p_pure_b = float(p_all[is_h & cb & (~cu)].mean().item()) if bool((is_h & cb & (~cu)).any()) else 0.0
            mean_p_covis = float(p_all[is_h & cb & cu].mean().item()) if bool((is_h & cb & cu).any()) else 0.0
            mean_p_new = float(p_all[~is_h].mean().item()) if bool((~is_h).any()) else 1.0

        context["d_clone"] = d_clone.unsqueeze(-1)
        context["d_split"] = d_split.unsqueeze(-1)
        eff_threshold = float(threshold)
        cap = int(getattr(utils.get_args(), "prealloc_capacity", 0))
        max_nsp_gs = min(cap - 8_000_000, 42_000_000) if cap > 0 else 42_000_000
        avail_nsp = max(0, max_nsp_gs - before_n)
        if avail_nsp <= 0:
            eff_threshold = float("inf")
        else:
            with torch.no_grad():
                max_sc_cur = model.get_scaling.detach().amax(dim=-1)
                d_act = torch.where(max_sc_cur <= model.percent_dense * float(extent), d_clone, d_split)
                if int((d_act >= eff_threshold).sum().item()) > avail_nsp:
                    kth = float(torch.topk(d_act, avail_nsp, largest=True).values[-1].item())
                    if int((d_act >= kth).sum().item()) <= avail_nsp:
                        eff_threshold = max(eff_threshold, kth)
                    else:
                        eff_threshold = max(eff_threshold, math.nextafter(kth, math.inf))
        try:
            original["densify_and_prune"](model, eff_threshold, min_opacity, extent, max_screen_size)
            after_n = int(model.get_xyz.shape[0])
            if model.optimizer is not opt_ref:
                raise RuntimeError("UnifiedAdam optimizer instance was unexpectedly replaced")
            with torch.no_grad():
                model.nsp_live_p = _evaluate_all_p(model).to(dtype=torch.float16).contiguous()
                if getattr(model, "fnsp_loss_ema_t", None) is not None:
                    state["gate_loss_ema"] = float(model.fnsp_loss_ema_t.item())
                if getattr(model, "fnsp_running_base_vb_t", None) is not None:
                    state["running_base_vb"] = float(model.fnsp_running_base_vb_t.item())
            _assert_fnsp_rows(model, after_n, require_running=True)

            cloned = int(context["cloned"])
            parents = int(context["split_parents"])
            ordinary_pruned = before_n + cloned + parents - after_n

            ev = {
                "native_iteration": int(iteration),
                "view_exposures": int(iteration + 3),
                "optimizer_updates": int((iteration + 3) // 4),
                "before_count": before_n,
                "observed_in_window": obs_win,
                "cloned_count": cloned,
                "active_split_parents": parents,
                "parents_retained": 0,
                "parents_deleted": parents,
                "spawned_children": 2 * parents,
                "ordinary_pruned_count": ordinary_pruned,
                "after_count": after_n,
                "surviving_historical_count": int(model.fnsp_is_hist.sum().item()),
                "surviving_plastic_count": int((~model.fnsp_is_hist).sum().item()),
                "mean_p_pure_b": round(mean_p_pure_b, 4),
                "mean_p_covis": round(mean_p_covis, 4),
                "mean_p_seeds_new": round(mean_p_new, 4),
                "gate_loss_ema": round(float(state["gate_loss_ema"]), 5),
            }
            state["events"].append(ev)
            utils.get_log_file().write("FISHER_NSP_GROW_DENSITY " + json.dumps(ev) + "\n")
        finally:
            context.clear()

    replacements = {
        "load_tensors": load_with_seeds,
        "training_setup": setup,
        "densification_postfix": postfix,
        "prune_points": prune,
        "densify_and_clone": clone,
        "densify_and_split": split,
        "densify_and_prune": densify,
    }
    for name, impl in replacements.items():
        setattr(model_class, name, impl)
    engine.pipeline_forward_one_step_shs_inplace = wrapped_forward
    engine.rasterize_to_pixels = _wrap_raster(orig_rgb_raster, is_primary_rgb=True)
    if orig_geo_raster is not None and citygsmvs_rendering is not None:
        citygsmvs_rendering.rasterize_to_pixels = _wrap_raster(orig_geo_raster, is_primary_rgb=False)
    engine.update_densification_stats_offload_accum_grads = wrapped_stats

    try:
        yield
        if pending_view or pending_abs:
            raise RuntimeError("Unconsumed Fisher-NSP pending buffers at end of training")
    finally:
        pending_view.clear()
        pending_abs.clear()
        context.clear()
        if "gpu_adam" in wrapped_adam_holder:
            wrapped_adam_holder["gpu_adam"].step = wrapped_adam_holder["orig_step"]
            wrapped_adam_holder.clear()
        for name, impl in original.items():
            if inherited[name]:
                delattr(model_class, name)
            else:
                setattr(model_class, name, impl)
        engine.pipeline_forward_one_step_shs_inplace = orig_forward
        engine.rasterize_to_pixels = orig_rgb_raster
        if orig_geo_raster is not None and citygsmvs_rendering is not None:
            citygsmvs_rendering.rasterize_to_pixels = orig_geo_raster
        engine.update_densification_stats_offload_accum_grads = orig_stats
