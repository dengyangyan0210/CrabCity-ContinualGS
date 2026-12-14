#!/usr/bin/env python3
"""Closed-loop `CityGS-MVS + CLM-GS` lifecycle hooks for Unified Neural Stability-Plasticity
Gate (`NSP-Net` / `PlasticityNet`).

Integrates:
  1. Stage-2 Volumetric Deficit Seed injection at `load_tensors` (`0` disk duplication);
  2. Fast ~1.1s pose-only frustum scan on `BASE` cameras (`fully_fused_projection`, `0` image I/O)
     initializing exact historical `BASE` visibility count & 2D pixel footprint `rad_b0`;
  3. Dual-rasterizer (`RGB` + `CityGS-MVS` 5-ch geometry) `absgrad` accumulation;
  4. Online `PlasticityNet` training & branch-free geometric Adam step modulation;
  5. Quota-invariant `p_i`-modulated `GDAGS + LAS` delete-parent densification, followed by
     post-densification `fp16` plasticity caching (`~50 MB`) and full buffer release.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import time
import torch

from continual_gs.utils.long_axis_split import densify_and_split_long_axis
from continual_gs.plasticity.plasticity_net import (
    NSPConfig,
    PlasticityNet,
    build_nsp_features,
    compute_nsp_densification_scores,
    compute_nsp_potentials,
    compute_nsp_variational_loss,
    predict_plasticity_chunked,
)
from continual_gs.closed_loop.grow_hooks import (
    _append_seeds_to_loaded_model,
    _assert_row_counts_consistent,
)


NSP_RUNNING_ATTRS = (
    "nsp_is_hist",
    "nsp_op0",
    "nsp_cnt_b",
    "nsp_online_cnt_b",
    "nsp_cnt_u",
    "nsp_rad_b",
    "nsp_rad_u",
    "nsp_ema_gu",
    "nsp_ema_au",
    "nsp_ema_ab",
    "nsp_win_grad_u",
    "nsp_win_abs_u",
    "nsp_win_denom_u",
    "nsp_win_grad_b",
    "nsp_win_abs_b",
    "nsp_win_denom_b",
)


@torch.no_grad()
def fast_pose_only_base_footprint_scan(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    base_views: list[dict],
) -> tuple[torch.Tensor, torch.Tensor]:
    """~1.1s image-free geometric frustum scan across `base_train` camera poses to initialize
    exact `BASE` visibility counts `cnt_b0` and mean 2D pixel radii `rad_b0` (`0` disk I/O).
    """
    from gsplat import fully_fused_projection

    n = int(means.shape[0])
    dev = means.device
    cnt_b0 = torch.zeros((n,), device=dev, dtype=torch.int32)
    sum_rb = torch.zeros((n,), device=dev, dtype=torch.float32)

    for v in base_views:
        H_v, W_v = int(v["height"]), int(v["width"])
        viewmat = torch.as_tensor(v["T_w2c"], dtype=torch.float32, device=dev).unsqueeze(0)
        K = torch.as_tensor(v["K"], dtype=torch.float32, device=dev).unsqueeze(0)
        _, gids, radii_p, _, _, _, _ = fully_fused_projection(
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
            # Handle Max-of-2D radii returned by gsplat packed projection ([nnz] or [nnz, 2])
            r_1d = radii_p.amax(dim=-1).float() if radii_p.ndim > 1 else radii_p.float()
            cnt_b0.scatter_add_(0, gids, torch.ones_like(gids, dtype=torch.int32))
            sum_rb.scatter_add_(0, gids, r_1d)

    rad_b0 = torch.where(cnt_b0 > 0, sum_rb / cnt_b0.clamp_min(1).float(), torch.zeros_like(sum_rb))
    return cnt_b0, rad_b0


def _assert_nsp_rows(model, expected_n: int, require_running: bool = True) -> None:
    _assert_row_counts_consistent(model, expected_n, check_grow=False, require_adam_state=False)
    if require_running:
        for attr in NSP_RUNNING_ATTRS:
            t = getattr(model, attr, None)
            if t is None or int(t.shape[0]) != int(expected_n):
                raise RuntimeError(
                    f"NSP buffer row mismatch on model.{attr}: "
                    f"{None if t is None else int(t.shape[0])} != {expected_n}"
                )
    cached = getattr(model, "nsp_cached_p", None)
    if cached is not None and int(cached.shape[0]) != int(expected_n):
        raise RuntimeError(f"Row mismatch on model.nsp_cached_p: {int(cached.shape[0])} != {expected_n}")
    live_p = getattr(model, "nsp_live_p", None)
    if live_p is not None and int(live_p.shape[0]) != int(expected_n):
        raise RuntimeError(f"Row mismatch on model.nsp_live_p: {int(live_p.shape[0])} != {expected_n}")


@contextmanager
def nsp_grow_hooks(
    model_class,
    engine,
    utils,
    base_stems: set[str],
    update_stems: set[str],
    seed_pack: dict | None,
    expected_events: list[int],
    state: dict,
    cfg: NSPConfig = NSPConfig(),
    base_views: list[dict] | None = None,
    citygsmvs_rendering=None,
    save_net_dir: Path | None = None,
):
    """Unified Stage 1/2 Seeding + Stage 3 Neural Stability-Plasticity (`NSP-Net`) hooks."""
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

    pending_cam: list[str] = []
    pending_abs: list[torch.Tensor] = []
    context: dict = {}
    wrapped_adam_holder: dict = {}

    state.setdefault("events", [])
    state.setdefault("tracked_views", {"base": 0, "update": 0})
    state.setdefault("running_base_ab", 0.35 * float(cfg.grad_threshold))
    state.setdefault("gate_loss_ema", 0.0)
    state.setdefault("gate_train_steps", 0)

    def active() -> bool:
        a = utils.get_args()
        return (not a.disable_auto_densification) and (utils.get_cur_iter() <= a.densify_until_iter)

    def _reset_window_accums(model) -> None:
        n = int(model.get_xyz.shape[0])
        dev = model.device
        model.nsp_win_grad_u = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.nsp_win_abs_u = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.nsp_win_denom_u = torch.zeros((n, 1), device=dev, dtype=torch.int32)
        model.nsp_win_grad_b = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.nsp_win_abs_b = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.nsp_win_denom_b = torch.zeros((n, 1), device=dev, dtype=torch.int32)

    def _effective_ema_ab(model, idx: torch.Tensor | slice | None = None) -> torch.Tensor:
        ab = model.nsp_ema_ab if idx is None else model.nsp_ema_ab[idx]
        on_b = model.nsp_online_cnt_b if idx is None else model.nsp_online_cnt_b[idx]
        cnt_b = model.nsp_cnt_b if idx is None else model.nsp_cnt_b[idx]
        fb_t = getattr(model, "nsp_running_base_ab_t", None)
        if fb_t is None:
            fb_val = torch.full_like(ab, float(state["running_base_ab"]), dtype=torch.float32)
        else:
            fb_val = fb_t.expand_as(ab)
        # Primitives seen in BASE frustum (`cnt_b > 0`) that haven't been sampled yet in sparse
        # replay (`on_b == 0`) use self-calibrated running BASE steady-state gradient prior.
        return torch.where(
            on_b > 0,
            ab.float(),
            torch.where(cnt_b > 0, fb_val, torch.zeros_like(ab, dtype=torch.float32)),
        )

    def _evaluate_all_p(model) -> torch.Tensor:
        max_sc = model.get_scaling.max(dim=1).values
        eff_ab = _effective_ema_ab(model)
        return predict_plasticity_chunked(
            model.nsp_net,
            model.nsp_is_hist,
            model.nsp_op0,
            model.nsp_cnt_b,
            model.nsp_cnt_u,
            model.nsp_rad_b,
            model.nsp_rad_u,
            model.nsp_ema_gu,
            model.nsp_ema_au,
            eff_ab,
            max_sc,
            grad_threshold=cfg.grad_threshold,
        )

    def _finalize_and_cache_plasticity(model) -> None:
        if getattr(model, "nsp_cached_p", None) is not None:
            return
        with torch.no_grad():
            if getattr(model, "nsp_loss_ema_t", None) is not None:
                state["gate_loss_ema"] = float(model.nsp_loss_ema_t.item())
            if getattr(model, "nsp_running_base_ab_t", None) is not None:
                state["running_base_ab"] = float(model.nsp_running_base_ab_t.item())
            p_all = _evaluate_all_p(model)
            is_h = model.nsp_is_hist
            cu = model.nsp_cnt_u > 0
            cb = model.nsp_cnt_b > 0
            coarse_h = is_h & cu & ((model.nsp_rad_u.float() + 1.0) / (model.nsp_rad_b.float() + 1.0) >= 2.0)
            pure_b_m = is_h & cb & (~cu)
            covis_m = is_h & cb & cu & (~coarse_h)
            new_m = ~is_h

            def _stat(mask: torch.Tensor) -> dict:
                cnt = int(mask.sum().item())
                if cnt == 0:
                    return {"count": 0, "mean": None, "p10": None, "p50": None, "p90": None}
                sub = p_all[mask]
                if cnt > 200_000:
                    step = max(cnt // 200_000, 1)
                    sub_q = sub[::step]
                else:
                    sub_q = sub
                qs = torch.quantile(sub_q, torch.tensor([0.10, 0.50, 0.90], device=sub.device))
                return {
                    "count": cnt,
                    "mean": round(float(sub.mean().item()), 4),
                    "p10": round(float(qs[0].item()), 4),
                    "p50": round(float(qs[1].item()), 4),
                    "p90": round(float(qs[2].item()), 4),
                }

            diag = {
                "gate_train_steps": int(state["gate_train_steps"]),
                "final_gate_loss_ema": round(float(state["gate_loss_ema"]), 6),
                "regimes": {
                    "1_pure_historical": _stat(pure_b_m),
                    "2a_covis_regular": _stat(covis_m),
                    "2b_covis_underresolved_2x": _stat(coarse_h),
                    "3_seeds_and_spawned": _stat(new_m),
                },
            }
            state["nsp_final_diagnostics"] = diag
            print(f"[NSP-Net] Finalized plasticity cache & regime summary: {json.dumps(diag)}", flush=True)

            if save_net_dir is not None:
                save_net_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"state_dict": model.nsp_net.state_dict(), "config": cfg.__dict__, "diagnostics": diag},
                    save_net_dir / "plasticity_net.pt",
                )

            model.nsp_cached_p = p_all.to(dtype=torch.float16).contiguous()
            model.nsp_live_p = model.nsp_cached_p
            for attr in NSP_RUNNING_ATTRS:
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
        rad_b = torch.zeros((n_tot,), device=dev, dtype=torch.float16)
        if base_views is not None and n_base > 0:
            cb0, rb0 = fast_pose_only_base_footprint_scan(
                model.get_xyz[:n_base].detach(),
                model.get_rotation[:n_base].detach(),
                model.get_scaling[:n_base].detach(),
                base_views,
            )
            cnt_b[:n_base] = cb0
            rad_b[:n_base] = rb0.clamp(0.0, 65000.0).to(torch.float16)
        scan_sec = time.perf_counter() - t_scan
        state["base_footprint_scan_sec"] = round(scan_sec, 3)

        model.nsp_is_hist = is_hist
        model.nsp_op0 = op0
        model.nsp_cnt_b = cnt_b
        model.nsp_online_cnt_b = torch.zeros((n_tot,), device=dev, dtype=torch.int32)
        model.nsp_cnt_u = torch.zeros((n_tot,), device=dev, dtype=torch.int32)
        model.nsp_rad_b = rad_b
        model.nsp_rad_u = torch.zeros((n_tot,), device=dev, dtype=torch.float16)
        model.nsp_ema_gu = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        model.nsp_ema_au = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        model.nsp_ema_ab = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        model.nsp_running_base_ab_t = torch.tensor(float(state["running_base_ab"]), device=dev, dtype=torch.float32)
        model.nsp_loss_ema_t = torch.tensor(0.0, device=dev, dtype=torch.float32)
        model.nsp_cached_p = None
        model.nsp_live_p = torch.ones((n_tot,), device=dev, dtype=torch.float16)
        if n_base > 0:
            model.nsp_live_p[:n_base] = 0.35
        _reset_window_accums(model)

        model.nsp_net = PlasticityNet(cfg).to(dev)
        model.nsp_opt = torch.optim.AdamW(
            model.nsp_net.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )
        n_params = sum(p.numel() for p in model.nsp_net.parameters())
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

        # Hook `gpu_adam.step` with zero-sync fused CUDA kernel (`~0.14 ms` host, `0` extra VRAM)
        gpu_adam = model.optimizer.gpu_adam
        orig_gpu_step = gpu_adam.step
        wrapped_adam_holder["gpu_adam"] = gpu_adam
        wrapped_adam_holder["orig_step"] = orig_gpu_step

        def gated_gpu_adam_step(*s_args, **s_kwargs):
            vis_mask = s_kwargs.get("visibility", s_args[0] if s_args else None)
            is_act = active()
            if not is_act and getattr(model, "nsp_cached_p", None) is None and getattr(model, "nsp_is_hist", None) is not None:
                _finalize_and_cache_plasticity(model)

            # 1. Zero-sync online variational update of `PlasticityNet` during active window
            if is_act and getattr(model, "nsp_is_hist", None) is not None:
                n_cur = int(model._xyz.shape[0])
                m_sample = min(max(int(cfg.train_sample_size) * 2, 8192), n_cur)
                tr_idx = torch.randint(0, n_cur, (m_sample,), device=dev)
                with torch.no_grad():
                    obs_w = ((model.nsp_online_cnt_b[tr_idx] + model.nsp_cnt_u[tr_idx]) > 0).float()
                    max_sc_tr = model.get_scaling[tr_idx].max(dim=1).values
                    eff_ab_tr = _effective_ema_ab(model, tr_idx)
                    z_tr = build_nsp_features(
                        model.nsp_is_hist[tr_idx],
                        model.nsp_op0[tr_idx],
                        model.nsp_cnt_b[tr_idx],
                        model.nsp_cnt_u[tr_idx],
                        model.nsp_rad_b[tr_idx],
                        model.nsp_rad_u[tr_idx],
                        model.nsp_ema_gu[tr_idx],
                        model.nsp_ema_au[tr_idx],
                        eff_ab_tr,
                        max_sc_tr,
                        grad_threshold=cfg.grad_threshold,
                    )
                    omega_b, s_u = compute_nsp_potentials(
                        model.nsp_is_hist[tr_idx],
                        model.nsp_op0[tr_idx],
                        model.nsp_cnt_u[tr_idx],
                        model.nsp_rad_b[tr_idx],
                        model.nsp_rad_u[tr_idx],
                        model.nsp_ema_gu[tr_idx],
                        model.nsp_ema_au[tr_idx],
                        eff_ab_tr,
                        grad_threshold=cfg.grad_threshold,
                        unconsolidated_prior=cfg.unconsolidated_prior,
                    )

                model.nsp_opt.zero_grad(set_to_none=True)
                logits_tr = model.nsp_net.forward_logits(z_tr)
                g_loss = compute_nsp_variational_loss(logits_tr, omega_b, s_u, cfg=cfg, mask_weights=obs_w)
                g_loss.backward()
                model.nsp_opt.step()
                with torch.no_grad():
                    if state["gate_train_steps"] == 0:
                        model.nsp_loss_ema_t.copy_(g_loss.detach())
                    else:
                        model.nsp_loss_ema_t.lerp_(g_loss.detach(), 0.05)
                state["gate_train_steps"] += 1

                if state["gate_train_steps"] == 1 or (state["gate_train_steps"] % 8 == 0):
                    with torch.no_grad():
                        model.nsp_live_p = _evaluate_all_p(model).to(dtype=torch.float16).contiguous()

            if vis_mask is None:
                return orig_gpu_step(*s_args, **s_kwargs)

            # 2. Fused zero-sync selective Adam update (`~0.14 ms` async host launch, `0` clones)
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
        _assert_nsp_rows(model, n_tot, require_running=True)
        print(
            f"[NSP-Net] Initialized {n_params:,}-param PlasticityNet on {n_tot:,} Gaussians "
            f"(base={n_base:,}, seeds={state.get('seeded_count', 0):,}, pose_scan={scan_sec:.2f}s, fused_cuda_adam=True)",
            flush=True,
        )
        return res

    def postfix(model, *args, **kwargs):
        new_xyz = args[0] if args else kwargs["new_xyz"]
        cap = utils.get_args().prealloc_capacity
        if cap > 0 and len(model.get_xyz) + len(new_xyz) > cap:
            raise RuntimeError("NSP-Net append exceeds prealloc_capacity")

        old_n = None if getattr(model, "nsp_is_hist", None) is None else int(model.nsp_is_hist.shape[0])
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
                z_i32 = torch.zeros((added,), device=dev, dtype=torch.int32)
                z_f32 = torch.zeros((added,), device=dev, dtype=torch.float32)
                model.nsp_is_hist = torch.cat([model.nsp_is_hist, z_bool], dim=0)
                model.nsp_op0 = torch.cat([model.nsp_op0, z_f16], dim=0)
                model.nsp_cnt_b = torch.cat([model.nsp_cnt_b, z_i32], dim=0)
                model.nsp_online_cnt_b = torch.cat([model.nsp_online_cnt_b, z_i32], dim=0)
                model.nsp_cnt_u = torch.cat([model.nsp_cnt_u, z_i32], dim=0)
                model.nsp_rad_b = torch.cat([model.nsp_rad_b, z_f16], dim=0)
                model.nsp_rad_u = torch.cat([model.nsp_rad_u, z_f16], dim=0)
                model.nsp_ema_gu = torch.cat([model.nsp_ema_gu, z_f32], dim=0)
                model.nsp_ema_au = torch.cat([model.nsp_ema_au, z_f32], dim=0)
                model.nsp_ema_ab = torch.cat([model.nsp_ema_ab, z_f32], dim=0)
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
        has_run = getattr(model, "nsp_is_hist", None) is not None
        has_cache = getattr(model, "nsp_cached_p", None) is not None
        has_live = getattr(model, "nsp_live_p", None) is not None
        keep = ~mask
        saved_run = tuple(getattr(model, a)[keep] for a in NSP_RUNNING_ATTRS) if has_run else None
        saved_cache = model.nsp_cached_p[keep].contiguous() if has_cache else None
        saved_live = model.nsp_live_p[keep].contiguous() if (has_live and not has_cache) else None
        res = original["prune_points"](model, mask)
        if has_run:
            for a, v in zip(NSP_RUNNING_ATTRS, saved_run):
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
            if pending_cam:
                raise RuntimeError("Unconsumed camera stem in NSP forward hook")
            pending_cam.append(Path(cam.image_name).stem)
        return orig_forward(*f_args, **f_kwargs)

    def _wrap_raster(orig_fn, is_primary_rgb: bool):
        def wrapped(*r_args, **r_kwargs):
            means = r_kwargs.get("means2d", r_args[0] if r_args else None)
            if torch.is_grad_enabled() and means is not None and means.requires_grad and active():
                if is_primary_rgb and pending_abs:
                    raise RuntimeError("Unconsumed NSP absgrad tensor from previous view")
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
            if len(pending_cam) != 1 or not pending_abs:
                raise RuntimeError(
                    f"Mismatched NSP pending queues: cam={len(pending_cam)}, abs={len(pending_abs)}"
                )
            stem = pending_cam.pop()
            total_abs = None
            for m_a in pending_abs:
                ab = getattr(m_a, "absgrad", None)
                if ab is not None:
                    total_abs = ab if total_abs is None else (total_abs + ab)
                    del m_a.absgrad
            pending_abs.clear()
            if total_abs is None:
                raise RuntimeError("gsplat did not populate .absgrad during active NSP window")

            with torch.no_grad():
                mg_2d = means_grad.squeeze(0) if means_grad.ndim == 3 else means_grad
                scale_wh = mg_2d.new_tensor([width * 0.5, height * 0.5])
                g_norm = torch.linalg.vector_norm(mg_2d * scale_wh, dim=-1, keepdim=True)
                abs_2d = total_abs.reshape(-1, 2)
                g_abs_norm = torch.linalg.vector_norm(abs_2d * scale_wh, dim=-1, keepdim=True)

                r_cur = (radii.amax(dim=-1) if radii.ndim > 1 else radii).float().clamp(0.0, 65000.0)
                ones_i = torch.ones((indices.numel(), 1), device=model.device, dtype=torch.int32)
                alpha_e = float(cfg.ema_alpha)

                if stem in base_stems:
                    model.nsp_win_grad_b[indices] += g_norm
                    model.nsp_win_abs_b[indices] += g_abs_norm
                    model.nsp_win_denom_b[indices] += ones_i

                    prev_on = model.nsp_online_cnt_b[indices]
                    prev_tot = model.nsp_cnt_b[indices]
                    w_ab = torch.where(prev_on == 0, torch.ones_like(r_cur), torch.full_like(r_cur, alpha_e))
                    w_rb = torch.where(prev_tot == 0, torch.ones_like(r_cur), torch.full_like(r_cur, alpha_e))
                    ab_1d = g_abs_norm.squeeze(-1)
                    model.nsp_ema_ab[indices] = (1.0 - w_ab) * model.nsp_ema_ab[indices] + w_ab * ab_1d
                    new_rb = (1.0 - w_rb) * model.nsp_rad_b[indices].float() + w_rb * r_cur
                    model.nsp_rad_b[indices] = new_rb.clamp(0.0, 65000.0).to(torch.float16)
                    model.nsp_online_cnt_b[indices] = prev_on + 1
                    model.nsp_cnt_b[indices] = prev_tot + 1

                    # Zero-sync GPU EMA update for steady-state BASE absgrad reference
                    if ab_1d.numel() > 0:
                        step_s = max(int(ab_1d.numel() // 4096), 1)
                        med_t = ab_1d[::step_s].median()
                        model.nsp_running_base_ab_t.lerp_(med_t, 0.05)
                    state["tracked_views"]["base"] += 1

                elif stem in update_stems:
                    model.nsp_win_grad_u[indices] += g_norm
                    model.nsp_win_abs_u[indices] += g_abs_norm
                    model.nsp_win_denom_u[indices] += ones_i

                    prev_u = model.nsp_cnt_u[indices]
                    w_u = torch.where(prev_u == 0, torch.ones_like(r_cur), torch.full_like(r_cur, alpha_e))
                    gu_1d = g_norm.squeeze(-1)
                    au_1d = g_abs_norm.squeeze(-1)
                    model.nsp_ema_gu[indices] = (1.0 - w_u) * model.nsp_ema_gu[indices] + w_u * gu_1d
                    model.nsp_ema_au[indices] = (1.0 - w_u) * model.nsp_ema_au[indices] + w_u * au_1d
                    new_ru = (1.0 - w_u) * model.nsp_rad_u[indices].float() + w_u * r_cur
                    model.nsp_rad_u[indices] = new_ru.clamp(0.0, 65000.0).to(torch.float16)
                    model.nsp_cnt_u[indices] = prev_u + 1
                    state["tracked_views"]["update"] += 1
                else:
                    raise ValueError(f"Camera stem '{stem}' not in BASE or UPDATE pools")
            del total_abs
        elif pending_cam or pending_abs:
            raise RuntimeError("Pending NSP state leaked past densification window")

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
            raise ValueError(f"Unexpected NSP density event at iter={iteration} (expected {expected_events})")
        if context or pending_cam or pending_abs:
            raise RuntimeError("Dirty NSP context before densify_and_prune")

        before_n = int(model.get_xyz.shape[0])
        opt_ref = model.optimizer

        with torch.no_grad():
            p_all = _evaluate_all_p(model)
            is_h = model.nsp_is_hist
            d_clone, d_split = compute_nsp_densification_scores(
                p_all,
                model.nsp_win_grad_u,
                model.nsp_win_abs_u,
                model.nsp_win_denom_u,
                model.nsp_win_grad_b,
                model.nsp_win_abs_b,
                model.nsp_win_denom_b,
                eta_topo_max=cfg.eta_topo_max,
                is_hist=is_h,
                protect_consolidated_split=bool(cfg.protect_consolidated_split),
            )
            if bool(cfg.protect_consolidated_prune):
                prot_mask = is_h & (model.nsp_op0 >= 0.015) & (p_all < 0.50)
                if bool(prot_mask.any()):
                    # logit(0.006) = -5.10998 > logit(min_opacity=0.005) = -5.2933
                    model._opacity.data[prot_mask] = model._opacity.data[prot_mask].clamp_min(-5.10998)
            obs_win = int(((model.nsp_win_denom_u + model.nsp_win_denom_b).squeeze(-1) > 0).sum().item())
            cu = model.nsp_cnt_u > 0
            cb = model.nsp_cnt_b > 0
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
                if getattr(model, "nsp_loss_ema_t", None) is not None:
                    state["gate_loss_ema"] = float(model.nsp_loss_ema_t.item())
                if getattr(model, "nsp_running_base_ab_t", None) is not None:
                    state["running_base_ab"] = float(model.nsp_running_base_ab_t.item())
            _assert_nsp_rows(model, after_n, require_running=True)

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
                "surviving_historical_count": int(model.nsp_is_hist.sum().item()),
                "surviving_plastic_count": int((~model.nsp_is_hist).sum().item()),
                "mean_p_pure_b": round(mean_p_pure_b, 4),
                "mean_p_covis": round(mean_p_covis, 4),
                "mean_p_seeds_new": round(mean_p_new, 4),
                "gate_loss_ema": round(float(state["gate_loss_ema"]), 5),
            }
            state["events"].append(ev)
            utils.get_log_file().write("NSP_GROW_DENSITY " + json.dumps(ev) + "\n")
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
        if pending_cam or pending_abs:
            raise RuntimeError("Unconsumed NSP pending buffers at end of training")
    finally:
        pending_cam.clear()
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
