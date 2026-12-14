#!/usr/bin/env python3
"""Stage 5 / Direction B: Sortie-Segmented 2-Scale Surface-Voxel Chrono-Solar Radiometric Decoupling
(`chrono_solar_hooks.py`) for `CityGS-MVS + CLM-GS`.

Architecture (100% Pure-3DGS at Inference, Zero Source Training Images Saved, Zero Test-Pixel Access):
  1. Strict Exposure-Quota Split (`total_budget = phase1_iters + phase2_exposures`):
     Splits the exact `25%base` exposure budget (`B_total = round(total_budget * base_pct / 100)`,
     `U_total = total_budget - B_total`) across:
       - Phase I (`phase1_iters` exposures in `CityGS-MVS + Seed + Bi-Dir NSP-Net + CoVis Stitch`):
         After topology freezes at `densify_until + bsz`, activates a lightweight `2.5m` Coarse 3D
         Surface-Voxel Solar-Shadow Field `P_coarse` (`~0.8 GiB` VRAM) + per-training-camera `3x4`
         AE/AWB trajectory matrices `W34`, absorbing cross-sortie cast shadows & white-balance jumps
         live so Gaussian geometry (`xyz, scale, rot, opacity`) and canonical SH (`f_dc, f_rest`)
         optimize without cross-hour tug-of-war.
       - Phase II (`phase2_exposures` exact exposures = `n_mm_passes` passes over `base_train` and
         `update_train` drawn strictly from the remaining `B_total` and `U_total` quotas):
         Executes the Sortie-Streaming 2-Scale (`2.5m` Coarse + `0.35m` Fine) Jensen-Hessian
         Majorization-Minimization (MM) solver + 1-pixel canonical `sh0` de-oscillation, saving the
         updated 5-tensor checkpoint (`xyz, opacity, scaling, rotation, parameters`) and compact
         `chrono_solar_pyramid.pt`.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import math
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814


def parse_dji_name(name: str) -> tuple[float, int]:
    parts = Path(name).stem.split("_")
    ts = datetime.strptime(parts[1], "%Y%m%d%H%M%S").timestamp()
    seq = int(parts[2])
    return ts, seq


def build_disjoint_sortie_knots(
    train_names: list[str],
    frames_per_knot: float = 12.0,
    gap_sec: float = 60.0,
    max_sortie_frames: int = 168,
) -> dict:
    """Partition `train_names` into continuous UAV flight sorties (>60s gap, seq reset,
    or `max_sortie_frames` strip cap so per-sortie knot buffers stay bounded in VRAM)
    and allocate strip-level linear spline knots strictly within each sortie.
    Uses ZERO held-out evaluation views.
    """
    ts_seq = {nm: parse_dji_name(nm) for nm in train_names}
    tr_sorted = sorted(train_names, key=lambda nm: ts_seq[nm])
    raw_sorties: list[list[str]] = [[tr_sorted[0]]]
    for nm in tr_sorted[1:]:
        t_cur, s_cur = ts_seq[nm]
        t_prv, s_prv = ts_seq[raw_sorties[-1][-1]]
        if (t_cur - t_prv > gap_sec) or (s_cur < s_prv):
            raw_sorties.append([nm])
        else:
            raw_sorties[-1].append(nm)

    sorties: list[list[str]] = []
    for s_list in raw_sorties:
        if max_sortie_frames > 0 and len(s_list) > max_sortie_frames:
            n_sub = int(math.ceil(len(s_list) / float(max_sortie_frames)))
            step_sz = int(math.ceil(len(s_list) / float(n_sub)))
            for i0 in range(0, len(s_list), step_sz):
                chunk = s_list[i0 : i0 + step_sz]
                if len(chunk) >= 2 or not sorties:
                    sorties.append(chunk)
                else:
                    sorties[-1].extend(chunk)
        else:
            sorties.append(s_list)

    sortie_specs = []
    k_offset = 0
    for s_list in sorties:
        n_k = max(2, int(round(len(s_list) / float(frames_per_knot))) + 1)
        s_ts = [ts_seq[x][0] for x in s_list]
        sortie_specs.append({
            "n_knots": n_k,
            "k_offset": k_offset,
            "train_names": s_list,
            "train_ts": s_ts,
        })
        k_offset += n_k

    return {
        "frames_per_knot": float(frames_per_knot),
        "gap_sec": float(gap_sec),
        "total_knots": k_offset,
        "sorties": sortie_specs,
    }


def query_sortie_knot(sortie_meta: dict, image_name: str) -> tuple[int, int, int, float, float]:
    """Map ANY image name (train or novel eval) via its capture timestamp ONLY to
    `(sortie_idx, local_j0, local_j1, w0, w1)`. Never accesses image pixels.
    """
    t, _ = parse_dji_name(image_name)
    specs = sortie_meta["sorties"]
    best_s = min(
        range(len(specs)),
        key=lambda idx: (
            0.0
            if specs[idx]["train_ts"][0] <= t <= specs[idx]["train_ts"][-1]
            else min(abs(t - specs[idx]["train_ts"][0]), abs(t - specs[idx]["train_ts"][-1]))
        ),
    )
    sp = specs[best_s]
    n_k = int(sp["n_knots"])
    s_ts = np.asarray(sp["train_ts"], dtype=np.float64)
    u_loc = float(np.interp(t, s_ts, np.linspace(0.0, 1.0, len(s_ts))))
    pos = max(0.0, min(float(n_k - 1) - 1e-6, u_loc * float(n_k - 1)))
    j0 = int(math.floor(pos))
    j1 = min(j0 + 1, n_k - 1)
    alpha = float(pos - j0)
    return best_s, j0, j1, 1.0 - alpha, alpha


def interp_trajectory_W34(
    sortie_meta: dict,
    train_W34: dict[str, torch.Tensor],
    image_name: str,
    device: torch.device,
) -> torch.Tensor:
    """Interpolate the 3x4 camera AE/AWB matrix along the continuous sortie timeline
    strictly from bracketing training cameras by timestamp (zero test-pixel access).
    """
    if image_name in train_W34:
        return train_W34[image_name].to(device)
    s_idx, _, _, _, _ = query_sortie_knot(sortie_meta, image_name)
    sp = sortie_meta["sorties"][s_idx]
    s_names = sp["train_names"]
    s_ts = sp["train_ts"]
    tev, _ = parse_dji_name(image_name)
    prev_idx = [i for i, tv in enumerate(s_ts) if tv <= tev]
    next_idx = [i for i, tv in enumerate(s_ts) if tv > tev]
    if prev_idx and next_idx:
        i0, i1 = prev_idx[-1], next_idx[0]
        t0, t1 = s_ts[i0], s_ts[i1]
        a = (tev - t0) / max(t1 - t0, 1e-3)
        return ((1.0 - a) * train_W34[s_names[i0]] + a * train_W34[s_names[i1]]).to(device)
    cand = s_names[(prev_idx + next_idx)[0]]
    return train_W34[cand].to(device)


def build_surface_voxel_table(
    means: torch.Tensor,
    op_act: torch.Tensor,
    min_op: float,
    vox_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build deterministic 3D voxel lookup `(gid_to_vid, vox_origin, sorted_uniq_keys, M_cells)`
    so evaluation can either use `gid_to_vid` directly or hash `means` geometrically.
    `vid == 0` is reserved for low-opacity floaters (`op < min_op`), which stay strictly zero!
    """
    with torch.no_grad():
        n = int(means.shape[0])
        solid = op_act >= float(min_op)
        pts = means[solid]
        lo = pts.min(dim=0).values - 1.0
        q = torch.floor((pts - lo) / float(vox_m)).to(torch.int64)
        # Positive non-colliding packed int64 coordinate key (scene span < 4km -> < 16384 voxels/axis < 2^20)
        keys = ((q[:, 0] & 0xFFFFF) << 40) | ((q[:, 1] & 0xFFFFF) << 20) | (q[:, 2] & 0xFFFFF)
        uniq, inv = torch.unique(keys, sorted=True, return_inverse=True)
        gid_to_vid = torch.zeros((n,), device=means.device, dtype=torch.int32)
        gid_to_vid[solid] = inv.to(torch.int32) + 1
        return gid_to_vid, lo.detach().cpu(), uniq.detach().cpu(), int(uniq.numel()) + 1


def solve_W34_ridge(
    src_hw3: torch.Tensor,
    dst_hw3: torch.Tensor,
    eye34: torch.Tensor,
    lam: float = 1500.0,
) -> torch.Tensor:
    s = src_hw3.reshape(-1, 3)[::16]
    d = dst_hw3.reshape(-1, 3)[::16]
    X = torch.cat([s, torch.ones((s.shape[0], 1), device=s.device, dtype=s.dtype)], dim=1)
    XtX = X.T @ X + lam * torch.eye(4, device=s.device, dtype=s.dtype)
    Xty = X.T @ d + lam * eye34
    return torch.linalg.solve(XtX, Xty)


def compose_sh_linear(sh0_sub: torch.Tensor, shN_sub: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
    """Exact SH-space linear irradiance + ambient modulation:
       C_tilde(d) = (1 + ds) * C(d) + b
    """
    ds = p4[:, 0:1].clamp(-0.65, 0.85)
    b = p4[:, 1:4]
    s = 1.0 + ds
    sh0_eff = s * sh0_sub + (ds * 0.5 + b) * (1.0 / SH_C0)
    shN_eff = s.unsqueeze(1) * shN_sub
    return torch.cat([sh0_eff.unsqueeze(1), shN_eff], dim=1)


def compute_strict_chrono_quota_split(
    total_exposures: int,
    base_percent: float,
    n_base_train: int,
    n_update_train: int,
    batch_size: int = 4,
) -> dict:
    """Split an exact `(total_exposures, base_percent)` budget across Phase I (in-loop SGD)
    and Phase II (exact 2-scale MM passes) with ZERO extra Base or Update exposures!
    """
    b_tot = int(round(float(total_exposures) * float(base_percent) / 100.0))
    u_tot = int(total_exposures) - b_tot

    if total_exposures >= 24000:
        # Formal 30k regime: 3 FULL passes over all 1,448 Base + 430 Update views (4,344 B + 1,292 U = 5,636),
        # leaving 3,156 Base + 21,208 Update = 24,364 exposures for Phase I!
        n_mm_passes = 3
        b_p2 = 3 * n_base_train
        u_p2 = 3 * n_update_train
    else:
        # Fast 6k validation regime: ~900 Base + ~860 Update across 2 stratified passes (~1,760 Phase II, ~4,240 Phase I)
        n_mm_passes = 2
        b_p2 = min(n_base_train, int(0.60 * b_tot))
        u_p2 = min(2 * n_update_train, int(0.20 * u_tot))

    p2_raw = b_p2 + u_p2
    # Adjust u_p2 by at most 0..3 views so Phase I `total_exposures - p2_tot` is an exact multiple of `batch_size`!
    rem = (total_exposures - p2_raw) % batch_size
    if rem != 0:
        u_p2 += rem
    p2_tot = b_p2 + u_p2
    p1_tot = total_exposures - p2_tot
    b_p1 = b_tot - b_p2
    u_p1 = u_tot - u_p2
    assert p1_tot % batch_size == 0 and b_p1 > 0 and u_p1 > 0
    assert (b_p1 + b_p2) == b_tot and (u_p1 + u_p2) == u_tot
    return {
        "total_exposures": int(total_exposures),
        "total_base": b_tot,
        "total_update": u_tot,
        "phase1_iters": p1_tot,
        "phase1_base": b_p1,
        "phase1_update": u_p1,
        "phase2_exposures": p2_tot,
        "phase2_base": b_p2,
        "phase2_update": u_p2,
        "phase2_mm_passes": n_mm_passes,
    }


def make_phase1_chrono_plan(
    base_train_names: list[str],
    update_train_names: list[str],
    covis_plan_fn,
    proto_dir: Path,
    joint_sparse_dir: Path,
    stitch_cfg,
    quota: dict,
    batch_size: int = 4,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> tuple[dict, dict]:
    """Build Phase-I `sampling_plan` with exact `(phase1_base, phase1_update)` exposures,
    keeping `25%` Base density during the early topology-growth window (`iters 1..min(6000, phase1_iters//2)`)
    so `Seed + Bi-Dir NSP-Net` behaves identically to `Row 3-B`, and distributing remaining Base views
    with `Stitch` co-visibility prioritization across the rest of Phase I.
    """
    p1_iters = int(quota["phase1_iters"])
    b_p1 = int(quota["phase1_base"])
    plan, stats = covis_plan_fn(
        proto_dir,
        joint_sparse_dir,
        100.0 * float(b_p1) / float(p1_iters),
        total_views=p1_iters,
        batch_size=batch_size,
        seed=seed,
        cfg=stitch_cfg,
        base_quota_override=b_p1,
        cache_dir=cache_dir,
    )
    return plan, stats


@contextmanager
def phase1_live_chrono_hooks(
    engine,
    base_engine,
    utils,
    train_names: list[str],
    state: dict | None = None,
    online_lr: float = 0.0035,
    coarse_vox_m: float = 4.00,
):
    """In-loop live `4.0m` Coarse Chrono-Solar + `3x4` Sensor Trajectory Decoupling during Phase I
    post-densification (`iter > densify_until + bsz`, once `_rc_sh_promoted` is active and `N` is fixed).
    Mutates microbatch `filtered_shs` & `v_coeffs` strictly IN-PLACE (~0.45 GiB total VRAM footprint!).
    """
    sortie_meta = build_disjoint_sortie_knots(train_names, frames_per_knot=32.0)
    tot_k = int(sortie_meta["total_knots"])
    stem_to_name = {Path(nm).stem: nm for nm in train_names}
    knot_lookup: dict[str, tuple[int, int, float, float]] = {}
    for nm in train_names:
        s_idx, j0, j1, w0, w1 = query_sortie_knot(sortie_meta, nm)
        k_off = int(sortie_meta["sorties"][s_idx]["k_offset"])
        knot_lookup[Path(nm).stem] = (k_off + j0, k_off + j1, w0, w1)

    dev = torch.device("cuda:0")
    eye34 = torch.zeros((4, 3), device=dev, dtype=torch.float32)
    eye34[0, 0] = eye34[1, 1] = eye34[2, 2] = 1.0
    train_W34: dict[str, torch.Tensor] = {nm: eye34.clone() for nm in train_names}

    holder = {
        "initialized": False,
        "vid_coarse": None,
        "vox_lo": None,
        "uniq_keys": None,
        "M_coarse": 0,
        "P_coarse": None,     # [tot_k, M_coarse, 4] fp16
        "V_rms": None,        # [tot_k, M_coarse, 4] bf16 RMSprop second moment
        "sortie_meta_coarse": sortie_meta,
        "train_W34": train_W34,
    }
    stats = {
        "live_adapted_views": 0,
        "M_coarse": 0,
        "coarse_knots": tot_k,
    }
    if state is not None:
        state["phase1_chrono_holder"] = holder
        state["phase1_chrono_stats"] = stats

    orig_fwd_inplace = engine.pipeline_forward_one_step_shs_inplace
    orig_sh_bwd = engine.spherical_harmonics_bwd_inplace
    orig_eng_loss = engine.torch_compiled_loss
    orig_base_loss = base_engine.torch_compiled_loss
    prev_notify = getattr(engine, "_bt_notify_microbatch", None)

    cur_micro: dict = {}

    def _notify_micro(this_filter: torch.Tensor, cam) -> None:
        if prev_notify is not None:
            prev_notify(this_filter, cam)
        cur_micro["this_filter"] = this_filter
        cur_micro["cam"] = cam

    def _lazy_init(gaussians) -> None:
        if holder["initialized"]:
            return
        with torch.no_grad():
            means = gaussians._xyz.detach()
            op_act = gaussians.opacity_activation(gaussians._opacity.detach()).squeeze(-1)
            vid_c, lo_cpu, uniq_cpu, m_c = build_surface_voxel_table(means, op_act, min_op=0.05, vox_m=coarse_vox_m)
            holder["vid_coarse"] = vid_c
            holder["vox_lo"] = lo_cpu
            holder["uniq_keys"] = uniq_cpu
            holder["M_coarse"] = m_c
            holder["P_coarse"] = torch.zeros((tot_k, m_c, 4), device=dev, dtype=torch.float16)
            holder["V_rms"] = torch.full((tot_k, m_c, 4), 1e-6, device=dev, dtype=torch.bfloat16)
            holder["initialized"] = True
            stats["M_coarse"] = m_c
            print(
                f"[ChronoSolar-Phase1] Activated live 2.5m Coarse Field: M_coarse={m_c:,}, K={tot_k} "
                f"(+{tot_k * m_c * 16 / 1024**3:.2f} GiB VRAM)",
                flush=True,
            )

    def wrapped_fwd_inplace(
        filtered_opacity_gpu,
        filtered_scaling_gpu,
        filtered_rotation_gpu,
        filtered_xyz_gpu,
        filtered_shs,
        camera,
        scene,
        gaussians,
        background,
        pipe_args,
        citygsmvs_runtime=None,
    ):
        cur_micro["active"] = False
        if getattr(gaussians, "_rc_sh_promoted", False) and cur_micro.get("this_filter") is not None:
            stem = Path(getattr(camera, "image_name", "")).stem
            kl = knot_lookup.get(stem)
            if kl is not None:
                _lazy_init(gaussians)
                this_filter = cur_micro["this_filter"]
                if int(this_filter.shape[0]) == int(filtered_shs.shape[0]):
                    k0, k1, w0, w1 = kl
                    with torch.no_grad():
                        vc = holder["vid_coarse"].index_select(0, this_filter)
                        Pc = holder["P_coarse"]
                        p4 = w0 * Pc[k0].index_select(0, vc).float() + w1 * Pc[k1].index_select(0, vc).float()
                        ds = p4[:, 0:1].clamp(-0.55, 0.70)
                        b = p4[:, 1:4].clamp(-0.40, 0.40)
                        s = 1.0 + ds
                        # Strictly IN-PLACE mutation of microbatch `filtered_shs` (0 GiB extra allocation!)
                        sh_16_3 = filtered_shs.view(-1, 16, 3)
                        sh_16_3.mul_(s.unsqueeze(1))
                        sh_16_3[:, 0, :].add_((ds * 0.5 + b) * (1.0 / SH_C0))
                    cur_micro["active"] = True
                    cur_micro["stem"] = stem
                    cur_micro["name"] = stem_to_name[stem]
                    cur_micro["vc"] = vc
                    cur_micro["k_pack"] = (k0, k1, w0, w1)
                    cur_micro["s_vis"] = s
                    cur_micro["b_vis"] = b
                    stats["live_adapted_views"] += 1
                    return orig_fwd_inplace(
                        filtered_opacity_gpu,
                        filtered_scaling_gpu,
                        filtered_rotation_gpu,
                        filtered_xyz_gpu,
                        filtered_shs,
                        camera,
                        scene,
                        gaussians,
                        background,
                        pipe_args,
                        citygsmvs_runtime=citygsmvs_runtime,
                    )

        return orig_fwd_inplace(
            filtered_opacity_gpu,
            filtered_scaling_gpu,
            filtered_rotation_gpu,
            filtered_xyz_gpu,
            filtered_shs,
            camera,
            scene,
            gaussians,
            background,
            pipe_args,
            citygsmvs_runtime=citygsmvs_runtime,
        )

    def _make_wrapped_loss(orig_fn):
        def _loss(pred_chw: torch.Tensor, gt_chw: torch.Tensor):
            if not cur_micro.get("active", False):
                return orig_fn(pred_chw, gt_chw)
            nm = cur_micro["name"]
            with torch.no_grad():
                raw_hw3 = pred_chw.detach().float().permute(1, 2, 0)
                gt_f = gt_chw.detach().float().mul_(1.0 / 255.0) if gt_chw.dtype == torch.uint8 else gt_chw.detach().float()
                gt_hw3 = gt_f.permute(1, 2, 0)
                W_est = solve_W34_ridge(raw_hw3, gt_hw3, eye34, lam=2500.0)
                train_W34[nm].mul_(0.80).add_(W_est, alpha=0.20)
                W_cur = train_W34[nm]
            # Differentiable W34 application on [3, H, W]: out_c = sum_k pred_k * W_cur[k, c] + W_cur[3, c]
            A_33 = W_cur[:3, :].T  # [3, 3]
            b_311 = W_cur[3, :].view(3, 1, 1)
            pred_adapted = torch.einsum("oc,chw->ohw", A_33, pred_chw) + b_311
            return orig_fn(pred_adapted, gt_chw)
        return _loss

    def wrapped_sh_bwd(degrees_to_use, dirs, coeffs, v_coeffs, v_colors):
        if not cur_micro.get("active", False):
            return orig_sh_bwd(
                degrees_to_use=degrees_to_use,
                dirs=dirs,
                coeffs=coeffs,
                v_coeffs=v_coeffs,
                v_colors=v_colors,
            )
        s_vis = cur_micro.pop("s_vis")
        b_vis = cur_micro.pop("b_vis")
        vc = cur_micro.pop("vc")
        k0, k1, w0, w1 = cur_micro.pop("k_pack")
        cur_micro["active"] = False

        # Strictly IN-PLACE backward into `v_coeffs` (0 GiB extra buffer!)
        v_dirs = orig_sh_bwd(
            degrees_to_use=degrees_to_use,
            dirs=dirs,
            coeffs=coeffs,
            v_coeffs=v_coeffs,
            v_colors=v_colors,
        )
        with torch.no_grad():
            m_vis = int(s_vis.shape[0])
            v_48 = v_coeffs.view(m_vis, 48)
            eff_48 = coeffs.view(m_vis, 48)
            v_16_3 = v_coeffs.view(m_vis, 16, 3)

            # Chunked dot product `(v_48 * eff_48).sum(-1)` so temp peak is <0.15 GiB even at M=6M!
            dot_eff = torch.empty((m_vis, 1), device=v_coeffs.device, dtype=torch.float32)
            ch_sz = 1_000_000
            for cs in range(0, m_vis, ch_sz):
                ce = min(cs + ch_sz, m_vis)
                dot_eff[cs:ce, 0] = (v_48[cs:ce] * eff_48[cs:ce]).sum(dim=-1)

            g_b = v_16_3[:, 0, :] * (1.0 / SH_C0)
            # Note: eff_shs * v_eff + g_b * (0.5 * s - (s - 1)*0.5 - b) = s * (raw_shs * v_eff + g_b * 0.5)!
            num_ds = dot_eff - (g_b * b_vis).sum(dim=-1, keepdim=True) + g_b.sum(dim=-1, keepdim=True) * 0.5
            g_ds = num_ds / s_vis.clamp(min=0.35)
            g_p4 = torch.cat([g_ds, g_b], dim=-1)

            # Scale `v_coeffs` IN-PLACE by `s_vis` for exact canonical raw SH gradient!
            v_16_3.mul_(s_vis.unsqueeze(1))

            m_c = holder["M_coarse"]
            Pc = holder["P_coarse"]
            Vr = holder["V_rms"]
            g_vox = torch.zeros((m_c, 4), device=v_coeffs.device, dtype=torch.float32)
            g_vox.index_add_(0, vc, g_p4)
            g_vox[0] = 0.0
            touched = g_vox.abs().sum(dim=-1) > 0
            t_idx = torch.nonzero(touched, as_tuple=False).flatten()
            if t_idx.numel() > 0:
                gv_sub = g_vox.index_select(0, t_idx)
                for k_idx, wk in ((k0, w0), (k1, w1)):
                    if wk < 1e-4:
                        continue
                    gk = gv_sub * wk
                    vk = Vr[k_idx].index_select(0, t_idx).float()
                    vk.mul_(0.95).addcmul_(gk, gk, value=0.05)
                    step_p = online_lr * gk / (vk.sqrt() + 1e-8)
                    pk = Pc[k_idx].index_select(0, t_idx).float() - step_p
                    pk[:, 0].clamp_(-0.55, 0.70)
                    pk[:, 1:4].clamp_(-0.40, 0.40)
                    Pc[k_idx].index_copy_(0, t_idx, pk.to(torch.float16))
                    Vr[k_idx].index_copy_(0, t_idx, vk.to(torch.bfloat16))
        del s_vis, b_vis, vc
        return v_dirs

    engine._bt_notify_microbatch = _notify_micro
    engine.pipeline_forward_one_step_shs_inplace = wrapped_fwd_inplace
    engine.spherical_harmonics_bwd_inplace = wrapped_sh_bwd
    engine.torch_compiled_loss = _make_wrapped_loss(orig_eng_loss)
    base_engine.torch_compiled_loss = _make_wrapped_loss(orig_base_loss)
    try:
        yield stats
    finally:
        if prev_notify is None:
            if hasattr(engine, "_bt_notify_microbatch"):
                delattr(engine, "_bt_notify_microbatch")
        else:
            engine._bt_notify_microbatch = prev_notify
        engine.pipeline_forward_one_step_shs_inplace = orig_fwd_inplace
        engine.spherical_harmonics_bwd_inplace = orig_sh_bwd
        engine.torch_compiled_loss = orig_eng_loss
        base_engine.torch_compiled_loss = orig_base_loss


def run_phase2_chrono_mm_consolidation(
    pre_snap_dir: Path,
    final_snap_dir: Path,
    chrono_save_path: Path,
    sparse_dir: Path,
    images_dir: Path,
    base_train_names: list[str],
    update_train_names: list[str],
    quota: dict,
    warm_W34: dict[str, torch.Tensor] | None = None,
    seed: int = 42,
) -> dict:
    """Execute Phase II Sortie-Streaming 2-Scale (`2.5m + 0.35m`) + Canonical 1px `sh0`
    Majorization-Minimization Consolidation using STRICTLY `quota['phase2_base']` Base exposures
    and `quota['phase2_update']` Update exposures (`0` extra exposures!).
    Writes updated 5-tensor checkpoint into `final_snap_dir` and compact Chrono-Solar pyramid to `chrono_save_path`.
    """
    import shutil
    import sys
    root_dir = Path(__file__).resolve().parents[2]
    for extra_p in (root_dir, root_dir / "preprocess/lidar_GT", root_dir / "comparisons/shared_checkpoint"):
        if str(extra_p) not in sys.path:
            sys.path.insert(0, str(extra_p))
    from gsplat import rasterization
    from continual_gs.utils.lidar_sfm import read_views
    from continual_gs.utils.protocol import load_raw_tensors

    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    device = torch.device("cuda:0")

    train_all = list(base_train_names) + list(update_train_names)
    base_set = set(base_train_names)
    sortie_meta = build_disjoint_sortie_knots(train_all, frames_per_knot=12.0)
    sortie_specs = sortie_meta["sorties"]
    view_s_knot = {nm: query_sortie_knot(sortie_meta, nm) for nm in train_all}

    all_views = {v["name"]: v for v in read_views(sparse_dir, images_dir, None) if v["name"] in set(train_all)}

    raw, _ = load_raw_tensors(pre_snap_dir, torch.device("cpu"))
    sh0_orig = raw.pop("sh0").squeeze(1).to(device=device, dtype=torch.float32).contiguous()
    sh0_cur = sh0_orig.clone()
    shN_cpu = raw.pop("shN").to(dtype=torch.float16).contiguous().pin_memory()
    means = raw.pop("means").to(device=device, dtype=torch.float32).contiguous()
    quats = F.normalize(raw.pop("quats").to(device=device, dtype=torch.float32), dim=-1).contiguous()
    scales_act = raw.pop("scales").to(device=device, dtype=torch.float32).exp().contiguous()
    op_act = raw.pop("opacities").squeeze(-1).to(device=device, dtype=torch.float32).sigmoid().contiguous()
    del raw
    torch.cuda.empty_cache()

    n_gs = int(means.shape[0])
    solid_sh0_mask = op_act >= 0.15

    vid_coarse, lo_c, uniq_c, m_coarse = build_surface_voxel_table(means, op_act, min_op=0.05, vox_m=2.50)
    vid_fine, lo_f, uniq_f, m_fine = build_surface_voxel_table(means, op_act, min_op=0.12, vox_m=0.35)

    P_coarse_cpu = [torch.zeros((sp["n_knots"], m_coarse, 4), dtype=torch.float16) for sp in sortie_specs]
    P_fine_cpu = [torch.zeros((sp["n_knots"], m_fine, 4), dtype=torch.float16) for sp in sortie_specs]

    eye34 = torch.zeros((4, 3), device=device, dtype=torch.float32)
    eye34[0, 0] = eye34[1, 1] = eye34[2, 2] = 1.0
    train_W34 = {
        nm: (warm_W34[nm].detach().to(device).clone() if (warm_W34 and nm in warm_W34) else eye34.clone())
        for nm in train_all
    }

    # Build exact per-pass view lists honoring `phase2_base` and `phase2_update` strictly!
    n_passes = int(quota["phase2_mm_passes"])
    b_rem = int(quota["phase2_base"])
    u_rem = int(quota["phase2_update"])
    rng = random.Random(seed)

    b_pool = list(base_train_names)
    u_pool = list(update_train_names)
    pass_schedules: list[set[str]] = []
    # Stratified round-robin without replacement across passes so coverage is maximized within exact quota!
    b_cursor = 0
    u_cursor = 0
    rng.shuffle(b_pool)
    rng.shuffle(u_pool)
    b_per_pass = [b_rem // n_passes + (1 if i < (b_rem % n_passes) else 0) for i in range(n_passes)]
    u_per_pass = [u_rem // n_passes + (1 if i < (u_rem % n_passes) else 0) for i in range(n_passes)]

    total_b_scheduled = 0
    total_u_scheduled = 0
    per_pass_lists: list[list[str]] = []
    for p_idx in range(n_passes):
        nb_take = b_per_pass[p_idx]
        nu_take = u_per_pass[p_idx]
        chosen = []
        for _ in range(nb_take):
            chosen.append(b_pool[b_cursor % len(b_pool)])
            b_cursor += 1
        for _ in range(nu_take):
            chosen.append(u_pool[u_cursor % len(u_pool)])
            u_cursor += 1
        total_b_scheduled += nb_take
        total_u_scheduled += nu_take
        per_pass_lists.append(chosen)

    assert total_b_scheduled == int(quota["phase2_base"])
    assert total_u_scheduled == int(quota["phase2_update"])

    # Cache uint8 images in plain CPU RAM for fast pass execution
    gt_np_u8 = {nm: np.asarray(Image.open(images_dir / nm), dtype=np.uint8).copy() for nm in train_all}
    view_gpu_meta = {
        nm: (
            torch.tensor(all_views[nm]["T_w2c"], dtype=torch.float32, device=device).unsqueeze(0),
            torch.tensor(all_views[nm]["K"], dtype=torch.float32, device=device).unsqueeze(0),
            int(all_views[nm]["width"]),
            int(all_views[nm]["height"]),
        )
        for nm in train_all
    }

    full_cov_per_pass = (b_rem >= n_passes * len(base_train_names)) and (u_rem >= n_passes * len(update_train_names))

    def _solve_jacobi_4ch(
        P_g: torch.Tensor,
        g_g: torch.Tensor,
        h_g: torch.Tensor,
        lam_p: float,
        lam_tv: float,
        lam_stay: float = 0.0 if full_cov_per_pass else 2.0,
        sor: float = 1.0 if full_cov_per_pass else 1.15,
    ):
        n_k, m_tot, _ = P_g.shape
        deg = torch.full((n_k, 1, 1), 2.0, device=device, dtype=torch.float32)
        deg[0] = 1.0
        deg[-1] = 1.0
        chunk_sz = 1_500_000
        for s in range(0, m_tot, chunk_sz):
            e = min(s + chunk_sz, m_tot)
            p_old = P_g[:, s:e, :].float()
            gc = g_g[:, s:e, :]
            hc = h_g[:, s:e, :]
            rhs = (hc + lam_stay) * p_old - gc
            den = hc + lam_stay + lam_p + deg * lam_tv
            p_cur = p_old.clone()
            for _ in range(16):
                nb_sum = torch.zeros_like(p_cur)
                nb_sum[1:] += p_cur[:-1]
                nb_sum[:-1] += p_cur[1:]
                p_cur = (rhs + lam_tv * nb_sum) / den
                p_cur[..., 0].clamp_(-0.60, 0.75)
                p_cur[..., 1:4].clamp_(-0.50, 0.50)
            if sor != 1.0:
                p_cur = p_old + sor * (p_cur - p_old)
                p_cur[..., 0].clamp_(-0.60, 0.75)
                p_cur[..., 1:4].clamp_(-0.50, 0.50)
            if s == 0:
                p_cur[:, 0, :] = 0.0
            P_g[:, s:e, :].copy_(p_cur.to(torch.float16))
            del p_old, p_cur, rhs, den, nb_sum

    g_sh0_glob = torch.zeros((n_gs, 3), device=device, dtype=torch.float32)
    h_sh0_glob = torch.zeros((n_gs, 1), device=device, dtype=torch.float32)
    pass_tr_psnrs = []

    for p_idx, pass_views in enumerate(per_pass_lists, start=1):
        t_p = time.perf_counter()
        update_fine = (p_idx >= 2) or (n_passes == 1)
        update_canon_sh0 = (p_idx >= 3) if n_passes >= 4 else (p_idx >= max(2, n_passes - 1))
        if update_canon_sh0:
            g_sh0_glob.zero_()
            h_sh0_glob.zero_()

        # Group `pass_views` (preserving multiplicities if a view appears >1x in this pass!) by sortie
        by_sortie: dict[int, list[str]] = {}
        for nm in pass_views:
            s_idx = view_s_knot[nm][0]
            by_sortie.setdefault(s_idx, []).append(nm)

        tr_mse_sum = 0.0
        for s_idx, s_views in sorted(by_sortie.items()):
            n_k = int(sortie_specs[s_idx]["n_knots"])
            Pc_g = P_coarse_cpu[s_idx].to(device=device)
            Pf_g = P_fine_cpu[s_idx].to(device=device)
            gc_g = torch.zeros((n_k, m_coarse, 4), device=device, dtype=torch.float32)
            hc_g = torch.zeros((n_k, m_coarse, 4), device=device, dtype=torch.float32)
            gf_g = torch.zeros((n_k, m_fine, 4), device=device, dtype=torch.float32) if update_fine else None
            hf_g = torch.zeros((n_k, m_fine, 4), device=device, dtype=torch.float32) if update_fine else None

            for nm in s_views:
                viewmat, K_mat, W, H = view_gpu_meta[nm]
                _, j0, j1, w0, w1 = view_s_knot[nm]
                gt = torch.from_numpy(gt_np_u8[nm]).to(device=device).float() / 255.0

                with torch.no_grad():
                    _, _, info = rasterization(
                        means=means, quats=quats, scales=scales_act, opacities=op_act,
                        colors=sh0_cur.unsqueeze(1), viewmats=viewmat, Ks=K_mat,
                        width=W, height=H, sh_degree=0, packed=True, radius_clip=0.0,
                    )
                    g_ids = info["gaussian_ids"].unique()
                    vc = vid_coarse.index_select(0, g_ids)
                    vf = vid_fine.index_select(0, g_ids)
                    p_c = w0 * Pc_g[j0].index_select(0, vc).float() + w1 * Pc_g[j1].index_select(0, vc).float()
                    p_f = w0 * Pf_g[j0].index_select(0, vf).float() + w1 * Pf_g[j1].index_select(0, vf).float()
                    p_init = p_c + p_f
                    means_vis = means.index_select(0, g_ids)
                    quats_vis = quats.index_select(0, g_ids)
                    scales_vis = scales_act.index_select(0, g_ids)
                    op_vis = op_act.index_select(0, g_ids)
                    sh0_sub_base = sh0_cur.index_select(0, g_ids)
                    shN_sub = shN_cpu.index_select(0, g_ids.cpu()).to(device=device, non_blocking=True).float()

                p4_var = p_init.requires_grad_(True)
                sh0_var = sh0_sub_base.detach().requires_grad_(update_canon_sh0)
                vis_colors = compose_sh_linear(sh0_var, shN_sub, p4_var)
                rgb_out, _, _ = rasterization(
                    means=means_vis, quats=quats_vis, scales=scales_vis, opacities=op_vis,
                    colors=vis_colors, viewmats=viewmat, Ks=K_mat,
                    width=W, height=H, sh_degree=3, packed=False, radius_clip=0.0,
                )
                raw_img = rgb_out[0]
                with torch.no_grad():
                    if p_idx <= 2:
                        train_W34[nm] = solve_W34_ridge(raw_img.detach(), gt, eye34, lam=1500.0)
                W_cur = train_W34[nm]
                ones = torch.ones((H, W, 1), device=device, dtype=torch.float32)
                pred_rgb = torch.cat([raw_img, ones], dim=-1) @ W_cur
                err = (pred_rgb.detach().clamp(0.0, 1.0) - gt)
                tr_mse_sum += float((err * err).mean().item())

                inputs = [p4_var, sh0_var] if update_canon_sh0 else [p4_var]
                grads_err = torch.autograd.grad(pred_rgb, inputs, grad_outputs=err, retain_graph=True)
                grads_one = torch.autograd.grad(pred_rgb, inputs, grad_outputs=torch.ones_like(pred_rgb), retain_graph=False)

                g_p4 = grads_err[0]
                h_b = grads_one[0][:, 1:4].abs().max(dim=-1, keepdim=True).values.clamp(min=0.0)
                h_ds = grads_one[0][:, 0:1].abs().clamp(min=0.0) * 1.5 + h_b * 1.5
                h_p4 = torch.cat([h_ds, h_b.expand(-1, 3)], dim=-1)

                with torch.no_grad():
                    n_terms = 1.0 + (1.0 if update_fine else 0.0) + (1.0 if update_canon_sh0 else 0.0)
                    for j_idx, wj in ((j0, w0), (j1, w1)):
                        if wj <= 1e-5:
                            continue
                        gc_g[j_idx].index_add_(0, vc, g_p4 * wj)
                        hc_g[j_idx].index_add_(0, vc, h_p4 * (wj * n_terms))
                        if update_fine:
                            gf_g[j_idx].index_add_(0, vf, g_p4 * wj)
                            hf_g[j_idx].index_add_(0, vf, h_p4 * (wj * n_terms))
                    if update_canon_sh0:
                        g_sh0_v = grads_err[1]
                        h_sh0_v = grads_one[1].abs().max(dim=-1, keepdim=True).values.clamp(min=0.0) * n_terms
                        g_sh0_glob.index_add_(0, g_ids, g_sh0_v)
                        h_sh0_glob.index_add_(0, g_ids, h_sh0_v)

                del rgb_out, raw_img, pred_rgb, p4_var, sh0_var, vis_colors

            with torch.no_grad():
                _solve_jacobi_4ch(Pc_g, gc_g, hc_g, lam_p=5.0, lam_tv=6.0)
                P_coarse_cpu[s_idx].copy_(Pc_g.cpu())
                if update_fine:
                    _solve_jacobi_4ch(Pf_g, gf_g, hf_g, lam_p=12.0, lam_tv=8.0)
                    P_fine_cpu[s_idx].copy_(Pf_g.cpu())
            del Pc_g, Pf_g, gc_g, hc_g, gf_g, hf_g
            torch.cuda.empty_cache()

        if update_canon_sh0:
            with torch.no_grad():
                lam_sh0 = 25.0
                upd_sh0 = (h_sh0_glob * sh0_cur - g_sh0_glob + lam_sh0 * sh0_orig) / (h_sh0_glob + lam_sh0)
                sh0_cur = torch.where(solid_sh0_mask.unsqueeze(-1), upd_sh0, sh0_orig)

        tr_psnr = -10.0 * math.log10(tr_mse_sum / max(len(pass_views), 1))
        pass_tr_psnrs.append(round(tr_psnr, 4))
        print(
            f"[ChronoSolar-Phase2] MM Pass {p_idx}/{n_passes} ({len(pass_views)} views, "
            f"{time.perf_counter() - t_p:.1f}s) -> Train_PSNR={tr_psnr:.3f} dB",
            flush=True,
        )

    # Write final 5-tensor checkpoint (`final_snap_dir`) with updated canonical `sh0_cur`!
    if final_snap_dir.resolve() != pre_snap_dir.resolve():
        if final_snap_dir.exists():
            shutil.rmtree(final_snap_dir)
        final_snap_dir.mkdir(parents=True, exist_ok=True)
        for pt_name in ("xyz.pt", "opacity.pt", "scaling.pt", "rotation.pt"):
            try:
                os.link(pre_snap_dir / pt_name, final_snap_dir / pt_name)
            except OSError:
                shutil.copy2(pre_snap_dir / pt_name, final_snap_dir / pt_name)
        params_cpu = torch.load(pre_snap_dir / "parameters.pt", map_location="cpu", weights_only=True).clone()
        params_cpu[:n_gs, :3].copy_(sh0_cur.detach().cpu())
        torch.save(params_cpu, final_snap_dir / "parameters.pt")
        del params_cpu
    else:
        params_cpu = torch.load(pre_snap_dir / "parameters.pt", map_location="cpu", weights_only=True).clone()
        params_cpu[:n_gs, :3].copy_(sh0_cur.detach().cpu())
        torch.save(params_cpu, final_snap_dir / "parameters.pt")
        del params_cpu

    def _pack_sparse_sorties(P_list: list[torch.Tensor]) -> list[dict]:
        packed = []
        for P_s in P_list:
            nz = torch.nonzero(P_s.abs().amax(dim=(0, 2)) > 0, as_tuple=False).flatten().to(torch.int32)
            packed.append({
                "n_knots": int(P_s.shape[0]),
                "nz_vids": nz,
                "P_nz": P_s.index_select(1, nz.long()).contiguous(),
            })
        return packed

    # Save compact sparse Chrono-Solar Pyramid (`chrono_solar_pyramid.pt` ~1.2 GiB - ZERO training images stored!)
    payload = {
        "version": 2,
        "gaussian_count": n_gs,
        "coarse": {
            "min_op": 0.05,
            "vox_m": 2.50,
            "m_cells": m_coarse,
            "gid_to_vid": vid_coarse.detach().cpu(),
            "sparse_by_sortie": _pack_sparse_sorties(P_coarse_cpu),
        },
        "fine": {
            "min_op": 0.12,
            "vox_m": 0.35,
            "m_cells": m_fine,
            "gid_to_vid": vid_fine.detach().cpu(),
            "sparse_by_sortie": _pack_sparse_sorties(P_fine_cpu),
        },
        "sortie_meta": sortie_meta,
        "train_W34": {nm: w.detach().cpu() for nm, w in train_W34.items()},
    }
    chrono_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, chrono_save_path)
    del payload, P_coarse_cpu, P_fine_cpu, means, quats, scales_act, op_act, sh0_orig, sh0_cur, shN_cpu, vid_coarse, vid_fine, g_sh0_glob, h_sh0_glob
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    wall_s = time.perf_counter() - t0
    pyr_mib = chrono_save_path.stat().st_size / (1024 ** 2)
    print(
        f"[ChronoSolar-Phase2] Consolidated in {wall_s:.1f}s -> saved {chrono_save_path.name} ({pyr_mib:.1f} MiB)",
        flush=True,
    )
    return {
        "phase2_wall_seconds": round(wall_s, 2),
        "phase2_base_exposures": total_b_scheduled,
        "phase2_update_exposures": total_u_scheduled,
        "phase2_total_exposures": total_b_scheduled + total_u_scheduled,
        "phase2_mm_passes": n_passes,
        "pass_train_psnrs": pass_tr_psnrs,
        "m_coarse_cells": m_coarse,
        "m_fine_cells": m_fine,
        "total_knots": int(sortie_meta["total_knots"]),
        "pyramid_file_mib": round(pyr_mib, 2),
    }
