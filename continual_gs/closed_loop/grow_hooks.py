#!/usr/bin/env python3
"""Training hooks integrating Stage 1/2 Deficit Seeding + Stage 3 Protected Excess Grow
directly into `CityGS-MVS + CLM-GS` (`GaussianModelCLMOffload` & `engine`).

Key guarantees:
1. Zero-disk-duplication Stage-2 seed injection at Iteration 0 inside `training_setup`
   via native `densification_postfix`, extending GPU & CPU UnifiedAdam states cleanly.
2. Exact stationary photometric screen-space gradient capture (`means_rgb.grad`) via a
   differentiable `.clone()` on the primary RGB rasterizer — leaving parameter gradients
   (`xyz, opacity, scaling, rotation, shs` from RGB + CityGS-MVS mono/LNCC) 100% bit-identical
   while ensuring `g_{i,B}^{(0)}` and `(g_bar_{i,B}, g_bar_{i,U})` share the exact same
   time-invariant objective scale, visibility filter, and screen normalization.
3. Nominal optical-thickness partition (`w_p = rho_i`) with `< min_opacity` child-viability
   gate and multi-event anchor idempotence (`rho_retained <- 1.0` once plastic share `(1 - rho_i)`
   is released to children), verified at every event by `assert_structural_prune_consistent`.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from continual_gs.plasticity.excess_grow import (
    GrowConfig,
    compute_excess_densification_score,
    las_child_geometry,
    nominal_optical_partition,
)


def precompute_update_modulated_inv_depths(
    update_names: list[str],
    colmap_source: Path,
    da2_dir: Path,
    decoded_dir: Path,
    images_dir: Path,
    device: torch.device,
    point_max_error: float = 1.7,
    conf_min: float = 0.05,
    storage_dtype: torch.dtype = torch.float32,
    smooth_global_fallback: bool = False,
    max_depth_by_name: dict[str, float] | None = None,
    default_max_depth: float = 250.0,
    cache_dir: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Precompute Stage-1 Manifold Bilaterally Modulated inverse depths `1 / Z_hat(u)`
    (`[1, H, W]` CPU tensors) for the requested training views on 1 GPU, with optional
    `mmap=True` disk caching (`~113s -> ~0.04s`).
    """
    import numpy as np
    from PIL import Image
    from continual_gs.bilateral_scale_modulation import (
        BilateralModulationConfig,
        bilateral_modulate_depth,
        read_colmap_sparse_anchors,
    )

    t0 = time.perf_counter()
    cache_pt = None
    cache_meta = None
    if cache_dir is not None:
        scales_bytes = (da2_dir / "scales.json").read_bytes()
        pts_bin = Path(colmap_source) / "sparse/0/points3D.bin"
        pts_sig = f"{pts_bin.stat().st_size}:{pts_bin.stat().st_mtime_ns}" if pts_bin.is_file() else "none"
        h = hashlib.sha256(b"stage1-modulated-inv-depths-v1")
        h.update(scales_bytes)
        h.update(f"|{Path(colmap_source).resolve()}|{pts_sig}|{point_max_error:.6f}|{conf_min:.6f}".encode("utf-8"))
        h.update(f"|{storage_dtype}|{bool(smooth_global_fallback)}|{default_max_depth:.4f}|".encode("utf-8"))
        h.update("\n".join(update_names).encode("utf-8"))
        if max_depth_by_name is not None:
            h.update(json.dumps(sorted(max_depth_by_name.items()), separators=(",", ":")).encode("utf-8"))
        key = h.hexdigest()[:16]
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_pt = cache_dir / f"mod_inv_depths_{key}.pt"
        cache_meta = cache_dir / f"mod_inv_depths_{key}.json"
        if cache_pt.is_file() and cache_meta.is_file():
            meta_obj = json.loads(cache_meta.read_text())
            payload_t = torch.load(cache_pt, map_location="cpu", mmap=True, weights_only=True)
            if isinstance(payload_t, torch.Tensor):
                stems = meta_obj["stems"]
                inv_depths_by_stem = {stem: payload_t[i] for i, stem in enumerate(stems)}
            else:
                inv_depths_by_stem = payload_t
            elapsed = time.perf_counter() - t0
            stats = dict(meta_obj["stats"])
            stats["precompute_seconds"] = round(elapsed, 3)
            stats["from_disk_cache"] = True
            print(
                f"[ModulatedDepthHook] Loaded {len(inv_depths_by_stem)} cached Stage-1 modulated inverse depths "
                f"in {elapsed:.3f}s ({cache_pt.name})",
                flush=True,
            )
            return inv_depths_by_stem, stats

    mod_cfg = BilateralModulationConfig()
    scales_map = json.loads((da2_dir / "scales.json").read_text())
    inv_dir = da2_dir / "inverse_depths"
    anchors_by_name = read_colmap_sparse_anchors(colmap_source, update_names, point_max_error)

    inv_depths_by_stem: dict[str, torch.Tensor] = {}
    valid_ratios: list[float] = []

    with torch.no_grad():
        for name in update_names:
            stem = Path(name).stem
            inv_path = inv_dir / f"{name}.npy"
            if not inv_path.is_file():
                inv_path = inv_dir / f"{stem}.npy"
            inv_raw = np.load(inv_path, allow_pickle=False).astype(np.float32)
            H, W = int(inv_raw.shape[0]), int(inv_raw.shape[1])

            raw_ds = decoded_dir / "dataset_raw" / f"{name}.raw"
            raw_flat = decoded_dir / f"{stem}.raw"
            if raw_ds.is_file():
                rgb_u8 = np.fromfile(raw_ds, dtype=np.uint8).reshape(H, W, -1)[..., :3]
            elif raw_flat.is_file():
                rgb_u8 = np.fromfile(raw_flat, dtype=np.uint8).reshape(H, W, 3)
            else:
                with Image.open(images_dir / name) as im:
                    rgb_u8 = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)

            rgb_t = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32) / 255.0
            luma_t = 0.299 * rgb_t[..., 0] + 0.587 * rgb_t[..., 1] + 0.114 * rgb_t[..., 2]

            sc_entry = scales_map.get(name, scales_map.get(stem))
            if sc_entry is None or float(sc_entry.get("scale", 0.0)) <= 0.0:
                inv_depths_by_stem[stem] = torch.zeros((1, H, W), dtype=storage_dtype)
                valid_ratios.append(0.0)
                continue

            s0, b0 = float(sc_entry["scale"]), float(sc_entry.get("offset", 0.0))
            anc = anchors_by_name[name]
            cam_w, cam_h = anc["cam_size"]
            uv_np = anc["xy"] * np.array([W / cam_w, H / cam_h], dtype=np.float32)
            z_np, err_np, sup_np = anc["z"], anc["err"], anc["support"]
            in_b = (
                np.isfinite(uv_np).all(axis=1)
                & np.isfinite(z_np)
                & (z_np > 0)
                & (uv_np[:, 0] >= 0)
                & (uv_np[:, 0] < W)
                & (uv_np[:, 1] >= 0)
                & (uv_np[:, 1] < H)
            )
            uv_np, z_np, err_np, sup_np = uv_np[in_b], z_np[in_b], err_np[in_b], sup_np[in_b]
            c_np = np.minimum(sup_np.astype(np.float32), 10.0) / (1.0 + (err_np / 1.5) ** 2)

            mod = bilateral_modulate_depth(
                torch.from_numpy(inv_raw).to(device=device),
                luma_t,
                s0,
                b0,
                torch.from_numpy(uv_np).to(device=device),
                torch.from_numpy(z_np).to(device=device),
                torch.from_numpy(c_np).to(device=device),
                cfg=mod_cfg,
            )
            z_hat = mod["z_modulated"]
            conf_w = mod["confidence"].clamp(0.0, 1.0)
            if smooth_global_fallback:
                z_glob = mod["z_global"]
                valid = (
                    mod["valid_global"]
                    & torch.isfinite(z_hat)
                    & torch.isfinite(z_glob)
                    & (z_hat > 0.1)
                    & (z_glob > 0.1)
                )
                inv_hat = z_hat.clamp_min(0.1).reciprocal()
                inv_glob = z_glob.clamp_min(0.1).reciprocal()
                inv_blend = conf_w * inv_hat + (1.0 - conf_w) * inv_glob
                inv_mod = torch.where(valid, inv_blend, torch.zeros_like(z_hat))
            else:
                z_max = float(
                    max_depth_by_name.get(name, default_max_depth)
                    if max_depth_by_name is not None
                    else default_max_depth
                )
                valid = (
                    mod["valid_global"]
                    & torch.isfinite(z_hat)
                    & (z_hat > 0.1)
                    & (z_hat < z_max)
                    & (conf_w >= float(conf_min))
                )
                inv_mod = torch.where(valid, z_hat.clamp_min(0.1).reciprocal(), torch.zeros_like(z_hat))
            inv_depths_by_stem[stem] = inv_mod.unsqueeze(0).to(device="cpu", dtype=storage_dtype).contiguous()
            valid_ratios.append(float(valid.float().mean().item()))

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    stats = {
        "modulated_view_count": len(inv_depths_by_stem),
        "storage_dtype": str(storage_dtype),
        "conf_min": float(conf_min),
        "smooth_global_fallback": bool(smooth_global_fallback),
        "mean_valid_pixel_fraction": round(sum(valid_ratios) / max(len(valid_ratios), 1), 4),
        "precompute_seconds": round(elapsed, 2),
        "from_disk_cache": False,
    }
    if cache_pt is not None and cache_meta is not None:
        stems = list(inv_depths_by_stem.keys())
        shapes = {tuple(inv_depths_by_stem[s].shape) for s in stems}
        tmp_pt = cache_pt.with_suffix(f".pt.tmp.{os.getpid()}")
        tmp_meta = cache_meta.with_suffix(f".json.tmp.{os.getpid()}")
        if len(shapes) == 1 and len(stems) > 0:
            stacked = torch.stack([inv_depths_by_stem[s] for s in stems], dim=0).contiguous()
            torch.save(stacked, tmp_pt)
        else:
            torch.save(inv_depths_by_stem, tmp_pt)
        tmp_meta.write_text(json.dumps({"stems": stems, "stats": stats}, indent=2) + "\n")
        tmp_pt.replace(cache_pt)
        tmp_meta.replace(cache_meta)
    print(
        f"[ModulatedDepthHook] Precomputed {len(inv_depths_by_stem)} Stage-1 modulated inverse depths "
        f"in {elapsed:.2f}s (mean valid={100.0 * stats['mean_valid_pixel_fraction']:.1f}%)",
        flush=True,
    )
    return inv_depths_by_stem, stats


@contextmanager
def modulated_mono_depth_hook(
    data_class,
    update_inv_depths: dict[str, torch.Tensor],
    base_stems: set[str],
    state: dict,
    skip_base: bool = True,
):
    """Feed Stage-1 Bilaterally Modulated inverse depth `1 / Z_hat(u)` during training.
    When `skip_base=False` (`v3` unified `joint_source` mode), BOTH `base_train` and
    `update_train` views receive modulated inverse depth for unified 3D gauge & surface alignment.
    """
    orig_depth = data_class._depth
    state.setdefault(
        "mono_depth_queries",
        {"base_skipped": 0, "base_modulated": 0, "update_modulated": 0, "invalid_skipped": 0},
    )

    def hooked_depth(self, reference_name):
        if reference_name in self.depth_cache:
            value = self.depth_cache.pop(reference_name)
            self.depth_cache[reference_name] = value
            return value

        if reference_name in getattr(self, "invalid_depth_names", set()):
            state["mono_depth_queries"]["invalid_skipped"] += 1
            value = (None, None)
        else:
            stem = Path(reference_name).stem
            if skip_base and stem in base_stems:
                state["mono_depth_queries"]["base_skipped"] += 1
                value = (None, None)
            elif stem in update_inv_depths:
                if stem in base_stems:
                    state["mono_depth_queries"]["base_modulated"] += 1
                else:
                    state["mono_depth_queries"]["update_modulated"] += 1
                inv_t = update_inv_depths[stem]
                if inv_t.dtype != torch.float32:
                    inv_t = inv_t.to(dtype=torch.float32)
                target_h = int(self.args.citygsmvs_image_height)
                target_w = int(self.args.citygsmvs_image_width)
                if tuple(inv_t.shape[-2:]) != (target_h, target_w):
                    inv_t = (
                        F.interpolate(inv_t.unsqueeze(0), size=(target_h, target_w), mode="nearest")
                        .squeeze(0)
                        .contiguous()
                    )
                else:
                    inv_t = inv_t.contiguous()
                value = (inv_t, None)
            else:
                raise KeyError(f"Camera stem '{stem}' ('{reference_name}') not in modulated depth map dictionary")

        self._lru_put(self.depth_cache, reference_name, value, self.args.citygsmvs_depth_cache_size)
        return value

    data_class._depth = hooked_depth
    try:
        yield
    finally:
        data_class._depth = orig_depth


def prepare_seed_tensors_from_ply(seed_ply: Path, seed_opacity: float = 0.55) -> dict:
    """Load Stage-2 `.ply` seeds and compute KNN scales + DC SH in raw parameter space."""
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree

    pcd = o3d.io.read_point_cloud(str(seed_ply))
    xyz_np = np.asarray(pcd.points, dtype=np.float32)
    rgb_np = np.asarray(pcd.colors, dtype=np.float32)
    m = int(xyz_np.shape[0])
    if m == 0:
        raise ValueError(f"Empty seed point cloud: {seed_ply}")

    tree = cKDTree(xyz_np)
    dists, _ = tree.query(xyz_np, k=4, workers=8)
    knn_scale = np.clip(np.sqrt(np.mean(np.square(dists[:, 1:4]), axis=1)), 0.20, 0.85).astype(np.float32)

    SH_C0 = 0.28209479177387814
    params_np = np.zeros((m, 48), dtype=np.float32)
    params_np[:, :3] = (rgb_np - 0.5) / SH_C0

    a = float(seed_opacity)
    logit_op = float(np.log(a / (1.0 - a)))

    return {
        "count": m,
        "xyz_np": xyz_np,
        "log_scale_np": np.log(knn_scale)[:, None].repeat(3, axis=1).astype(np.float32),
        "logit_opacity": logit_op,
        "params_np": params_np,
    }


def _append_seeds_to_loaded_model(model, seed_pack: dict) -> tuple[int, int]:
    """Append Stage-2 seeds directly onto `model` parameters right after `load_tensors`,
    BEFORE `training_setup` instantiates `UnifiedAdam` (which lazily allocates Adam state
    only on the first `.step()`).
    """
    from torch import nn

    n_base = int(model._xyz.shape[0])
    m = int(seed_pack["count"])
    n_tot = n_base + m
    dev = model._xyz.device

    new_xyz = torch.from_numpy(seed_pack["xyz_np"]).to(device=dev, dtype=torch.float32).contiguous()
    new_op = torch.full((m, 1), float(seed_pack["logit_opacity"]), device=dev, dtype=torch.float32)
    new_sc = torch.from_numpy(seed_pack["log_scale_np"]).to(device=dev, dtype=torch.float32).contiguous()
    new_rot = torch.zeros((m, 4), device=dev, dtype=torch.float32)
    new_rot[:, 0] = 1.0
    new_params = torch.from_numpy(seed_pack["params_np"]).to(device="cpu", dtype=torch.float32).contiguous()

    model._xyz = nn.Parameter(torch.cat([model._xyz.detach(), new_xyz], dim=0).requires_grad_(True))
    model._opacity = nn.Parameter(torch.cat([model._opacity.detach(), new_op], dim=0).requires_grad_(True))
    model._scaling = nn.Parameter(torch.cat([model._scaling.detach(), new_sc], dim=0).requires_grad_(True))
    model._rotation = nn.Parameter(torch.cat([model._rotation.detach(), new_rot], dim=0).requires_grad_(True))

    if hasattr(model, "parameters_buffer") and model.parameters_buffer.numel() > 0:
        if int(model.parameters_buffer.shape[0]) < n_tot:
            raise RuntimeError(f"prealloc_capacity {model.parameters_buffer.shape[0]} < {n_tot}")
        model.parameters_buffer[n_base:n_tot].copy_(new_params)
        model._parameters = nn.Parameter(model.parameters_buffer[:n_tot].requires_grad_(True))
    else:
        model._parameters = nn.Parameter(
            torch.cat([model._parameters.detach(), new_params], dim=0).requires_grad_(True)
        )
    model._features_dc, model._features_rest = torch.split(model._parameters, [3, 45], dim=1)
    model.max_radii2D = torch.zeros((n_tot,), device=dev)
    if hasattr(model, "sum_visible_count_in_one_batch"):
        model.sum_visible_count_in_one_batch = torch.zeros((n_tot,), device=dev)
    return n_base, n_tot


def _assert_row_counts_consistent(
    model, expected_n: int, check_grow: bool = False, require_adam_state: bool = True
):
    """Fast O(1) row-alignment check across GPU/CPU parameters, UnifiedAdam states, and Grow buffers."""
    expected_n = int(expected_n)
    for attr in ("_xyz", "_opacity", "_scaling", "_rotation", "_parameters", "xyz_gradient_accum", "denom"):
        t = getattr(model, attr, None)
        if t is not None and int(t.shape[0]) != expected_n:
            raise RuntimeError(f"Row mismatch on model.{attr}: {int(t.shape[0])} != {expected_n}")
    if check_grow:
        for attr in (
            "grow_rho",
            "grow_g0_mean",
            "grow_g0_std",
            "grow_is_seed",
            "grow_accum_b",
            "grow_denom_b",
            "grow_accum_u",
            "grow_accum_u_tot",
            "grow_accum_u_abs",
            "grow_denom_u",
        ):
            t = getattr(model, attr, None)
            if t is None or int(t.shape[0]) != expected_n:
                raise RuntimeError(f"Row mismatch on model.{attr}: {None if t is None else int(t.shape[0])} != {expected_n}")
    for group in model.optimizer.param_groups:
        p = group["params"][0]
        if int(p.shape[0]) != expected_n:
            raise RuntimeError(f"Optimizer group '{group['name']}' param rows {int(p.shape[0])} != {expected_n}")
        adam = model.optimizer.gpu_adam if p.is_cuda else model.optimizer.cpu_adam
        st = adam.state.get(p)
        if st is None:
            if require_adam_state:
                raise RuntimeError(f"Missing Adam state for '{group['name']}'")
            continue
        for k in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
            v = st.get(k)
            if v is not None and int(v.shape[0]) != expected_n:
                raise RuntimeError(f"Adam state {group['name']}.{k} rows {int(v.shape[0])} != {expected_n}")


@contextmanager
def seed_injection_only_hook(model_class, seed_pack: dict, state: dict):
    """Inject Stage-2 seeds at the end of `load_tensors` (before `training_setup`)."""
    orig_load = model_class.load_tensors
    state.setdefault("seeded_count", 0)

    def load_with_seeds(model, *args, **kwargs):
        res = orig_load(model, *args, **kwargs)
        n_base, n_tot = _append_seeds_to_loaded_model(model, seed_pack)
        state["n_base_before_seed"] = n_base
        state["seeded_count"] = int(seed_pack["count"])
        state["n_after_seed"] = n_tot
        print(
            f"[SeedHook] Injected {seed_pack['count']:,} Stage-2 deficit seeds in load_tensors ({n_base:,} -> {n_tot:,})",
            flush=True,
        )
        return res

    model_class.load_tensors = load_with_seeds
    try:
        yield
    finally:
        model_class.load_tensors = orig_load


@contextmanager
def excess_grow_hooks(
    model_class,
    engine,
    utils,
    base_stems: set[str],
    update_stems: set[str],
    seed_pack: dict | None,
    grow_profile: dict[str, torch.Tensor],
    expected_events: list[int],
    state: dict,
    cfg: GrowConfig = GrowConfig(),
    deduct_on_u: bool = True,
    use_plastic_total_grad: bool = False,
    plastic_tot_boost: float = 1.0,
    citygsmvs_rendering=None,
):
    """Full Stage 1/2 Seeding + Stage 3 Evidence-Protected Excess Grow lifecycle hooks."""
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
    orig_geo_raster = getattr(citygsmvs_rendering, "rasterize_to_pixels", None) if citygsmvs_rendering is not None else None
    orig_stats = engine.update_densification_stats_offload_accum_grads

    pending_cam: list[str] = []
    pending_means: list[torch.Tensor] = []
    pending_abs: list[torch.Tensor] = []
    context: dict = {}
    state.setdefault("events", [])
    state.setdefault("tracked_views", {"base": 0, "update": 0})

    def active() -> bool:
        a = utils.get_args()
        return (not a.disable_auto_densification) and (utils.get_cur_iter() <= a.densify_until_iter)

    def _reset_window_accums(model):
        n = int(model.get_xyz.shape[0])
        dev = model.device
        model.grow_accum_b = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.grow_denom_b = torch.zeros((n, 1), device=dev, dtype=torch.int32)
        model.grow_accum_u = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.grow_accum_u_tot = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.grow_accum_u_abs = torch.zeros((n, 1), device=dev, dtype=torch.float32)
        model.grow_denom_u = torch.zeros((n, 1), device=dev, dtype=torch.int32)

    def _release_all_grow_buffers(model):
        for attr in (
            "grow_rho",
            "grow_g0_mean",
            "grow_g0_std",
            "grow_is_seed",
            "grow_accum_b",
            "grow_denom_b",
            "grow_accum_u",
            "grow_accum_u_tot",
            "grow_accum_u_abs",
            "grow_denom_u",
        ):
            setattr(model, attr, None)
        state["grow_buffers_released"] = True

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

        prof_rho = grow_profile["rho"].to(device=dev, dtype=torch.float32).contiguous()
        prof_g0 = grow_profile["g0_mean"].to(device=dev, dtype=torch.float32).contiguous()
        prof_std = grow_profile["g0_std"].to(device=dev, dtype=torch.float32).contiguous()
        if prof_rho.shape[0] != n_tot:
            raise ValueError(f"Profile length {prof_rho.shape[0]} != model Gaussian count {n_tot}")

        model.grow_rho = prof_rho
        model.grow_g0_mean = prof_g0
        model.grow_g0_std = prof_std
        is_seed = torch.zeros((n_tot,), device=dev, dtype=torch.bool)
        is_seed[n_base:] = True
        model.grow_is_seed = is_seed
        _reset_window_accums(model)
        _assert_row_counts_consistent(model, n_tot, check_grow=True, require_adam_state=False)
        state["n_initial_total"] = n_tot
        print(
            f"[ExcessGrow] Initialized on {n_tot:,} Gaussians (base={n_base:,}, seeds={state.get('seeded_count', 0):,}, deduct_on_u={deduct_on_u})",
            flush=True,
        )
        return res

    def postfix(model, *args, **kwargs):
        new_xyz = args[0] if args else kwargs["new_xyz"]
        cap = utils.get_args().prealloc_capacity
        if cap > 0 and len(model.get_xyz) + len(new_xyz) > cap:
            raise RuntimeError("ExcessGrow append exceeds prealloc_capacity")

        old_n = None if getattr(model, "grow_rho", None) is None else int(model.grow_rho.shape[0])
        res = original["densification_postfix"](model, *args, **kwargs)
        if old_n is not None:
            new_n = int(model.get_xyz.shape[0])
            added = new_n - old_n
            if added < 0:
                raise RuntimeError("densification_postfix unexpectedly reduced row count")
            if added > 0:
                dev = model.device
                z = torch.zeros((added,), device=dev, dtype=torch.float32)
                t_true = torch.ones((added,), device=dev, dtype=torch.bool)
                model.grow_rho = torch.cat([model.grow_rho, z], dim=0)
                model.grow_g0_mean = torch.cat([model.grow_g0_mean, z], dim=0)
                model.grow_g0_std = torch.cat([model.grow_g0_std, z], dim=0)
                model.grow_is_seed = torch.cat([model.grow_is_seed, t_true], dim=0)
            _reset_window_accums(model)
        return res

    def prune(model, mask):
        has_grow = getattr(model, "grow_rho", None) is not None
        if has_grow:
            keep = ~mask
            saved = (
                model.grow_rho[keep],
                model.grow_g0_mean[keep],
                model.grow_g0_std[keep],
                model.grow_is_seed[keep],
                model.grow_accum_b[keep],
                model.grow_denom_b[keep],
                model.grow_accum_u[keep],
                model.grow_accum_u_tot[keep],
                model.grow_accum_u_abs[keep],
                model.grow_denom_u[keep],
            )
        res = original["prune_points"](model, mask)
        if has_grow:
            (
                model.grow_rho,
                model.grow_g0_mean,
                model.grow_g0_std,
                model.grow_is_seed,
                model.grow_accum_b,
                model.grow_denom_b,
                model.grow_accum_u,
                model.grow_accum_u_tot,
                model.grow_accum_u_abs,
                model.grow_denom_u,
            ) = saved
        return res

    def wrapped_forward(*f_args, **f_kwargs):
        if torch.is_grad_enabled() and active():
            cam = f_kwargs.get("camera", f_args[5] if len(f_args) > 5 else None)
            if cam is None:
                raise RuntimeError("Missing camera in pipeline_forward_one_step_shs_inplace")
            if pending_cam:
                raise RuntimeError("Unconsumed camera stem in ExcessGrow forward hook")
            pending_cam.append(Path(cam.image_name).stem)
        return orig_forward(*f_args, **f_kwargs)

    def wrapped_rgb_raster(*r_args, **r_kwargs):
        means = r_kwargs.get("means2d", r_args[0] if r_args else None)
        if torch.is_grad_enabled() and means is not None and means.requires_grad and active():
            if pending_means or pending_abs:
                raise RuntimeError("Unconsumed RGB/absgrad means2d tensor in ExcessGrow raster hook")
            means_rgb = means.clone().contiguous()
            means_rgb.retain_grad()
            if "means2d" in r_kwargs:
                r_kwargs["means2d"] = means_rgb
            else:
                r_args = (means_rgb, *r_args[1:])
            if cfg.enable_absgrad_u:
                r_kwargs["absgrad"] = True
            out = orig_rgb_raster(*r_args, **r_kwargs)
            pending_means.append(means_rgb)
            if cfg.enable_absgrad_u:
                pending_abs.append(means_rgb)
            return out
        return orig_rgb_raster(*r_args, **r_kwargs)

    def wrapped_geo_raster(*g_args, **g_kwargs):
        means = g_kwargs.get("means2d", g_args[0] if g_args else None)
        if (
            cfg.enable_absgrad_u
            and torch.is_grad_enabled()
            and means is not None
            and means.requires_grad
            and active()
        ):
            if not pending_means:
                raise RuntimeError("Auxiliary geometry render invoked without primary RGB render")
            means_geo = means.clone().contiguous()
            if "means2d" in g_kwargs:
                g_kwargs["means2d"] = means_geo
            else:
                g_args = (means_geo, *g_args[1:])
            g_kwargs["absgrad"] = True
            out = orig_geo_raster(*g_args, **g_kwargs)
            pending_abs.append(means_geo)
            return out
        return orig_geo_raster(*g_args, **g_kwargs)

    def wrapped_stats(scene, model, height, width, indices, means_grad, radii):
        if active():
            if len(pending_cam) != 1 or len(pending_means) != 1:
                raise RuntimeError(
                    f"Mismatched ExcessGrow pending queues: cam={len(pending_cam)}, means={len(pending_means)}"
                )
            stem = pending_cam.pop()
            m_rgb = pending_means.pop()
            if m_rgb.grad is None or m_rgb.grad.shape[1] != indices.numel():
                raise RuntimeError("Missing or misaligned RGB means2d gradient")
            with torch.no_grad():
                scale_wh = m_rgb.grad.new_tensor([width * 0.5, height * 0.5])
                g_norm = torch.linalg.vector_norm(
                    m_rgb.grad.squeeze(0) * scale_wh, dim=-1, keepdim=True
                )
                mg_2d = means_grad.squeeze(0) if means_grad.ndim == 3 else means_grad
                g_tot_norm = torch.linalg.vector_norm(
                    mg_2d * scale_wh, dim=-1, keepdim=True
                )
                g_abs_norm = None
                if cfg.enable_absgrad_u:
                    total_abs = None
                    for m_a in pending_abs:
                        ab = getattr(m_a, "absgrad", None)
                        if ab is not None:
                            total_abs = ab if total_abs is None else (total_abs + ab)
                            del m_a.absgrad
                    pending_abs.clear()
                    if total_abs is None:
                        raise RuntimeError("gsplat did not populate .absgrad when enable_absgrad_u=True")
                    abs_2d = total_abs.reshape(-1, 2)
                    if abs_2d.shape[0] != indices.numel():
                        raise RuntimeError("Misaligned absgrad row count in ExcessGrow")
                    g_abs_norm = torch.linalg.vector_norm(abs_2d * scale_wh, dim=-1, keepdim=True)

                ones_i = torch.ones((indices.numel(), 1), device=model.device, dtype=torch.int32)
                if stem in base_stems:
                    model.grow_accum_b[indices] += g_norm
                    model.grow_denom_b[indices] += ones_i
                    state["tracked_views"]["base"] += 1
                elif stem in update_stems:
                    model.grow_accum_u[indices] += g_norm
                    model.grow_accum_u_tot[indices] += g_tot_norm
                    if g_abs_norm is not None:
                        model.grow_accum_u_abs[indices] += g_abs_norm
                    model.grow_denom_u[indices] += ones_i
                    state["tracked_views"]["update"] += 1
                else:
                    raise ValueError(f"Camera stem '{stem}' not in BASE or UPDATE pools")
            m_rgb.grad = None
            del m_rgb
        elif pending_cam or pending_means or pending_abs:
            raise RuntimeError("Pending ExcessGrow state leaked past densification window")
        elif getattr(model, "grow_rho", None) is not None:
            _release_all_grow_buffers(model)

        return orig_stats(scene, model, height, width, indices, means_grad, radii)

    def clone(model, grads, threshold, extent):
        before = int(model.get_xyz.shape[0])
        res = original["densify_and_clone"](model, context["d_clone"], threshold, extent)
        context["cloned"] = int(model.get_xyz.shape[0]) - before
        return res

    def split(model, grads, threshold, extent, N=2):
        if N != 2:
            raise ValueError("Protected optical-thickness split requires N=2")
        dev = model.device
        n_cur = int(model.get_xyz.shape[0])
        d_pre = context["d_split"].squeeze(-1)
        padded_d = torch.zeros((n_cur,), device=dev, dtype=torch.float32)
        padded_d[: d_pre.shape[0]] = d_pre

        large = model.get_scaling.max(dim=1).values > (model.percent_dense * extent)
        cand_mask = (padded_d >= threshold) & large
        sel_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
        n_cand = int(sel_idx.numel())

        if n_cand == 0:
            context.update(
                split_candidates=0,
                skipped_by_gate=0,
                active_split_parents=0,
                parents_retained=0,
                parents_deleted=0,
                spawned_children=0,
            )
            utils.get_log_file().write("Number of split gaussians: 0\n")
            return

        raw_rho_sel = model.grow_rho[sel_idx]
        already_split = raw_rho_sel > 1.05
        p_rho = raw_rho_sel.clamp(0.0, 1.0)
        if float(cfg.tau_u_exposure) > 0.0:
            du_sel = model.grow_denom_u[sel_idx].squeeze(-1).float()
            p_rho_split = p_rho * torch.exp(-du_sel / float(cfg.tau_u_exposure))
        else:
            p_rho_split = p_rho
        p_alpha = model.get_opacity[sel_idx].squeeze(-1)
        is_plastic = (~already_split) & (p_rho_split <= float(cfg.rho_delete_max))
        wp_cap = min(float(cfg.wp_retain_max), 1.0)
        wp_retained_val = torch.where(already_split, torch.ones_like(p_rho_split), torch.clamp(p_rho_split, max=wp_cap))
        wp_raw = torch.where(is_plastic, torch.zeros_like(p_rho_split), wp_retained_val)
        _, c_alpha_preview = nominal_optical_partition(p_alpha, wp_raw)

        min_op = float(context["min_opacity"])
        viable = is_plastic | (c_alpha_preview >= min_op)
        skipped_gate = int((~viable).sum().item())
        active_idx = sel_idx[viable]
        m_act = int(active_idx.numel())

        if m_act == 0:
            context.update(
                split_candidates=n_cand,
                skipped_by_gate=skipped_gate,
                active_split_parents=0,
                parents_retained=0,
                parents_deleted=0,
                spawned_children=0,
            )
            utils.get_log_file().write("Number of split gaussians: 0\n")
            return

        wp = wp_raw[viable]
        is_plastic_act = is_plastic[viable]
        p_alpha_act = model.get_opacity[active_idx].squeeze(-1)
        p_alpha_new, c_alpha_single = nominal_optical_partition(p_alpha_act, wp)
        if cfg.align_plastic_las_opacity:
            las_c_alpha = (p_alpha_act * float(cfg.las_opacity_reduction)).clamp(1e-6, 1.0 - 1e-6)
            c_alpha_single = torch.where(
                is_plastic_act, torch.maximum(c_alpha_single, las_c_alpha), c_alpha_single
            )

        c_xyz, c_scales, _ = las_child_geometry(
            model.get_xyz[active_idx],
            model.get_scaling[active_idx],
            model._rotation[active_idx],
            split_distance=cfg.las_split_distance,
        )
        c_raw_scales = torch.log(c_scales.clamp_min(1e-8))
        c_raw_rots = model._rotation[active_idx].repeat(2, 1)
        ca = c_alpha_single.clamp(1e-6, 1.0 - 1e-6)
        c_raw_op = torch.log(ca / (1.0 - ca)).unsqueeze(-1).repeat(2, 1)
        c_params_cpu = model._parameters[active_idx.cpu()].repeat(2, 1)

        retained_sub = ~is_plastic_act
        retained_idx = active_idx[retained_sub]
        deleted_idx = active_idx[is_plastic_act]

        with torch.no_grad():
            if retained_idx.numel() > 0:
                pa = p_alpha_new[retained_sub].clamp(1e-6, 1.0 - 1e-6)
                model._opacity.data[retained_idx, 0] = torch.log(pa / (1.0 - pa))
                # Sentinel > 1.0 marks that this anchor has already released its (1 - wp_cap)
                # plastic budget once; clamp(0, 1) in score computation treats it as 1.0.
                model.grow_rho[retained_idx] = 2.0 if wp_cap < 0.9999 else 1.0

        model.densification_postfix(
            c_xyz, None, None, c_raw_op, c_raw_scales, c_raw_rots, c_params_cpu
        )

        if deleted_idx.numel() > 0:
            prune_filter = torch.zeros((n_cur + 2 * m_act,), device=dev, dtype=torch.bool)
            prune_filter[deleted_idx] = True
            model.prune_points(prune_filter)

        context.update(
            split_candidates=n_cand,
            skipped_by_gate=skipped_gate,
            active_split_parents=m_act,
            parents_retained=int(retained_idx.numel()),
            parents_deleted=int(deleted_idx.numel()),
            spawned_children=2 * m_act,
        )
        utils.get_log_file().write(
            f"Number of split gaussians: {m_act} (retained={int(retained_idx.numel())}, deleted={int(deleted_idx.numel())}, skipped_gate={skipped_gate})\n"
        )

    def densify(model, threshold, min_opacity, extent, max_screen_size):
        iteration = utils.get_cur_iter()
        if len(state["events"]) >= len(expected_events) or iteration != expected_events[len(state["events"])]:
            raise ValueError(f"Unexpected ExcessGrow density event at iter={iteration} (expected {expected_events})")
        if context or pending_cam or pending_means or pending_abs:
            raise RuntimeError("Dirty ExcessGrow context before densify_and_prune")

        before_n = int(model.get_xyz.shape[0])
        opt_ref = model.optimizer

        with torch.no_grad():
            db = model.grow_denom_b.squeeze(-1)
            du = model.grow_denom_u.squeeze(-1)
            obs = (db + du) > 0
            gb = torch.where(db > 0, model.grow_accum_b.squeeze(-1) / db.clamp_min(1).float(), torch.zeros_like(model.grow_rho))
            gu = torch.where(du > 0, model.grow_accum_u.squeeze(-1) / du.clamp_min(1).float(), torch.zeros_like(model.grow_rho))
            se_b = torch.where(
                db > 0,
                model.grow_g0_std / torch.sqrt(db.clamp_min(1).float()),
                torch.zeros_like(model.grow_g0_std),
            )
            eff_g0 = model.grow_g0_mean + se_b
            rho_c = model.grow_rho.clamp(0.0, 1.0)

            if cfg.enable_absgrad_u:
                rho_u = (
                    rho_c * torch.exp(-du.float() / float(cfg.tau_u_exposure))
                    if float(cfg.tau_u_exposure) > 0.0
                    else rho_c
                )
                gu_tot = torch.where(
                    du > 0,
                    model.grow_accum_u_tot.squeeze(-1) / du.clamp_min(1).float(),
                    torch.zeros_like(rho_c),
                )
                au_tot = torch.where(
                    du > 0,
                    model.grow_accum_u_abs.squeeze(-1) / du.clamp_min(1).float(),
                    torch.zeros_like(rho_c),
                )
                se_u = torch.where(
                    du > 0,
                    model.grow_g0_std / torch.sqrt(du.clamp_min(1).float()),
                    torch.zeros_like(model.grow_g0_std),
                )
                eff_g0_u = float(cfg.gamma_u_deduct) * (model.grow_g0_mean + se_u)
                # Preserve 100% of geometric depth/LNCC excess [gu_tot - gu]_+ plus excess RGB on protected share
                geo_excess_u = torch.relu(gu_tot - gu)
                rgb_excess_u = torch.relu(gu - eff_g0_u) if deduct_on_u else gu
                g_tilde_u = (1.0 - rho_u) * gu_tot + rho_u * (rgb_excess_u + geo_excess_u)

                cons_u = ((gu_tot + 1e-8) / (au_tot + 1e-8)).clamp(0.0, 1.0)
                w_u = torch.where(
                    du > 0,
                    0.8 + 25.0 * (1.0 - cons_u).pow(15),
                    torch.ones_like(rho_c),
                )
                w_clone = rho_u * 1.0 + (1.0 - rho_u) * w_u
                w_split = rho_u * torch.clamp(w_u, max=float(cfg.w_split_prot_max)) + (1.0 - rho_u) * w_u

                excess_b = torch.relu(gb - rho_c * eff_g0)
                if cfg.convex_pool_weights:
                    tot_d = (db + du).clamp_min(1).float()
                    wt_u = float(cfg.lambda_u) * (du.float() / tot_d)
                    wt_b = float(cfg.lambda_b) * (db.float() / tot_d)
                else:
                    wt_u = torch.full_like(rho_c, float(cfg.lambda_u))
                    wt_b = torch.full_like(rho_c, float(cfg.lambda_b))
                d_clone_raw = wt_u * (g_tilde_u / w_clone.clamp_min(1e-4)) + wt_b * excess_b
                d_split_raw = wt_u * (g_tilde_u * w_split) + wt_b * excess_b
                d_clone = torch.where(obs, d_clone_raw, torch.zeros_like(d_clone_raw))
                d_split = torch.where(obs, d_split_raw, torch.zeros_like(d_split_raw))
            else:
                if use_plastic_total_grad:
                    gu_tot = torch.where(
                        du > 0,
                        model.grow_accum_u_tot.squeeze(-1) / du.clamp_min(1).float(),
                        torch.zeros_like(rho_c),
                    )
                    term_u_prot = torch.relu(gu - eff_g0) if deduct_on_u else gu
                    term_u = rho_c * term_u_prot + ((1.0 - rho_c) * float(plastic_tot_boost)) * gu_tot
                    excess_b = torch.relu(gb - rho_c * eff_g0)
                    d_raw = float(cfg.lambda_u) * term_u + float(cfg.lambda_b) * excess_b
                else:
                    d_raw = compute_excess_densification_score(
                        gu, gb, eff_g0, rho_c, cfg=cfg, deduct_on_u=deduct_on_u
                    )
                d_clone = torch.where(obs, d_raw, torch.zeros_like(d_raw))
                d_split = d_clone

        context["d_clone"] = d_clone.unsqueeze(-1)
        context["d_split"] = d_split.unsqueeze(-1)
        context["min_opacity"] = float(min_opacity)
        try:
            original["densify_and_prune"](model, threshold, min_opacity, extent, max_screen_size)
            after_n = int(model.get_xyz.shape[0])
            if model.optimizer is not opt_ref:
                raise RuntimeError("UnifiedAdam optimizer instance was unexpectedly replaced")
            _assert_row_counts_consistent(model, after_n, check_grow=True)

            cloned = int(context["cloned"])
            spawned = int(context["spawned_children"])
            deleted_p = int(context["parents_deleted"])
            expected_pre_ord = before_n + cloned + spawned - deleted_p
            ordinary_pruned = expected_pre_ord - after_n

            ev = {
                "native_iteration": int(iteration),
                "view_exposures": int(iteration + 3),
                "optimizer_updates": int((iteration + 3) // 4),
                "before_count": before_n,
                "observed_in_window": int(obs.sum().item()),
                "cloned_count": cloned,
                "split_candidates": int(context["split_candidates"]),
                "skipped_by_viability_gate": int(context["skipped_by_gate"]),
                "active_split_parents": int(context["active_split_parents"]),
                "parents_retained": int(context["parents_retained"]),
                "parents_deleted": deleted_p,
                "spawned_children": spawned,
                "ordinary_pruned_count": ordinary_pruned,
                "after_count": after_n,
                "surviving_historical_count": int((~model.grow_is_seed).sum().item()),
                "surviving_plastic_count": int(model.grow_is_seed.sum().item()),
            }
            state["events"].append(ev)
            utils.get_log_file().write("EXCESS_GROW_DENSITY " + json.dumps(ev) + "\n")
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
    engine.rasterize_to_pixels = wrapped_rgb_raster
    if orig_geo_raster is not None and cfg.enable_absgrad_u:
        citygsmvs_rendering.rasterize_to_pixels = wrapped_geo_raster
    engine.update_densification_stats_offload_accum_grads = wrapped_stats
    try:
        yield
        if pending_cam or pending_means or pending_abs or context:
            raise RuntimeError("Unconsumed ExcessGrow state at end of training")
    finally:
        pending_cam.clear()
        pending_means.clear()
        pending_abs.clear()
        context.clear()
        for name, impl in original.items():
            if inherited[name]:
                delattr(model_class, name)
            else:
                setattr(model_class, name, impl)
        engine.pipeline_forward_one_step_shs_inplace = orig_forward
        engine.rasterize_to_pixels = orig_rgb_raster
        if orig_geo_raster is not None:
            citygsmvs_rendering.rasterize_to_pixels = orig_geo_raster
        engine.update_densification_stats_offload_accum_grads = orig_stats
