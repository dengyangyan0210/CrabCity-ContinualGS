#!/usr/bin/env python3
"""Edge-Aware Manifold Bilateral Scale Modulation for SfM-guided monocular depth completion.

Lifts 2D image pixels u = (x, y) into a compact 4D joint spatial-geometric-photometric
bilateral grid B = [Gx, Gy, Gd, Gl] parameterized by:
  (x / s_x, y / s_y, inv_d01(u) * (Gd - 1), luma01(u) * (Gl - 1))

Crucially, following bilateral-manifold geometry (Barron & Poole, ECCV 2016), graph
Laplacian edge conductances are weighted by the splatted pixel occupancy mass
sqrt(m_i * m_j) of the 2D image sheet inside 4D space. Empty 4D cells between depth or
luminance discontinuities act as natural insulators (conductance ~ 0), preventing
cross-edge scale leakage across building facades, occlusion jumps, and the skyline,
while propagating SfM metric scale smoothly across textureless surfaces (roofs, roads,
canopies) along the occupied manifold.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BilateralModulationConfig:
    grid_shape: tuple[int, int, int, int] = (44, 33, 16, 8)
    data_fidelity: float = 15.0
    lam_smooth: tuple[float, float, float, float] = (1.0, 1.0, 0.6, 0.5)
    empty_conductance_eps: float = 1e-4
    reg_zero: float = 1e-4
    irls_steps: int = 2
    huber_delta: float = 0.06
    pcg_iters: int = 60
    conf_data_gain: float = 10.0
    conf_lam: tuple[float, float, float, float] = (2.0, 2.0, 0.5, 0.5)
    conf_reg: float = 0.15
    conf_pcg_iters: int = 50
    max_abs_log_scale: float = 1.5


_CORNER_BITS_4D = tuple(itertools.product((0, 1), repeat=4))


def _bilinear_sample_2d(field_hw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sample [H, W] tensor at pixel coordinates x in [0, W-1], y in [0, H-1]."""
    H, W = field_hw.shape
    gx = (x / max(W - 1, 1)) * 2.0 - 1.0
    gy = (y / max(H - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(
        field_hw[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled.reshape(-1)


def lift_full_image_coords(
    inv_d01: torch.Tensor,
    luma01: torch.Tensor,
    grid_shape: tuple[int, int, int, int],
) -> torch.Tensor:
    """Lift all [H, W] pixels to continuous 4D bilateral grid coordinates [H*W, 4]."""
    H, W = inv_d01.shape
    Gx, Gy, Gd, Gl = grid_shape
    ys = torch.linspace(0.0, Gy - 1.0, H, device=inv_d01.device, dtype=torch.float32)
    xs = torch.linspace(0.0, Gx - 1.0, W, device=inv_d01.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dd = inv_d01.clamp(0.0, 1.0) * (Gd - 1.0)
    ll = luma01.clamp(0.0, 1.0) * (Gl - 1.0)
    return torch.stack([xx, yy, dd, ll], dim=-1).reshape(-1, 4)


def splat_4d(
    coords: torch.Tensor,
    weights: torch.Tensor,
    values: torch.Tensor | None,
    shape: tuple[int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Quadrilinear splatting of [K, 4] points onto 4D bilateral grid `shape`."""
    device = coords.device
    eps = 1e-6
    hi_max = torch.tensor([s - 1 for s in shape], device=device, dtype=torch.long)
    c = torch.minimum(coords.clamp(min=0.0), hi_max.float() - eps)
    lo = c.floor().long()
    frac = c - lo.float()

    strides = torch.tensor(
        [shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1],
        device=device,
        dtype=torch.long,
    )
    M = shape[0] * shape[1] * shape[2] * shape[3]
    w_grid = torch.zeros(M, device=device, dtype=torch.float32)
    b_grid = torch.zeros(M, device=device, dtype=torch.float32) if values is not None else None

    for bits in _CORNER_BITS_4D:
        b_vec = torch.tensor(bits, device=device, dtype=torch.long)
        w_corner = torch.ones_like(weights)
        for d, bit in enumerate(bits):
            w_corner = w_corner * (frac[:, d] if bit else (1.0 - frac[:, d]))
        idx = ((lo + b_vec).clamp(max=hi_max) * strides).sum(dim=-1)
        wk = weights * w_corner
        w_grid.scatter_add_(0, idx, wk)
        if b_grid is not None:
            b_grid.scatter_add_(0, idx, wk * values)

    return w_grid.reshape(shape), (b_grid.reshape(shape) if b_grid is not None else None)


def slice_4d(grid: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Quadrilinear slicing from 4D `grid` [Gx, Gy, Gd, Gl] at `coords` [N, 4]."""
    shape = grid.shape
    device = coords.device
    eps = 1e-6
    hi_max = torch.tensor([s - 1 for s in shape], device=device, dtype=torch.long)
    c = torch.minimum(coords.clamp(min=0.0), hi_max.float() - eps)
    lo = c.floor().long()
    frac = c - lo.float()

    strides = torch.tensor(
        [shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1],
        device=device,
        dtype=torch.long,
    )
    flat_grid = grid.reshape(-1)
    out = torch.zeros(coords.shape[0], device=device, dtype=torch.float32)

    for bits in _CORNER_BITS_4D:
        b_vec = torch.tensor(bits, device=device, dtype=torch.long)
        w_corner = torch.ones(coords.shape[0], device=device, dtype=torch.float32)
        for d, bit in enumerate(bits):
            w_corner = w_corner * (frac[:, d] if bit else (1.0 - frac[:, d]))
        idx = ((lo + b_vec).clamp(max=hi_max) * strides).sum(dim=-1)
        out = out + w_corner * flat_grid[idx]

    return out


def build_manifold_conductances(
    mass_grid: torch.Tensor,
    lam: tuple[float, float, float, float],
    eps_cond: float,
) -> tuple[list[torch.Tensor | None], torch.Tensor]:
    """Compute edge conductances g_ij = lam_d * sqrt(m_i * m_j) + eps and vertex degrees."""
    # Normalize mass so occupied manifold vertices have unit-order mass (~1.0)
    pos = mass_grid[mass_grid > 1e-3]
    scale = float(pos.mean().item()) if pos.numel() > 0 else 1.0
    m_norm = (mass_grid / max(scale, 1e-6)).clamp(0.0, 4.0)

    conds: list[torch.Tensor | None] = []
    deg = torch.zeros_like(mass_grid)
    for dim, weight in enumerate(lam):
        if weight == 0.0 or mass_grid.shape[dim] <= 1:
            conds.append(None)
            continue
        sl_lo = [slice(None)] * 4
        sl_hi = [slice(None)] * 4
        sl_lo[dim] = slice(0, -1)
        sl_hi[dim] = slice(1, None)
        g = float(weight) * (torch.sqrt(m_norm[tuple(sl_lo)] * m_norm[tuple(sl_hi)]) + float(eps_cond))
        conds.append(g)
        deg[tuple(sl_lo)] += g
        deg[tuple(sl_hi)] += g
    return conds, deg


def apply_manifold_laplacian_4d(
    x: torch.Tensor, conds: list[torch.Tensor | None]
) -> torch.Tensor:
    """Matrix-free manifold-weighted 4D Laplacian L_M * x."""
    out = torch.zeros_like(x)
    for dim, g in enumerate(conds):
        if g is None:
            continue
        sl_lo = [slice(None)] * 4
        sl_hi = [slice(None)] * 4
        sl_lo[dim] = slice(0, -1)
        sl_hi[dim] = slice(1, None)
        flux = g * (x[tuple(sl_hi)] - x[tuple(sl_lo)])
        out[tuple(sl_hi)] += flux
        out[tuple(sl_lo)] -= flux
    return out


def pcg_solve_manifold_4d(
    w_diag: torch.Tensor,
    rhs: torch.Tensor,
    conds: list[torch.Tensor | None],
    lap_deg: torch.Tensor,
    reg_diag: torch.Tensor | float,
    iters: int,
) -> torch.Tensor:
    """Jacobi-preconditioned Conjugate Gradient for (diag(w) + L_M + diag(reg)) x = rhs."""
    deg = w_diag + lap_deg + reg_diag
    inv_diag = 1.0 / deg.clamp_min(1e-8)

    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = inv_diag * r
    p = z.clone()
    rz = torch.sum(r * z)
    tol = 1e-12 * float(torch.sum(rhs * rhs).item() + 1.0)
    for _ in range(iters):
        if float(rz.item()) <= tol:
            break
        Ap = w_diag * p + apply_manifold_laplacian_4d(p, conds) + reg_diag * p
        denom = torch.sum(p * Ap).clamp_min(1e-12)
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * Ap
        z = inv_diag * r
        rz_new = torch.sum(r * z)
        beta = rz_new / rz.clamp_min(1e-12)
        p = z + beta * p
        rz = rz_new
    return x


@torch.no_grad()
def bilateral_modulate_depth(
    inv_d01: torch.Tensor,
    luma01: torch.Tensor,
    s0: float,
    b0: float,
    uv_sfm: torch.Tensor,
    z_sfm: torch.Tensor,
    c_sfm: torch.Tensor,
    cfg: BilateralModulationConfig = BilateralModulationConfig(),
) -> dict[str, torch.Tensor]:
    """Compute non-rigidly SfM-modulated metric depth Z_hat and confidence W_conf."""
    H, W = inv_d01.shape
    raw_nu0 = float(s0) * inv_d01 + float(b0)
    valid_global = torch.isfinite(raw_nu0) & (raw_nu0 > 1e-7)

    min_sfm_nu = float((1.0 / z_sfm.max()).item()) if z_sfm.numel() > 0 else 1e-4
    max_sfm_nu = float((1.0 / z_sfm.min()).item()) if z_sfm.numel() > 0 else 10.0
    nu_floor = max(1e-6, 0.1 * min_sfm_nu)
    nu_ceil = max(10.0 * max_sfm_nu, nu_floor * 100.0)
    nu0 = raw_nu0.clamp(min=nu_floor, max=nu_ceil)
    Z0 = 1.0 / nu0

    if uv_sfm.numel() == 0:
        zeros = torch.zeros_like(Z0)
        return {
            "z_global": Z0,
            "valid_global": valid_global,
            "z_modulated": Z0.clone(),
            "phi": zeros,
            "confidence": zeros.clone(),
        }

    # 1. Lift full image to build the 2D image manifold occupancy mass in 4D bilateral space
    full_coords = lift_full_image_coords(inv_d01, luma01, cfg.grid_shape)
    pix_ones = torch.ones(full_coords.shape[0], device=inv_d01.device, dtype=torch.float32)
    mass_grid, _ = splat_4d(full_coords, pix_ones, None, cfg.grid_shape)
    conds, lap_deg = build_manifold_conductances(
        mass_grid, cfg.lam_smooth, cfg.empty_conductance_eps
    )

    # 2. Subpixel sampling at SfM 2D projections
    ux = uv_sfm[:, 0].clamp(0.0, W - 1.0)
    uy = uv_sfm[:, 1].clamp(0.0, H - 1.0)
    z0_at_k = _bilinear_sample_2d(Z0, ux, uy).clamp_min(1e-6)
    inv_d_at_k = _bilinear_sample_2d(inv_d01, ux, uy).clamp(0.0, 1.0)
    luma_at_k = _bilinear_sample_2d(luma01, ux, uy).clamp(0.0, 1.0)

    y_obs = torch.log(z_sfm.clamp_min(1e-6) / z0_at_k).clamp(
        -cfg.max_abs_log_scale, cfg.max_abs_log_scale
    )

    Gx, Gy, Gd, Gl = cfg.grid_shape
    anchor_coords = torch.stack(
        [
            ux / max(W - 1, 1) * (Gx - 1.0),
            uy / max(H - 1, 1) * (Gy - 1.0),
            inv_d_at_k * (Gd - 1.0),
            luma_at_k * (Gl - 1.0),
        ],
        dim=-1,
    )

    # 3. Solve with Huber-IRLS outlier suppression
    base_weights = c_sfm * float(cfg.data_fidelity)
    weights = base_weights.clone()
    w_grid = b_grid = phi_grid = None
    for step in range(max(1, cfg.irls_steps)):
        w_grid, b_grid = splat_4d(anchor_coords, weights, y_obs, cfg.grid_shape)
        phi_grid = pcg_solve_manifold_4d(
            w_grid, b_grid, conds=conds, lap_deg=lap_deg, reg_diag=cfg.reg_zero, iters=cfg.pcg_iters
        )
        if step + 1 < cfg.irls_steps:
            pred_k = slice_4d(phi_grid, anchor_coords)
            abs_res = (y_obs - pred_k).abs()
            huber = torch.where(
                abs_res <= cfg.huber_delta,
                torch.ones_like(abs_res),
                cfg.huber_delta / abs_res.clamp_min(1e-8),
            )
            weights = base_weights * huber

    # 4. Harmonic support confidence W(u) in [0, 1) on the occupied manifold
    conf_conds, conf_deg = build_manifold_conductances(
        mass_grid, cfg.conf_lam, cfg.empty_conductance_eps
    )
    w_conf_src = (w_grid / max(float(cfg.data_fidelity), 1e-6)) * float(cfg.conf_data_gain)
    pos_m = mass_grid[mass_grid > 1e-3]
    m_scale = float(pos_m.mean().item()) if pos_m.numel() > 0 else 1.0
    m_sink = float(cfg.conf_reg) * (mass_grid / max(m_scale, 1e-6)).clamp(min=0.05, max=2.0)
    q_grid = pcg_solve_manifold_4d(
        w_conf_src, w_conf_src, conds=conf_conds, lap_deg=conf_deg, reg_diag=m_sink, iters=cfg.conf_pcg_iters
    )

    phi_full = slice_4d(phi_grid, full_coords).reshape(H, W).clamp(
        -cfg.max_abs_log_scale, cfg.max_abs_log_scale
    )
    conf_full = slice_4d(q_grid, full_coords).reshape(H, W).clamp(0.0, 1.0)
    Z_hat = Z0 * torch.exp(phi_full)

    return {
        "z_global": Z0,
        "valid_global": valid_global,
        "z_modulated": Z_hat,
        "phi": phi_full,
        "confidence": conf_full,
    }


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def read_colmap_sparse_anchors(
    source_dir: Path, image_names: list[str], point_max_error: float = 1.7
) -> dict[str, dict[str, np.ndarray | tuple[int, int]]]:
    """Read leakage-free 2D-3D COLMAP anchors (uv, camera_z, reproj_error, track_len)."""
    sparse = source_dir / "sparse/0"
    cam_models = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4)}
    cameras = {}
    with (sparse / "cameras.bin").open("rb") as f:
        num_cams, = struct.unpack("<Q", f.read(8))
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            if model_id not in cam_models:
                raise ValueError(f"Unsupported COLMAP camera model id: {model_id}")
            _, n_params = cam_models[model_id]
            f.read(8 * n_params)
            cameras[cam_id] = (int(width), int(height))

    requested = set(image_names)
    obs_dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
    images = {}
    with (sparse / "images.bin").open("rb") as f:
        num_imgs, = struct.unpack("<Q", f.read(8))
        for _ in range(num_imgs):
            rec = struct.unpack("<i7di", f.read(64))
            name_buf = bytearray()
            while (b := f.read(1)) != b"\x00":
                name_buf.extend(b)
            name = name_buf.decode("utf-8")
            n_obs, = struct.unpack("<Q", f.read(8))
            if name not in requested:
                f.seek(n_obs * 24, 1)
                continue
            obs = np.frombuffer(f.read(n_obs * 24), dtype=obs_dtype)
            obs = obs[obs["id"] >= 0]
            images[name] = (rec, obs, cameras[rec[8]])

    missing = sorted(requested - set(images))
    if missing:
        raise ValueError(f"Images absent from COLMAP source {sparse}: {missing[:5]}")

    with (sparse / "points3D.bin").open("rb") as f:
        n_pts, = struct.unpack("<Q", f.read(8))
        ids = np.empty(n_pts, dtype=np.int64)
        xyz = np.empty((n_pts, 3), dtype=np.float64)
        errs = np.empty(n_pts, dtype=np.float32)
        sup = np.empty(n_pts, dtype=np.int32)
        for i in range(n_pts):
            pid, px, py, pz, _, _, _, err = struct.unpack("<Q3d3Bd", f.read(43))
            tlen, = struct.unpack("<Q", f.read(8))
            f.seek(tlen * 8, 1)
            ids[i] = pid
            xyz[i] = (px, py, pz)
            errs[i] = err
            sup[i] = tlen

    order = np.argsort(ids)
    ids, xyz, errs, sup = ids[order], xyz[order], errs[order], sup[order]

    out = {}
    for name in image_names:
        rec, obs, (cam_w, cam_h) = images[name]
        if len(obs) == 0 or len(ids) == 0:
            out[name] = {
                "xy": np.zeros((0, 2), dtype=np.float32),
                "z": np.zeros((0,), dtype=np.float32),
                "err": np.zeros((0,), dtype=np.float32),
                "support": np.zeros((0,), dtype=np.int32),
                "cam_size": (cam_w, cam_h),
            }
            continue
        idx = np.minimum(np.searchsorted(ids, obs["id"]), len(ids) - 1)
        keep = (ids[idx] == obs["id"]) & (errs[idx] <= point_max_error) & (sup[idx] >= 2)
        obs, idx = obs[keep], idx[keep]
        rot = _qvec2rotmat(np.asarray(rec[1:5], dtype=np.float64))
        tvec = np.asarray(rec[5:8], dtype=np.float64)
        cam_xyz = xyz[idx] @ rot.T + tvec
        fin = np.isfinite(cam_xyz).all(axis=1) & (cam_xyz[:, 2] > 1e-3)
        out[name] = {
            "xy": np.column_stack([obs["x"][fin], obs["y"][fin]]).astype(np.float32),
            "z": cam_xyz[fin, 2].astype(np.float32),
            "err": errs[idx][fin].astype(np.float32),
            "support": sup[idx][fin].astype(np.int32),
            "cam_size": (cam_w, cam_h),
        }
    return out
