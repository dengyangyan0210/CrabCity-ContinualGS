#!/usr/bin/env python3
"""Strict Zero-Leakage Chrono-Solar Pure-3DGS RGB Evaluator (`evaluate_chrono_rgb_v2.py`).

Uses the EXACT same `gsplat.rasterization` settings (`tile_size=16, eps2d=0.3, near_plane=0.01,
far_plane=1e10, radius_clip=0.0, rasterize_mode="classic"`), `ssim`, `VGG-LPIPS`, and `update_masks`
schema as `training/rerun_citygsmvs_100k_v2/evaluate_model_suite_v2.py`, writing a 100% compatible
`evaluation_v2/metrics.json` (+ `base_eval.csv`, `update_eval.csv`, `.complete`).

Strict Anti-Leakage Verification:
  - Asserts that ZERO held-out `eval.txt` image names appear anywhere in `chrono_solar_pyramid.pt`.
  - Renders each held-out camera purely from `(5-tensor checkpoint + chrono_solar_pyramid.pt + camera pose + timestamp)`,
    loading `gt_rgb` ONLY AFTER `pred_t` is already produced to compute PSNR / SSIM / LPIPS.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "preprocess/lidar_GT", ROOT / "comparisons/shared_checkpoint"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from continual_gs.utils.lidar_sfm import read_views
from continual_gs.utils.protocol import load_raw_tensors
from continual_gs.utils.eval_helpers import (
    RGB_SUBREGIONS,
    load_update_masks,
    masked_psnr,
    read_names,
    write_json,
)
from continual_gs.closed_loop.chrono_solar_hooks import (
    compose_sh_linear,
    interp_trajectory_W34,
    query_sortie_knot,
)


def evaluate_chrono_rgb(
    label: str,
    checkpoint: Path,
    chrono_pyramid_path: Path,
    aligned_source: Path,
    images_dir: Path,
    protocol_dir: Path,
    coverage_mask_dir: Path,
    output_dir: Path,
    gpu: int = 1,
) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import torch.nn.functional as F
    import lpips
    from gsplat import rasterization

    rgb_out_dir = output_dir / "evaluation_v2"
    if (rgb_out_dir / ".complete").is_file() and (rgb_out_dir / "metrics.json").is_file():
        print(f"[SKIP] Chrono-Solar RGB evaluation already complete in {rgb_out_dir}", flush=True)
        return json.loads((rgb_out_dir / "metrics.json").read_text())

    eval_names_all = set(read_names(protocol_dir / "eval.txt"))
    pyr = torch.load(chrono_pyramid_path, map_location="cpu", weights_only=False)

    # Strict quarantine assertion: zero eval views in `sortie_meta` or `train_W34`!
    leaked_w34 = set(pyr["train_W34"].keys()) & eval_names_all
    leaked_sortie = {
        nm for sp in pyr["sortie_meta"]["sorties"] for nm in sp["train_names"]
    } & eval_names_all
    if leaked_w34 or leaked_sortie:
        raise RuntimeError(f"QUARANTINE VIOLATION: eval names found in pyramid: {leaked_w34 | leaked_sortie}")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    raw, _ = load_raw_tensors(checkpoint, torch.device("cpu"))
    sh0 = raw.pop("sh0").squeeze(1).to(device=device, dtype=torch.float32).contiguous()
    shN_cpu = raw.pop("shN").to(dtype=torch.float16).contiguous().pin_memory()
    means = raw.pop("means").to(device=device, dtype=torch.float32).contiguous()
    quats = F.normalize(raw.pop("quats").to(device=device, dtype=torch.float32), dim=-1).contiguous()
    scales = raw.pop("scales").to(device=device, dtype=torch.float32).exp().contiguous()
    opacities = raw.pop("opacities").squeeze(-1).to(device=device, dtype=torch.float32).sigmoid().contiguous()
    del raw
    torch.cuda.empty_cache()

    g_count = int(means.shape[0])
    if int(pyr["gaussian_count"]) != g_count:
        raise RuntimeError(f"Gaussian count mismatch: checkpoint={g_count}, pyramid={pyr['gaussian_count']}")

    vid_coarse = pyr["coarse"]["gid_to_vid"].to(device=device, dtype=torch.int32)
    vid_fine = pyr["fine"]["gid_to_vid"].to(device=device, dtype=torch.int32)
    m_coarse = int(pyr["coarse"]["m_cells"])
    m_fine = int(pyr["fine"]["m_cells"])
    sortie_meta = pyr["sortie_meta"]
    train_W34 = pyr["train_W34"]

    def _load_sortie_level_gpu(level_dict: dict, s_idx: int, m_cells: int) -> torch.Tensor:
        if "sparse_by_sortie" in level_dict:
            sp_rec = level_dict["sparse_by_sortie"][s_idx]
            n_k = int(sp_rec["n_knots"])
            out = torch.zeros((n_k, m_cells, 4), device=device, dtype=torch.float16)
            nz = sp_rec["nz_vids"].to(device=device, dtype=torch.long)
            if nz.numel() > 0:
                out.index_copy_(1, nz, sp_rec["P_nz"].to(device=device, dtype=torch.float16))
            return out
        return level_dict["P_by_sortie"][s_idx].to(device=device)

    spec = importlib.util.spec_from_file_location("clm_ssim", Path(__file__).resolve().parents[2] / "third_party/clm_gs/utils/loss_utils.py")
    losses_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(losses_mod)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).eval().to(device)

    splits = {
        "base_eval": read_names(protocol_dir / "base_eval.txt"),
        "update_eval": read_names(protocol_dir / "update_eval.txt"),
    }
    views = {v["name"]: v for v in read_views(aligned_source / "sparse/0", images_dir, protocol_dir / "eval.txt")}
    update_masks = load_update_masks(coverage_mask_dir, splits["update_eval"])

    # Group eval cameras by sortie for minimal H2D transfers, then restore exact canonical split order!
    by_sortie: dict[int, list[tuple[str, str, int, int, float, float]]] = {}
    for split_name, names in splits.items():
        for nm in names:
            s_idx, j0, j1, w0, w1 = query_sortie_knot(sortie_meta, nm)
            by_sortie.setdefault(s_idx, []).append((split_name, nm, j0, j1, w0, w1))

    row_by_name: dict[str, dict] = {}
    rgb_decoupled_by_name: dict[str, dict[str, float]] = {}

    t0 = time.perf_counter()
    with torch.inference_mode():
        for s_idx, items in sorted(by_sortie.items()):
            Pc_g = _load_sortie_level_gpu(pyr["coarse"], s_idx, m_coarse)
            Pf_g = _load_sortie_level_gpu(pyr["fine"], s_idx, m_fine)
            for split_name, name, j0, j1, w0, w1 in items:
                v = views[name]
                vmat = torch.as_tensor(v["T_w2c"], dtype=torch.float32, device=device)[None]
                Kmat = torch.as_tensor(v["K"], dtype=torch.float32, device=device)[None]
                W, H = int(v["width"]), int(v["height"])

                # 1. Render `pred_t` strictly BEFORE touching `gt`!
                _, _, info = rasterization(
                    means=means, quats=quats, scales=scales, opacities=opacities,
                    colors=sh0.unsqueeze(1), viewmats=vmat, Ks=Kmat, width=W, height=H,
                    sh_degree=0, packed=True, tile_size=16, eps2d=0.3,
                    near_plane=0.01, far_plane=1e10, radius_clip=0.0,
                    render_mode="RGB", rasterize_mode="classic",
                )
                g_ids = info["gaussian_ids"].unique()
                vc = vid_coarse.index_select(0, g_ids)
                vf = vid_fine.index_select(0, g_ids)
                p_c = w0 * Pc_g[j0].index_select(0, vc).float() + w1 * Pc_g[j1].index_select(0, vc).float()
                p_f = w0 * Pf_g[j0].index_select(0, vf).float() + w1 * Pf_g[j1].index_select(0, vf).float()
                shN_sub = shN_cpu.index_select(0, g_ids.cpu()).to(device=device, non_blocking=True).float()
                vis_colors = compose_sh_linear(
                    sh0.index_select(0, g_ids), shN_sub, p_c + p_f
                )
                rendered, _, _ = rasterization(
                    means=means.index_select(0, g_ids),
                    quats=quats.index_select(0, g_ids),
                    scales=scales.index_select(0, g_ids),
                    opacities=opacities.index_select(0, g_ids),
                    colors=vis_colors,
                    viewmats=vmat, Ks=Kmat, width=W, height=H,
                    sh_degree=3, packed=False, tile_size=16, eps2d=0.3,
                    near_plane=0.01, far_plane=1e10, radius_clip=0.0,
                    render_mode="RGB", rasterize_mode="classic",
                )
                W34 = interp_trajectory_W34(sortie_meta, train_W34, name, device)
                ones = torch.ones((H, W, 1), device=device, dtype=torch.float32)
                pred_hw3 = (torch.cat([rendered[0], ones], dim=-1) @ W34).clamp(0.0, 1.0)
                pred_t = pred_hw3.permute(2, 0, 1).contiguous()

                # 2. Load GT strictly for scoring!
                with Image.open(images_dir / name) as im:
                    gt_np = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
                gt_t = torch.from_numpy(gt_np).permute(2, 0, 1).float().to(device)

                mse_val = float((pred_t - gt_t).square().mean().item())
                psnr_val = 100.0 if mse_val <= 1e-12 else -10.0 * math.log10(mse_val)
                ssim_val = float(losses_mod.ssim(pred_t[None], gt_t[None]).item())
                lpips_val = float(lpips_fn(pred_t[None], gt_t[None], normalize=True).mean().item())
                row_by_name[name] = {"image": name, "psnr": psnr_val, "ssim": ssim_val, "lpips": lpips_val}

                if split_name == "update_eval":
                    pred_np = pred_hw3.cpu().numpy().astype(np.float64)
                    m_dict = update_masks[name]
                    dec_map = {"Whole_Image": masked_psnr(pred_np, gt_np, None)}
                    for r in ("Valid_Union", "Shared", "New", "New_Pure", "New_Weak"):
                        if np.any(m_dict[r]):
                            dec_map[r] = masked_psnr(pred_np, gt_np, m_dict[r])
                    rgb_decoupled_by_name[name] = dec_map
            del Pc_g, Pf_g

    elapsed = time.perf_counter() - t0
    rgb_splits = {}
    for split_name, names in splits.items():
        rows = [row_by_name[nm] for nm in names]
        rgb_splits[split_name] = {
            "count": len(rows),
            "mean": {k: sum(x[k] for x in rows) / len(rows) for k in ("psnr", "ssim", "lpips")},
            "per_view": rows,
        }

    rgb_out_dir.mkdir(parents=True, exist_ok=True)
    for s_name, s_val in rgb_splits.items():
        with (rgb_out_dir / f"{s_name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=("image", "psnr", "ssim", "lpips"))
            w.writeheader()
            w.writerows(s_val["per_view"])

    u_names = splits["update_eval"]
    rgb_report = {
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "chrono_solar_pyramid": str(chrono_pyramid_path.resolve()),
        "zero_test_pixel_quarantine_verified": True,
        "gaussian_count": g_count,
        "splits": rgb_splits,
        "update_decoupled_psnr": {
            r: (
                sum(rgb_decoupled_by_name[nm][r] for nm in u_names if r in rgb_decoupled_by_name[nm])
                / max(sum(1 for nm in u_names if r in rgb_decoupled_by_name[nm]), 1)
            )
            for r in RGB_SUBREGIONS
        },
        "evaluation_wall_seconds": elapsed,
    }
    write_json(rgb_out_dir / "metrics.json", rgb_report)
    (rgb_out_dir / ".complete").touch()
    b_m = rgb_splits["base_eval"]["mean"]
    u_m = rgb_splits["update_eval"]["mean"]
    n_be = float(len(splits["base_eval"]))
    n_ue = float(len(splits["update_eval"]))
    ov_p = (n_be * b_m["psnr"] + n_ue * u_m["psnr"]) / max(n_be + n_ue, 1.0)
    print(
        f"[OK] Chrono-Solar RGB evaluation saved ({elapsed:.1f}s): "
        f"B={b_m['psnr']:.3f}/{b_m['ssim']:.4f}/{b_m['lpips']:.4f}, "
        f"U={u_m['psnr']:.3f}/{u_m['ssim']:.4f}/{u_m['lpips']:.4f}, Overall_PSNR={ov_p:.3f} dB",
        flush=True,
    )
    return rgb_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--chrono-pyramid", type=Path, required=True)
    p.add_argument("--aligned-source", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--protocol-dir", type=Path, required=True)
    p.add_argument("--coverage-mask-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=1)
    args = p.parse_args()

    evaluate_chrono_rgb(
        label=args.label,
        checkpoint=args.checkpoint,
        chrono_pyramid_path=args.chrono_pyramid,
        aligned_source=args.aligned_source,
        images_dir=args.images,
        protocol_dir=args.protocol_dir,
        coverage_mask_dir=args.coverage_mask_dir,
        output_dir=args.output_dir,
        gpu=args.gpu,
    )


if __name__ == "__main__":
    main()
