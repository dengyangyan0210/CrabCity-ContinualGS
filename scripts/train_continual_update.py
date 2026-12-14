#!/usr/bin/env python3
"""Unified Continual 3DGS Training Entrypoint (`train_continual_update.py`).

Defaults to our primary configuration:
  - Stage 1/2: 4D Manifold Bilateral Scale Modulation + Beer-Lambert Volumetric Deficit Seeding (`D_occ`)
  - Stage 3  : 5-D Fisher Information Plasticity Network (`Fisher NSP-Net`, `lambda_stab = 0.80`)
               + Fused Decoupled Geometric Step Modulation + Co-Visibility Multi-View LNCC Stitching
  - Stage 4  : Chrono-Solar Dual-Scale (`2.5m + 0.35m`) Solid Surface-Voxel Jensen MM Consolidation
               & Closed-Form Shared Base Color `f_0` Purification
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from continual_gs.plasticity.fisher_plasticity_net import FisherNSPConfig
from continual_gs.closed_loop.chrono_solar_hooks import (
    compute_strict_chrono_quota_split,
    run_phase2_chrono_mm_consolidation,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scene",
        default="Gymnasium",
        choices=("Gymnasium", "OfficeBuilding", "Residentialbuilding", "campus", "park", "forest"),
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")),
    )
    p.add_argument("--initial-checkpoint", type=Path, required=True)
    p.add_argument("--seed-ply", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--clm-backbone-root", type=Path, default=REPO_ROOT / "third_party/clm_gs")
    p.add_argument("--fisher-lambda-stab", type=float, default=0.80, help="0.80 (balanced default) or 1.05 (compact)")
    p.add_argument("--fisher-tau-ent", type=float, default=0.20)
    p.add_argument("--enable-chrono-solar", action="store_true", default=True)
    p.add_argument("--no-chrono-solar", dest="enable_chrono_solar", action="store_false")
    p.add_argument("--chrono-mm-passes", type=int, default=5)
    p.add_argument("--total-budget", type=int, default=30000)
    p.add_argument("--base-percent", type=float, default=25.0)
    p.add_argument("--prealloc-capacity", type=int, default=42_000_000)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    scene_dir = args.dataset_root / args.scene
    protocol_dir = scene_dir / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    aligned_source = scene_dir / "dataset/aligned_source"
    images_dir = scene_dir / "dataset/images_4"

    fisher_cfg = FisherNSPConfig(
        lambda_stab=float(args.fisher_lambda_stab),
        tau_ent=float(args.fisher_tau_ent),
    )

    n_b_tr = len((protocol_dir / "base_train.txt").read_text().splitlines()) if (protocol_dir / "base_train.txt").is_file() else 1448
    n_u_tr = len((protocol_dir / "update_train.txt").read_text().splitlines()) if (protocol_dir / "update_train.txt").is_file() else 430

    if args.enable_chrono_solar:
        quota = compute_strict_chrono_quota_split(
            total_budget=int(args.total_budget),
            base_pct=float(args.base_percent),
            n_base_train=n_b_tr,
            n_update_train=n_u_tr,
            n_mm_passes=int(args.chrono_mm_passes),
            base_min_visits=12,
        )
    else:
        b_tot = int(round(args.total_budget * args.base_percent / 100.0))
        quota = {"phase1_iters": args.total_budget, "phase1_base": b_tot, "phase1_update": args.total_budget - b_tot, "phase2_total": 0}

    print(
        f"[ContinualGS] Scene={args.scene} | FisherNSP(in_dim={fisher_cfg.in_dim}, lambda_stab={fisher_cfg.lambda_stab}) | "
        f"ChronoSolar={args.enable_chrono_solar} | Quota={quota}",
        flush=True,
    )
    if args.dry_run:
        return 0

    from continual_gs.closed_loop.worker import run_continual_worker
    p1_ckpt = run_continual_worker(
        scene_dir=scene_dir,
        initial_checkpoint=args.initial_checkpoint,
        seed_ply=args.seed_ply,
        clm_backbone_root=args.clm_backbone_root,
        output_dir=args.output_dir,
        fisher_cfg=fisher_cfg,
        total_budget=int(args.total_budget),
        base_percent=float(args.base_percent),
        enable_chrono_phase1=bool(args.enable_chrono_solar),
        chrono_mm_passes=int(args.chrono_mm_passes),
        prealloc_capacity=int(args.prealloc_capacity),
        gpu=int(args.gpu),
    )

    if args.enable_chrono_solar:
        run_phase2_chrono_mm_consolidation(
            phase1_checkpoint=p1_ckpt,
            aligned_source=aligned_source,
            images_dir=images_dir,
            protocol_dir=protocol_dir,
            output_dir=args.output_dir,
            n_mm_passes=int(args.chrono_mm_passes),
            gpu=int(args.gpu),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
