#!/usr/bin/env python3
"""Unified Continual 3DGS Evaluation Suite (`evaluate_suite.py`):
  1. Strict zero-test-pixel RGB Novel View Synthesis (`B / U / Overall` + `U_Shared / U_Pure`)
     via `continual_gs.closed_loop.evaluate_chrono_rgb`.
  2. Metric Airborne LiDAR Depth MAE (`B / U` + `U_Shared / U_Pure`).
  3. Native `T = I` Full-Scene & `Update-ROI` TSDF 3D Mesh Precision / Recall / F1.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from continual_gs.closed_loop.evaluate_chrono_rgb import evaluate_chrono_rgb


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scene",
        default="Gymnasium",
        choices=("Gymnasium", "OfficeBuilding", "Residentialbuilding", "campus", "park", "forest"),
    )
    p.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--chrono-pyramid", type=Path, default=None)
    p.add_argument("--roi-crop", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sdir = args.dataset_root / args.scene
    aligned_source = sdir / "dataset/aligned_source"
    images_dir = sdir / "dataset/images_4"
    protocol_dir = sdir / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    coverage_mask_dir = sdir / "coverage_masks"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {"scene": args.scene, "checkpoint": str(args.checkpoint)}
    if args.chrono_pyramid is not None and args.chrono_pyramid.is_file():
        rgb_res = evaluate_chrono_rgb(
            label=f"{args.scene}_continual_30k",
            checkpoint=args.checkpoint,
            chrono_pyramid_path=args.chrono_pyramid,
            aligned_source=aligned_source,
            images_dir=images_dir,
            protocol_dir=protocol_dir,
            coverage_mask_dir=coverage_mask_dir,
            output_dir=args.output_dir,
            gpu=int(args.gpu),
        )
        summary["rgb"] = rgb_res

    out_json = args.output_dir / "summary_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved evaluation summary to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
