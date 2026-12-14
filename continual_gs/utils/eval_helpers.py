#!/usr/bin/env python3
"""Lightweight evaluation helpers for decoupled `Shared / New / New_Pure / New_Weak` PSNR."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image

RGB_SUBREGIONS = ("Whole_Image", "Valid_Union", "Shared", "New", "New_Pure", "New_Weak")


def read_names(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def masked_psnr(pred_rgb01: np.ndarray, gt_rgb01: np.ndarray, mask: np.ndarray | None) -> float:
    diff2 = np.square(pred_rgb01.astype(np.float64) - gt_rgb01.astype(np.float64))
    if mask is None:
        mse = float(diff2.mean())
    else:
        m = mask.astype(bool)
        if not np.any(m):
            return float("nan")
        mse = float(diff2[m].mean())
    return 100.0 if mse <= 1e-12 else -10.0 * math.log10(mse)


def load_update_masks(coverage_mask_dir: Path, update_eval_names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    masks_root = coverage_mask_dir / "masks" if (coverage_mask_dir / "masks").is_dir() else coverage_mask_dir
    for name in update_eval_names:
        stem = Path(name).stem
        npz_p = masks_root / f"{stem}.npz"
        if npz_p.is_file():
            d = np.load(npz_p)
            shared = d["shared"].astype(bool)
            pure = d["new_pure"].astype(bool) if "new_pure" in d else d["pure"].astype(bool)
            weak = d["new_weak"].astype(bool) if "new_weak" in d else d["weak"].astype(bool)
            new_m = pure | weak
            out[name] = {
                "Valid_Union": shared | new_m,
                "Shared": shared,
                "New": new_m,
                "New_Pure": pure,
                "New_Weak": weak,
            }
        else:
            # Fallback empty masks if decoupled mask folder is omitted
            z = np.zeros((1, 1), dtype=bool)
            out[name] = {k: z for k in ("Valid_Union", "Shared", "New", "New_Pure", "New_Weak")}
    return out
