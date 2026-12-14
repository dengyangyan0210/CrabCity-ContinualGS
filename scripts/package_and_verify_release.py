#!/usr/bin/env python3
"""Dataset & Checkpoint Inspector, Archive Packager, and Integrity Verifier
for the 6-scene `CrabCity` continual 3DGS benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "configs/crabcity_benchmark_manifest.json"

LOCAL_SLUG_MAP = {
    "Gymnasium": ("citygs_mvs_gymnasium_100k_scratch_v2", "combine_row4_fisher_nsp_l080_stitch_b_chrono"),
    "OfficeBuilding": ("citygs_mvs_officebuilding_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "Residentialbuilding": ("citygs_mvs_residentialbuilding_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "campus": ("citygs_mvs_campus_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "park": ("citygs_mvs_park_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "forest": ("citygs_mvs_forest_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_tensor_dir(ckpt_dir: Path) -> tuple[bool, str]:
    if not ckpt_dir.is_dir():
        return False, f"missing directory: {ckpt_dir}"
    files = {p.name for p in ckpt_dir.iterdir()}
    required_any = {"xyz.pt", "means.pt"}
    if not (files & required_any) and not any(fn.endswith(".pt") for fn in files):
        return False, f"no .pt tensors in {ckpt_dir}"
    return True, f"OK ({len(files)} files)"


def run_verify(dataset_root: Path, checkpoint_root: Path, scenes: list[str]) -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in manifest["scenes"]}
    failures = 0
    for sc in scenes:
        spec = by_name[sc]
        sdir = dataset_root / sc
        aligned = sdir / "dataset/aligned_source/sparse/0"
        imgs = sdir / "dataset/images_4"
        n_imgs = len(list(imgs.glob("*"))) if imgs.is_dir() else 0
        expected_imgs = int(spec["splits"]["total_images"])
        ok_ds = aligned.is_dir() and n_imgs == expected_imgs
        print(f"[{sc}] Dataset: aligned={aligned.is_dir()}, images={n_imgs}/{expected_imgs} -> {'OK' if ok_ds else 'MISSING'}")
        if not ok_ds:
            failures += 1

        init_dir = checkpoint_root / sc / "initial_100k/iteration_99997"
        upd_dir = checkpoint_root / sc / "continual_30k/saved_tensors_pre_mutation/iteration_29997"
        pyr = checkpoint_root / sc / "continual_30k/chrono_solar_pyramid.pt"
        ok_i, msg_i = check_tensor_dir(init_dir)
        ok_u, msg_u = check_tensor_dir(upd_dir)
        print(f"[{sc}] Initial 100k: {msg_i} | Continual 30k: {msg_u}, chrono_pyramid={pyr.is_file()}")
        if not (ok_i and ok_u and pyr.is_file()):
            failures += 1
    return 0 if failures == 0 else 1


def run_inspect(local_ssd_root: Path, scenes: list[str]) -> int:
    failures = 0
    for sc in scenes:
        init_slug, row4_slug = LOCAL_SLUG_MAP[sc]
        sdir = local_ssd_root / sc
        init_dir = sdir / "outputs" / init_slug / "saved_tensors_pre_mutation/iteration_99997"
        row4_dir = sdir / "outputs/runs_30000_combine" / row4_slug
        ok_i, msg_i = check_tensor_dir(init_dir)
        ok_u, msg_u = check_tensor_dir(row4_dir / "saved_tensors_pre_mutation/iteration_29997")
        pyr = row4_dir / "chrono_solar_pyramid.pt"
        ds_ok = (sdir / "dataset/aligned_source").is_dir() and (sdir / "dataset/images_4").is_dir()
        print(f"[{sc:19s}] dataset={ds_ok} | init_100k={msg_i} | row4_30k={msg_u} | pyramid={pyr.is_file()}")
        if not (ds_ok and ok_i and ok_u and pyr.is_file()):
            failures += 1
    return 0 if failures == 0 else 1


def make_tar(out_tar: Path, arc_items: list[tuple[Path, str]]) -> str:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz", compresslevel=3) as tf:
        for src, arcname in arc_items:
            if src.exists():
                tf.add(src, arcname=arcname, recursive=True)
    return sha256_file(out_tar)


def run_package(local_ssd_root: Path, out_dir: Path, scenes: list[str]) -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in manifest["scenes"]}
    checksums: list[str] = []

    for sc in scenes:
        spec = by_name[sc]
        init_slug, row4_slug = LOCAL_SLUG_MAP[sc]
        sdir = local_ssd_root / sc
        arcs = spec["archive_names"]

        # 1. RGB + SfM + Manifests archive
        t_rgb = out_dir / "dataset" / sc / f"{sc}_rgb_sfm.tar.gz"
        print(f"[PACKAGE] {t_rgb} ...")
        h1 = make_tar(
            t_rgb,
            [
                (sdir / "dataset/aligned_source", f"{sc}/dataset/aligned_source"),
                (sdir / "dataset/images_4", f"{sc}/dataset/images_4"),
                (sdir / "manifests/base_gauu_ratio01", f"{sc}/manifests/base_gauu_ratio01"),
                (sdir / "manifests/update_gauu_ratio01_citygsmvs_100k_v2", f"{sc}/manifests/update_gauu_ratio01_citygsmvs_100k_v2"),
            ],
        )
        checksums.append(f"{h1}  dataset/{sc}/{t_rgb.name}")

        # 2. LiDAR GT (.ply ONLY — excludes raw .las & depth_gt_lidar_sfm caches)
        gt035_dir = sdir / "generated/citygs_mvs_citygsv2/gt035_sfm"
        t_lidar = out_dir / "dataset" / sc / f"{sc}_lidar_gt_ply.tar.gz"
        print(f"[PACKAGE] {t_lidar} ...")
        h2 = make_tar(
            t_lidar,
            [
                (gt035_dir / "gt_ds.ply", f"{sc}/lidar_gt/{sc}_lidar_gt_035m_sfm.ply"),
                (gt035_dir / "crop.json", f"{sc}/lidar_gt/full_scene_crop.json"),
                (REPO_ROOT / f"configs/update_roi_crops/{sc}_update_roi_crop.json", f"{sc}/lidar_gt/update_roi_crop.json"),
            ],
        )
        checksums.append(f"{h2}  dataset/{sc}/{t_lidar.name}")

        # 3. Initial 100k checkpoint
        init_dir = sdir / "outputs" / init_slug / "saved_tensors_pre_mutation/iteration_99997"
        t_init = out_dir / "checkpoints" / sc / f"{sc}_initial_100k.tar.gz"
        print(f"[PACKAGE] {t_init} ...")
        h3 = make_tar(t_init, [(init_dir, f"{sc}/initial_100k/iteration_99997")])
        checksums.append(f"{h3}  checkpoints/{sc}/{t_init.name}")

        # 4. Continual 30k checkpoint + Chrono-Solar pyramid
        row4_dir = sdir / "outputs/runs_30000_combine" / row4_slug
        t_upd = out_dir / "checkpoints" / sc / f"{sc}_continual_30k.tar.gz"
        print(f"[PACKAGE] {t_upd} ...")
        h4 = make_tar(
            t_upd,
            [
                (row4_dir / "saved_tensors_pre_mutation/iteration_29997", f"{sc}/continual_30k/saved_tensors_pre_mutation/iteration_29997"),
                (row4_dir / "chrono_solar_pyramid.pt", f"{sc}/continual_30k/chrono_solar_pyramid.pt"),
                (row4_dir / "chrono_mm_stats.json", f"{sc}/continual_30k/chrono_mm_stats.json"),
            ],
        )
        checksums.append(f"{h4}  checkpoints/{sc}/{t_upd.name}")

    sum_file = out_dir / "SHA256SUMS.txt"
    sum_file.write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {sum_file}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("inspect", "verify", "package"), default="verify")
    p.add_argument("--dataset-root", type=Path, default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")))
    p.add_argument("--checkpoint-root", type=Path, default=Path(os.environ.get("CHECKPOINT_ROOT", "./checkpoints")))
    p.add_argument("--local-ssd-root", type=Path, default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")))
    p.add_argument("--out-dir", type=Path, default=Path("./release_upload_staging"))
    p.add_argument(
        "--scenes",
        nargs="+",
        default=["Gymnasium", "OfficeBuilding", "Residentialbuilding", "campus", "park", "forest"],
    )
    args = p.parse_args()
    if args.mode == "verify":
        return run_verify(args.dataset_root, args.checkpoint_root, args.scenes)
    if args.mode == "inspect":
        return run_inspect(args.local_ssd_root, args.scenes)
    return run_package(args.local_ssd_root, args.out_dir, args.scenes)


if __name__ == "__main__":
    raise SystemExit(main())
