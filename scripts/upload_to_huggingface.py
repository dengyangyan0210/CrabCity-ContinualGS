#!/usr/bin/env python3
"""Direct, Resumable, Low-Temp-Disk Uploader to Hugging Face Hub for:
  1. `CrabCity` 6-Scene Dataset (`RGB + COLMAP SfM + .ply LiDAR GT ONLY` = 17.30 GiB total;
     strictly excludes raw `.las` files and raw `depth_gt_lidar_sfm` caches!)
  2. `CrabCity-ContinualGS` 12 Pre-Trained Checkpoints (`Initial 100k` + `Continual Full 30k`).

Peak temporary disk usage: < 2.5 GiB (packs `images_4` as an uncompressed `.tar` one scene at a time,
uploads via Hugging Face LFS, and deletes the temporary `.tar` immediately; all `.ply` and `.pt`
files stream directly from disk with 0 bytes of temporary copy).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tarfile
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]

SCENES = ["Gymnasium", "OfficeBuilding", "Residentialbuilding", "campus", "park", "forest"]

LOCAL_CKPT_SLUGS = {
    "Gymnasium": ("citygs_mvs_gymnasium_100k_scratch_v2", "combine_row4_fisher_nsp_l080_stitch_b_chrono"),
    "OfficeBuilding": ("citygs_mvs_officebuilding_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "Residentialbuilding": ("citygs_mvs_residentialbuilding_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "campus": ("citygs_mvs_campus_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "park": ("citygs_mvs_park_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
    "forest": ("citygs_mvs_forest_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono"),
}


def fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def resolve_lidar_ply(scene_dir: Path, scene: str, mode: str) -> tuple[Path, Path | None]:
    if mode == "eval_035m":
        gt_dir = scene_dir / "generated/citygs_mvs_citygsv2/gt035_sfm"
        return gt_dir / "gt_ds.ply", gt_dir / "crop.json"
    return scene_dir / f"{scene}_GT.ply", scene_dir / "generated/citygs_mvs_citygsv2/gt035_sfm/crop.json"


def collect_scene_plan(local_ssd_root: Path, workspace_masks_root: Path | None, scene: str, lidar_mode: str) -> dict:
    sdir = local_ssd_root / scene
    init_slug, row4_slug = LOCAL_CKPT_SLUGS[scene]

    aligned_dir = sdir / "dataset/aligned_source/sparse/0"
    images_dir = sdir / "dataset/images_4"
    man_base = sdir / "manifests/base_gauu_ratio01"
    man_upd = sdir / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    lidar_ply, full_crop_json = resolve_lidar_ply(sdir, scene, lidar_mode)
    roi_crop_json = REPO_ROOT / f"configs/update_roi_crops/{scene}_update_roi_crop.json"

    mask_dir = None
    if workspace_masks_root is not None:
        cand = workspace_masks_root / f"{scene}_tol0p1_min3_base_shared/masks"
        if cand.is_dir():
            mask_dir = cand

    init_ckpt_dir = sdir / "outputs" / init_slug / "saved_tensors_pre_mutation/iteration_99997"
    row4_dir = sdir / "outputs/runs_30000_combine" / row4_slug
    row4_ckpt_dir = row4_dir / "saved_tensors_pre_mutation/iteration_29997"
    row4_pyr = row4_dir / "chrono_solar_pyramid.pt"
    row4_stats = row4_dir / "chrono_mm_stats.json"

    return {
        "scene": scene,
        "aligned_dir": aligned_dir,
        "images_dir": images_dir,
        "man_base": man_base,
        "man_upd": man_upd,
        "lidar_ply": lidar_ply,
        "full_crop_json": full_crop_json,
        "roi_crop_json": roi_crop_json,
        "mask_dir": mask_dir,
        "init_ckpt_dir": init_ckpt_dir,
        "row4_ckpt_dir": row4_ckpt_dir,
        "row4_pyr": row4_pyr,
        "row4_stats": row4_stats,
    }


def audit_plans(plans: list[dict], target: str) -> None:
    tot_ds = 0
    tot_ckpt = 0
    missing = []
    print("=" * 92)
    print(f"[HuggingFace Upload Plan] target={target} | LiDAR GT = .ply ONLY (0 raw .las / 0 depth cache)")
    print("=" * 92)
    for pl in plans:
        sc = pl["scene"]
        b_ds = (
            dir_bytes(pl["aligned_dir"])
            + dir_bytes(pl["images_dir"])
            + dir_bytes(pl["lidar_ply"])
            + dir_bytes(pl["man_base"])
            + dir_bytes(pl["man_upd"])
            + (dir_bytes(pl["mask_dir"]) if pl["mask_dir"] else 0)
        )
        b_ck = (
            dir_bytes(pl["init_ckpt_dir"])
            + dir_bytes(pl["row4_ckpt_dir"])
            + dir_bytes(pl["row4_pyr"])
            + dir_bytes(pl["row4_stats"])
        )
        tot_ds += b_ds
        tot_ckpt += b_ck

        if target in ("all", "dataset"):
            for k in ("aligned_dir", "images_dir", "man_base", "man_upd", "lidar_ply", "roi_crop_json"):
                if not pl[k].exists():
                    missing.append(f"{sc}:{k} -> {pl[k]}")
        if target in ("all", "checkpoints"):
            for k in ("init_ckpt_dir", "row4_ckpt_dir", "row4_pyr"):
                if not pl[k].exists():
                    missing.append(f"{sc}:{k} -> {pl[k]}")

        print(
            f"  {sc:19s} | Dataset={fmt_gib(b_ds):>9s} (LiDAR .ply={fmt_gib(dir_bytes(pl['lidar_ply'])):>8s}) "
            f"| Checkpoints (Init+30k)={fmt_gib(b_ck):>9s}"
        )
    print("-" * 92)
    print(f"  TOTAL (selected scenes) | Dataset={fmt_gib(tot_ds)} | Checkpoints={fmt_gib(tot_ckpt)}")
    print("=" * 92)
    if missing:
        raise FileNotFoundError("Missing required files:\n  " + "\n  ".join(missing))


def upload_dataset_scenes(api, plans: list[dict], repo_id: str, private: bool, temp_dir: Path, lidar_mode: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    # Upload top-level manifest & docs
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "configs/crabcity_benchmark_manifest.json"),
        path_in_repo="crabcity_benchmark_manifest.json",
        repo_id=repo_id,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "docs/DATASET_AND_CHECKPOINTS.md"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )

    for pl in plans:
        sc = pl["scene"]
        print(f"\n[HF-Dataset] Uploading scene `{sc}` to `{repo_id}` ...")

        # 1. COLMAP aligned_source/sparse/0
        api.upload_folder(
            folder_path=str(pl["aligned_dir"]),
            path_in_repo=f"{sc}/dataset/aligned_source/sparse/0",
            repo_id=repo_id,
            repo_type="dataset",
        )

        # 2. Manifests
        api.upload_folder(
            folder_path=str(pl["man_base"]),
            path_in_repo=f"{sc}/manifests/base_gauu_ratio01",
            repo_id=repo_id,
            repo_type="dataset",
        )
        api.upload_folder(
            folder_path=str(pl["man_upd"]),
            path_in_repo=f"{sc}/manifests/update_gauu_ratio01_citygsmvs_100k_v2",
            repo_id=repo_id,
            repo_type="dataset",
        )

        # 3. Decoupled Shared/Pure evaluation masks (if present)
        if pl["mask_dir"] is not None and pl["mask_dir"].is_dir():
            api.upload_folder(
                folder_path=str(pl["mask_dir"]),
                path_in_repo=f"{sc}/coverage_masks/masks",
                repo_id=repo_id,
                repo_type="dataset",
            )

        # 4. LiDAR GT (.ply ONLY + crop polygons — zero raw .las / zero depth_gt_lidar_sfm!)
        ply_arc_name = f"{sc}_lidar_gt_035m_sfm.ply" if lidar_mode == "eval_035m" else f"{sc}_GT.ply"
        print(f"  -> Streaming LiDAR GT PLY `{pl['lidar_ply'].name}` ({fmt_gib(dir_bytes(pl['lidar_ply']))}) ...")
        api.upload_file(
            path_or_fileobj=str(pl["lidar_ply"]),
            path_in_repo=f"{sc}/lidar_gt/{ply_arc_name}",
            repo_id=repo_id,
            repo_type="dataset",
        )
        if pl["full_crop_json"] is not None and pl["full_crop_json"].is_file():
            api.upload_file(
                path_or_fileobj=str(pl["full_crop_json"]),
                path_in_repo=f"{sc}/lidar_gt/full_scene_crop.json",
                repo_id=repo_id,
                repo_type="dataset",
            )
        api.upload_file(
            path_or_fileobj=str(pl["roi_crop_json"]),
            path_in_repo=f"{sc}/lidar_gt/update_roi_crop.json",
            repo_id=repo_id,
            repo_type="dataset",
        )

        # 5. Pack `images_4` as a single uncompressed `.tar` in `temp_dir` (avoids 10k-file commit rate limit),
        #    upload via LFS, and immediately unlink!
        temp_dir.mkdir(parents=True, exist_ok=True)
        tar_path = temp_dir / f"{sc}_images_4.tar"
        try:
            print(f"  -> Packing temporary `{tar_path.name}` (uncompressed tar of JPEGs) ...")
            with tarfile.open(tar_path, "w") as tf:
                tf.add(pl["images_dir"], arcname="images_4", recursive=True)
            print(f"  -> Uploading `{tar_path.name}` ({fmt_gib(tar_path.stat().st_size)}) ...")
            api.upload_file(
                path_or_fileobj=str(tar_path),
                path_in_repo=f"{sc}/dataset/{sc}_images_4.tar",
                repo_id=repo_id,
                repo_type="dataset",
            )
        finally:
            if tar_path.exists():
                tar_path.unlink()
        print(f"[HF-Dataset] Completed `{sc}`!")


def upload_checkpoint_scenes(api, plans: list[dict], repo_id: str, private: bool) -> None:
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "configs/crabcity_benchmark_manifest.json"),
        path_in_repo="crabcity_benchmark_manifest.json",
        repo_id=repo_id,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "README.md"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )

    for pl in plans:
        sc = pl["scene"]
        print(f"\n[HF-Checkpoints] Streaming `{sc}` Initial (100k) & Continual Full (30k) (0 temp disk) ...")

        # 1. Initial 100k checkpoint tensors
        for pt in sorted(pl["init_ckpt_dir"].iterdir()):
            if pt.is_file():
                print(f"  -> {sc}/initial_100k/iteration_99997/{pt.name} ({fmt_gib(pt.stat().st_size)})")
                api.upload_file(
                    path_or_fileobj=str(pt),
                    path_in_repo=f"{sc}/initial_100k/iteration_99997/{pt.name}",
                    repo_id=repo_id,
                    repo_type="model",
                )

        # 2. Continual Full 30k checkpoint tensors + Chrono-Solar pyramid
        for pt in sorted(pl["row4_ckpt_dir"].iterdir()):
            if pt.is_file():
                print(f"  -> {sc}/continual_30k/saved_tensors_pre_mutation/iteration_29997/{pt.name} ({fmt_gib(pt.stat().st_size)})")
                api.upload_file(
                    path_or_fileobj=str(pt),
                    path_in_repo=f"{sc}/continual_30k/saved_tensors_pre_mutation/iteration_29997/{pt.name}",
                    repo_id=repo_id,
                    repo_type="model",
                )

        api.upload_file(
            path_or_fileobj=str(pl["row4_pyr"]),
            path_in_repo=f"{sc}/continual_30k/chrono_solar_pyramid.pt",
            repo_id=repo_id,
            repo_type="model",
        )
        if pl["row4_stats"].is_file():
            api.upload_file(
                path_or_fileobj=str(pl["row4_stats"]),
                path_in_repo=f"{sc}/continual_30k/chrono_mm_stats.json",
                repo_id=repo_id,
                repo_type="model",
            )
        print(f"[HF-Checkpoints] Completed `{sc}`!")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("all", "dataset", "checkpoints"), default="all")
    p.add_argument("--local-ssd-root", type=Path, default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")))
    p.add_argument("--masks-root", type=Path, default=None, help="Optional decoupled coverage masks root")
    p.add_argument("--hf-dataset-repo", default="dengyangyan0210/CrabCity-ContinualGS")
    p.add_argument("--hf-models-repo", default="dengyangyan0210/CrabCity-ContinualGS-Checkpoints")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face Write Token (or run `huggingface-cli login`)")
    p.add_argument(
        "--lidar-ply-mode",
        choices=("eval_035m", "full_merged"),
        default="eval_035m",
        help="`eval_035m` uploads pre-aligned 0.35m .ply (4.69 GiB total); `full_merged` uploads dense merged .ply",
    )
    p.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    p.add_argument("--temp-dir", type=Path, default=Path(tempfile.gettempdir()) / "crabcity_hf_upload")
    p.add_argument("--private", action="store_true", help="Create private HF repos instead of public")
    p.add_argument("--dry-run", action="store_true", help="Verify all local files and print exact upload sizes without network access")
    args = p.parse_args()

    plans = [collect_scene_plan(args.local_ssd_root, args.masks_root, sc, args.lidar_ply_mode) for sc in args.scenes]
    audit_plans(plans, args.target)

    if args.dry_run:
        print("[DRY-RUN OK] All files verified. Remove `--dry-run` after `huggingface-cli login` to start uploading.")
        return 0

    from huggingface_hub import HfApi
    api = HfApi(token=args.token)
    who = api.whoami()
    print(f"[Authenticated] Logged into Hugging Face Hub as: {who.get('name')}")

    if args.target in ("all", "dataset"):
        upload_dataset_scenes(api, plans, args.hf_dataset_repo, args.private, args.temp_dir, args.lidar_ply_mode)
    if args.target in ("all", "checkpoints"):
        upload_checkpoint_scenes(api, plans, args.hf_models_repo, args.private)

    print("\n[ALL UPLOADS COMPLETE]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
