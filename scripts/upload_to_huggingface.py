#!/usr/bin/env python3
"""Direct, Resumable, Retry-Hardened, Low-Temp-Disk Uploader to Hugging Face Hub for:
  1. `CrabCity` 6-Scene Dataset (`RGB + COLMAP SfM + .ply LiDAR GT ONLY` = 17.31 GiB total;
     strictly excludes raw `.las` files and raw `depth_gt_lidar_sfm` caches!)
  2. `CrabCity-ContinualGS` 12 Pre-Trained Checkpoints (`Initial 100k` + `Continual Full 30k`).

Features:
  - Peak temporary disk usage < 2.4 GiB (packs `images_4` as an uncompressed `.tar` one scene at a time,
    uploads via LFS, and immediately deletes the temporary `.tar`; all `.ply` and `.pt` files stream
    directly from disk with 0 bytes of temporary copy).
  - File-level idempotency (`list_repo_files` check skips already-uploaded scenes/files on resume).
  - Automatic 5-attempt exponential-backoff retry for proxy resilience.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import socket
import tarfile
import tempfile
import time

# Disable Rust hf_xet HTTP/2 uploader before importing huggingface_hub:
# local HTTP/1.1 proxies (e.g. 127.0.0.1:7890) deadlock Xet HTTP/2 chunk streams,
# whereas standard HTTP/1.1 multipart S3 LFS works reliably.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def install_resilient_hf_http_and_parallel_s3(max_part_workers: int = 6) -> None:
    """1. Configure `huggingface_hub` HTTP sessions with `Connection: close` + `POST` retry so
          local Clash proxy idle timeouts (>60s during direct S3 upload) never break `/api/complete_multipart`.
       2. Parallelize S3 presigned multipart PUT chunks using streaming `SliceFileObj` (`max_part_workers` streams)
          so socket writes stream in 64 KB chunks without blocking `ssl.sendall`.
    """
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from huggingface_hub import configure_http_backend
    import huggingface_hub.lfs as hf_lfs

    def _factory() -> requests.Session:
        s = requests.Session()
        s.headers["Connection"] = "close"
        retry = Retry(
            total=8,
            connect=8,
            read=8,
            status=8,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=None,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        return s

    configure_http_backend(backend_factory=_factory)

    if hasattr(hf_lfs, "_upload_parts_iteratively"):
        def _parallel_upload_parts(operation, sorted_parts_urls: list[str], chunk_size: int) -> list[dict]:
            n_parts = len(sorted_parts_urls)
            total_size = os.path.getsize(operation.path_or_fileobj)
            headers_out: list[dict | None] = [None] * n_parts

            def _put_part(part_idx: int, part_url: str) -> dict:
                offset = part_idx * chunk_size
                read_limit = min(chunk_size, total_size - offset)
                for attempt in range(1, 6):
                    try:
                        with operation.as_file() as fileobj:
                            with hf_lfs.SliceFileObj(fileobj, seek_from=offset, read_limit=read_limit) as slice_obj:
                                resp = hf_lfs.get_session().put(part_url, data=slice_obj, timeout=(20, 600))
                                hf_lfs.hf_raise_for_status(resp)
                                etag = resp.headers.get("etag")
                                if not etag:
                                    raise RuntimeError(f"Missing ETag for part {part_idx + 1}")
                                return {"partNumber": part_idx + 1, "etag": etag}
                    except Exception:
                        if attempt == 5:
                            raise
                        time.sleep(3 * attempt)
                raise RuntimeError("unreachable")

            done = 0
            bytes_done = 0
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(max_part_workers, max(n_parts, 1))) as ex:
                fut_map = {ex.submit(_put_part, i, u): i for i, u in enumerate(sorted_parts_urls)}
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    headers_out[idx] = fut.result()
                    done += 1
                    part_sz = min(chunk_size, total_size - idx * chunk_size)
                    bytes_done += max(0, part_sz)
                    dt = max(time.perf_counter() - t0, 1e-3)
                    mib_done = bytes_done / (1024 * 1024)
                    mib_tot = total_size / (1024 * 1024)
                    speed = mib_done / dt
                    eta_s = max(0.0, (mib_tot - mib_done) / max(speed, 1e-3))
                    print(
                        f"    [S3-Multipart] {done:3d}/{n_parts} parts ({mib_done:6.1f}/{mib_tot:6.1f} MiB) | "
                        f"Speed: {speed:5.2f} MiB/s | Elapsed: {dt:5.1f}s | ETA: {eta_s:5.0f}s",
                        flush=True,
                    )
            return [h for h in headers_out if h is not None]

        hf_lfs._upload_parts_iteratively = _parallel_upload_parts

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


def auto_configure_proxy(proxy_arg: str | None, direct_s3: bool = True) -> str | None:
    if direct_s3:
        no_px = "127.0.0.1,localhost,.amazonaws.com,amazonaws.com,.cloudflarestorage.com,cloudflarestorage.com"
        os.environ["NO_PROXY"] = no_px
        os.environ["no_proxy"] = no_px
    if proxy_arg == "none":
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ.pop(k, None)
        return None
    if proxy_arg:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[k] = proxy_arg
        return proxy_arg
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    # Auto-detect local Clash/Mihomo HTTP proxy on 127.0.0.1:7890 if open
    try:
        with socket.create_connection(("127.0.0.1", 7890), timeout=0.5):
            px = "http://127.0.0.1:7890"
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = px
            return px
    except OSError:
        return None


def fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def with_retries(desc: str, fn, max_attempts: int = 5):
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            if attempt >= max_attempts:
                raise
            wait_s = min(60, 5 * (2 ** (attempt - 1)))
            print(f"  [WARN] {desc} failed (attempt {attempt}/{max_attempts}): {e} -> retrying in {wait_s}s ...", flush=True)
            time.sleep(wait_s)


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
    print("=" * 92, flush=True)
    print(f"[HuggingFace Upload Plan] target={target} | LiDAR GT = .ply ONLY (0 raw .las / 0 depth cache)", flush=True)
    print("=" * 92, flush=True)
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
            f"| Checkpoints (Init+30k)={fmt_gib(b_ck):>9s}",
            flush=True,
        )
    print("-" * 92, flush=True)
    print(f"  TOTAL (selected scenes) | Dataset={fmt_gib(tot_ds)} | Checkpoints={fmt_gib(tot_ckpt)}", flush=True)
    print("=" * 92, flush=True)
    if missing:
        raise FileNotFoundError("Missing required files:\n  " + "\n  ".join(missing))


def upload_dataset_scenes(api, plans: list[dict], repo_id: str, private: bool, temp_dir: Path, lidar_mode: str) -> None:
    from huggingface_hub import CommitOperationAdd

    with_retries(
        f"create_repo({repo_id})",
        lambda: api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True),
    )
    existing = set(with_retries(f"list_repo_files({repo_id})", lambda: api.list_repo_files(repo_id=repo_id, repo_type="dataset")))

    # Top-level README (with HF Dataset YAML frontmatter) & benchmark manifest
    ds_card = (
        "---\n"
        "license: mit\n"
        "task_categories:\n"
        "  - image-to-3d\n"
        "tags:\n"
        "  - 3d-gaussian-splatting\n"
        "  - continual-learning\n"
        "  - uav\n"
        "  - lidar\n"
        "  - remote-sensing\n"
        "---\n\n"
        + (REPO_ROOT / "docs/DATASET_AND_CHECKPOINTS.md").read_text(encoding="utf-8")
    )
    temp_dir.mkdir(parents=True, exist_ok=True)
    card_tmp = temp_dir / "HF_DATASET_README.md"
    card_tmp.write_text(ds_card, encoding="utf-8")
    try:
        top_ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_tmp)),
            CommitOperationAdd(
                path_in_repo="crabcity_benchmark_manifest.json",
                path_or_fileobj=str(REPO_ROOT / "configs/crabcity_benchmark_manifest.json"),
            ),
        ]
        with_retries(
            "upload dataset README & manifest",
            lambda: api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=top_ops,
                commit_message="Upload CrabCity dataset card and benchmark manifest",
            ),
        )
    finally:
        if card_tmp.exists():
            card_tmp.unlink()

    for idx, pl in enumerate(plans, 1):
        sc = pl["scene"]
        t_sc = time.perf_counter()
        ply_arc_name = f"{sc}_lidar_gt_035m_sfm.ply" if lidar_mode == "eval_035m" else f"{sc}_GT.ply"
        ply_repo_path = f"{sc}/lidar_gt/{ply_arc_name}"
        tar_repo_path = f"{sc}/dataset/{sc}_images_4.tar"

        print(f"\n[{idx}/{len(plans)}] [HF-Dataset] Scene `{sc}` -> `{repo_id}` ...", flush=True)

        # Batch 1: COLMAP aligned_source + manifests + decoupled masks + LiDAR crop JSONs + LiDAR .ply
        meta_ops: list[CommitOperationAdd] = []
        for f in sorted(pl["aligned_dir"].iterdir()):
            if f.is_file():
                rp = f"{sc}/dataset/aligned_source/sparse/0/{f.name}"
                if rp not in existing:
                    meta_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(f)))
        for f in sorted(pl["man_base"].iterdir()):
            if f.is_file():
                rp = f"{sc}/manifests/base_gauu_ratio01/{f.name}"
                if rp not in existing:
                    meta_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(f)))
        for f in sorted(pl["man_upd"].iterdir()):
            if f.is_file():
                rp = f"{sc}/manifests/update_gauu_ratio01_citygsmvs_100k_v2/{f.name}"
                if rp not in existing:
                    meta_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(f)))
        if pl["mask_dir"] is not None and pl["mask_dir"].is_dir():
            for f in sorted(pl["mask_dir"].iterdir()):
                if f.is_file():
                    rp = f"{sc}/coverage_masks/masks/{f.name}"
                    if rp not in existing:
                        meta_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(f)))
        if pl["full_crop_json"] is not None and pl["full_crop_json"].is_file():
            rp = f"{sc}/lidar_gt/full_scene_crop.json"
            if rp not in existing:
                meta_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(pl["full_crop_json"])))
        rp_roi = f"{sc}/lidar_gt/update_roi_crop.json"
        if rp_roi not in existing:
            meta_ops.append(CommitOperationAdd(path_in_repo=rp_roi, path_or_fileobj=str(pl["roi_crop_json"])))
        if ply_repo_path not in existing:
            meta_ops.append(CommitOperationAdd(path_in_repo=ply_repo_path, path_or_fileobj=str(pl["lidar_ply"])))

        if meta_ops:
            print(
                f"  -> Uploading SfM + manifests + masks + LiDAR GT `.ply` ({len(meta_ops)} files, "
                f"LiDAR={fmt_gib(dir_bytes(pl['lidar_ply']))}) ...",
                flush=True,
            )
            with_retries(
                f"{sc} metadata & LiDAR PLY commit",
                lambda: api.create_commit(
                    repo_id=repo_id,
                    repo_type="dataset",
                    operations=meta_ops,
                    commit_message=f"[{sc}] Upload COLMAP SfM, splits, masks, and metric LiDAR GT (.ply only)",
                    num_threads=1,
                ),
            )
        else:
            print(f"  -> [SKIP-EXISTS] `{sc}` SfM + manifests + LiDAR `.ply` already on Hub.", flush=True)

        # Batch 2: Temporary uncompressed tar of `images_4` (< 2.4 GiB peak temp disk)
        if tar_repo_path not in existing:
            temp_dir.mkdir(parents=True, exist_ok=True)
            tar_path = temp_dir / f"{sc}_images_4.tar"
            try:
                print(f"  -> Packing temporary `{tar_path.name}` ...", flush=True)
                with tarfile.open(tar_path, "w") as tf:
                    tf.add(pl["images_dir"], arcname="images_4", recursive=True)
                print(f"  -> Uploading `{tar_path.name}` ({fmt_gib(tar_path.stat().st_size)}) ...", flush=True)
                with_retries(
                    f"{sc} images_4.tar upload",
                    lambda: api.upload_file(
                        path_or_fileobj=str(tar_path),
                        path_in_repo=tar_repo_path,
                        repo_id=repo_id,
                        repo_type="dataset",
                        commit_message=f"[{sc}] Upload 4x UAV RGB imagery ({sc}_images_4.tar)",
                    ),
                )
            finally:
                if tar_path.exists():
                    tar_path.unlink()
        else:
            print(f"  -> [SKIP-EXISTS] `{tar_repo_path}` already on Hub.", flush=True)

        print(f"[HF-Dataset] Completed `{sc}` in {time.perf_counter() - t_sc:.1f}s!", flush=True)


def upload_checkpoint_scenes(api, plans: list[dict], repo_id: str, private: bool, temp_dir: Path) -> None:
    from huggingface_hub import CommitOperationAdd

    with_retries(
        f"create_repo({repo_id})",
        lambda: api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True),
    )
    existing = set(with_retries(f"list_repo_files({repo_id})", lambda: api.list_repo_files(repo_id=repo_id, repo_type="model")))

    model_card = (
        "---\n"
        "license: mit\n"
        "library_name: pytorch\n"
        "tags:\n"
        "  - 3d-gaussian-splatting\n"
        "  - continual-learning\n"
        "  - uav\n"
        "  - remote-sensing\n"
        "---\n\n"
        + (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    )
    temp_dir.mkdir(parents=True, exist_ok=True)
    card_tmp = temp_dir / "HF_MODEL_README.md"
    card_tmp.write_text(model_card, encoding="utf-8")
    try:
        top_ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_tmp)),
            CommitOperationAdd(
                path_in_repo="crabcity_benchmark_manifest.json",
                path_or_fileobj=str(REPO_ROOT / "configs/crabcity_benchmark_manifest.json"),
            ),
        ]
        with_retries(
            "upload model card & manifest",
            lambda: api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=top_ops,
                commit_message="Upload CrabCity-ContinualGS model card and benchmark manifest",
            ),
        )
    finally:
        if card_tmp.exists():
            card_tmp.unlink()

    for idx, pl in enumerate(plans, 1):
        sc = pl["scene"]
        t_sc = time.perf_counter()
        print(f"\n[{idx}/{len(plans)}] [HF-Checkpoints] Scene `{sc}` -> `{repo_id}` (0 temp disk) ...", flush=True)

        # 1. Initial 100k checkpoint commit
        init_ops = []
        for pt in sorted(pl["init_ckpt_dir"].iterdir()):
            if pt.is_file():
                rp = f"{sc}/initial_100k/iteration_99997/{pt.name}"
                if rp not in existing:
                    init_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(pt)))
        if init_ops:
            print(f"  -> Uploading `{sc}` Initial (100k) ({len(init_ops)} files, {fmt_gib(dir_bytes(pl['init_ckpt_dir']))}) ...", flush=True)
            with_retries(
                f"{sc} initial_100k commit",
                lambda: api.create_commit(
                    repo_id=repo_id,
                    repo_type="model",
                    operations=init_ops,
                    commit_message=f"[{sc}] Upload Initial (100k) base 3DGS checkpoint",
                    num_threads=1,
                ),
            )
        else:
            print(f"  -> [SKIP-EXISTS] `{sc}` Initial (100k) already on Hub.", flush=True)

        # 2. Continual Full 30k checkpoint + Chrono-Solar pyramid commit
        upd_ops = []
        for pt in sorted(pl["row4_ckpt_dir"].iterdir()):
            if pt.is_file():
                rp = f"{sc}/continual_30k/saved_tensors_pre_mutation/iteration_29997/{pt.name}"
                if rp not in existing:
                    upd_ops.append(CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(pt)))
        rp_pyr = f"{sc}/continual_30k/chrono_solar_pyramid.pt"
        if rp_pyr not in existing:
            upd_ops.append(CommitOperationAdd(path_in_repo=rp_pyr, path_or_fileobj=str(pl["row4_pyr"])))
        if pl["row4_stats"].is_file():
            rp_st = f"{sc}/continual_30k/chrono_mm_stats.json"
            if rp_st not in existing:
                upd_ops.append(CommitOperationAdd(path_in_repo=rp_st, path_or_fileobj=str(pl["row4_stats"])))

        if upd_ops:
            tot_u = dir_bytes(pl["row4_ckpt_dir"]) + dir_bytes(pl["row4_pyr"])
            print(f"  -> Uploading `{sc}` Continual Full (30k) + Chrono-Solar ({len(upd_ops)} files, {fmt_gib(tot_u)}) ...", flush=True)
            with_retries(
                f"{sc} continual_30k commit",
                lambda: api.create_commit(
                    repo_id=repo_id,
                    repo_type="model",
                    operations=upd_ops,
                    commit_message=f"[{sc}] Upload Continual Full (30k) 3DGS checkpoint & Chrono-Solar pyramid",
                    num_threads=1,
                ),
            )
        else:
            print(f"  -> [SKIP-EXISTS] `{sc}` Continual Full (30k) already on Hub.", flush=True)

        print(f"[HF-Checkpoints] Completed `{sc}` in {time.perf_counter() - t_sc:.1f}s!", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("all", "dataset", "checkpoints"), default="all")
    p.add_argument("--local-ssd-root", type=Path, default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")))
    p.add_argument("--masks-root", type=Path, default=None, help="Optional decoupled coverage masks root")
    p.add_argument("--hf-dataset-repo", default="yangyan0210/CrabCity-ContinualGS")
    p.add_argument("--hf-models-repo", default="yangyan0210/CrabCity-ContinualGS-Checkpoints")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face Write Token (or cached login)")
    p.add_argument("--proxy", default=None, help="Optional HTTP proxy URL (auto-detects http://127.0.0.1:7890 if open)")
    p.add_argument(
        "--lidar-ply-mode",
        choices=("eval_035m", "full_merged"),
        default="eval_035m",
        help="`eval_035m` uploads pre-aligned 0.35m .ply (4.69 GiB total); `full_merged` uploads dense merged .ply",
    )
    p.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    p.add_argument("--temp-dir", type=Path, default=Path(tempfile.gettempdir()) / "crabcity_hf_upload")
    p.add_argument("--log-file", type=Path, default=None, help="Optional file path to mirror stdout progress logs")
    p.add_argument("--private", action="store_true", help="Create private HF repos instead of public")
    p.add_argument("--dry-run", action="store_true", help="Verify all local files and print exact upload sizes without network access")
    args = p.parse_args()

    if args.log_file is not None:
        import sys
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        _lf = args.log_file.open("a", encoding="utf-8", buffering=1)
        class _Tee:
            def __init__(self, a, b):
                self.a, self.b = a, b
            def write(self, s):
                self.a.write(s)
                self.b.write(s)
                return len(s)
            def flush(self):
                self.a.flush()
                self.b.flush()
        sys.stdout = _Tee(sys.stdout, _lf)
        sys.stderr = _Tee(sys.stderr, _lf)

    plans = [collect_scene_plan(args.local_ssd_root, args.masks_root, sc, args.lidar_ply_mode) for sc in args.scenes]
    audit_plans(plans, args.target)

    if args.dry_run:
        print("[DRY-RUN OK] All files verified.", flush=True)
        return 0

    px = auto_configure_proxy(args.proxy)
    print(f"[Network] Proxy={px}, NO_PROXY={os.environ.get('NO_PROXY')}", flush=True)
    install_resilient_hf_http_and_parallel_s3(max_part_workers=6)

    from huggingface_hub import HfApi
    api = HfApi(token=args.token)
    who = with_retries("whoami", lambda: api.whoami())
    print(f"[Authenticated] Logged into Hugging Face Hub as: {who.get('name')}", flush=True)

    if args.target in ("all", "dataset"):
        upload_dataset_scenes(api, plans, args.hf_dataset_repo, args.private, args.temp_dir, args.lidar_ply_mode)
    if args.target in ("all", "checkpoints"):
        upload_checkpoint_scenes(api, plans, args.hf_models_repo, args.private, args.temp_dir)

    print("\n[ALL UPLOADS COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
