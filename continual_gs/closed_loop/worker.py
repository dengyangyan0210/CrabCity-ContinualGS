#!/usr/bin/env python3
"""Single-arm closed-loop incremental training worker on `CityGS-MVS + CLM-GS`.

Supports 4 strictly controlled arms under the exact same `25%base` sampling plan,
optimizer, learning-rate schedule, and CityGS-MVS supervision:
  - `baseline_gdags_las`: Unseeded Initial (100k_v2) + GDAGS + LAS Delete-Parent
  - `seed_gdags_las`: Stage 1/2 Deficit-Seeded + GDAGS + LAS Delete-Parent
  - `ours_full_sym`: Stage 1/2 Deficit-Seeded + Stage 3 Ours-Sym Protected Excess Grow
  - `ours_full_asym`: Stage 1/2 Deficit-Seeded + Stage 3 Ours-Asym Protected Excess Grow
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for p in (
    ROOT,
    ROOT / "preprocess/lidar_GT",
    ROOT / "training/clm_gs",
    ROOT / "training/ablations",
    ROOT / "training/rerun_citygsmvs_100k_v2",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from continual_gs.utils.base_sampling_tools import make_plan
from continual_gs.utils.cpu_isolation_guard import main as check_cpu_isolation
from continual_gs.utils.data_tools import read_names, sha256
from continual_gs.utils.lidar_sfm import read_views
from run_citygsmvs_update_worker import (
    citygsmvs_gdags_hooks,
    compact_save_and_lncc_tracker,
    make_sampler_class,
    write_json,
)
from continual_gs.plasticity.excess_grow import GrowConfig
from continual_gs.plasticity.fisher_plasticity_net import FisherNSPConfig
from continual_gs.plasticity.plasticity_net import NSPConfig
from continual_gs.closed_loop.fisher_nsp_grow_hooks import fisher_nsp_grow_hooks
from continual_gs.closed_loop.grow_hooks import (
    excess_grow_hooks,
    modulated_mono_depth_hook,
    precompute_update_modulated_inv_depths,
    prepare_seed_tensors_from_ply,
    seed_injection_only_hook,
)
from continual_gs.closed_loop.chrono_solar_hooks import (
    compute_strict_chrono_quota_split,
    make_phase1_chrono_plan,
    phase1_live_chrono_hooks,
    run_phase2_chrono_mm_consolidation,
)
from continual_gs.closed_loop.fast_cpu_adam_ext import install_fast_cpu_adam
from continual_gs.closed_loop.fast_train_hooks import fast_lossless_train_hooks
from continual_gs.closed_loop.nsp_grow_hooks import nsp_grow_hooks
from continual_gs.stitching.covis_stitch import (
    StitchConfig,
    build_covis_lncc_table,
    covis_lncc_hook,
    load_training_colmap_tracks,
    make_covis_replay_plan,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        choices=(
            "baseline_gdags_las",
            "seed_gdags_las",
            "ablation_30k_seed_only",
            "ours_full_sym",
            "ours_full_asym",
            "ours_full_30k_v2",
            "ours_full_30k_v3",
            "ours_full_30k_v3_growv2",
            "ours_full_30k_v3_growv3",
            "ours_full_30k_v4_stitch",
            "ours_full_30k_v4_1_stitch",
            "ours_full_30k_v4_1_growv2",
            "ours_full_30k_v4_1_growv3",
            "ours_full_30k_v4_1_base50",
            "ours_full_30k_v4_1_combine",
            "ours_nsp_v1",
            "ours_nsp_v1_stitch",
            "ours_nsp_v2",
            "ours_nsp_v2_stitch",
            "ours_nsp_v2_stitch_b",
            "ours_nsp_v2_stitch_b_chrono",
            "ours_fisher_nsp",
            "ours_fisher_nsp_stitch_b",
        ),
        required=True,
    )
    p.add_argument(
        "--package",
        type=Path,
        default=Path("./data/CrabCity/Gymnasium"),
    )
    p.add_argument(
        "--citygs-mvs-root",
        type=Path,
        default=Path("./third_party/clm_gs"),
    )
    p.add_argument(
        "--base-tensors",
        type=Path,
        default=Path(
            "./data/CrabCity/Gymnasium/"
            "outputs/citygs_mvs_gymnasium_100k_scratch_v2/saved_tensors_pre_mutation/iteration_99997"
        ),
    )
    p.add_argument(
        "--seed-ply",
        type=Path,
        default=Path("outputs/seeds/5_ours_300000.ply"),
    )
    p.add_argument(
        "--grow-profile",
        type=Path,
        default=Path("outputs/cache/initial_grow_profile.pt"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--base-percent", type=float, default=25.0)
    p.add_argument("--iterations", type=int, default=4000)
    p.add_argument("--lr-max-steps", type=int, default=30000)
    p.add_argument("--prealloc-capacity", type=int, default=65_000_000)
    p.add_argument("--densify-from", type=int, default=200)
    p.add_argument("--densify-until", type=int, default=1800)
    p.add_argument("--densify-interval", type=int, default=100)
    p.add_argument("--sv-start", type=int, default=1800)
    p.add_argument("--dpt-start", type=int, default=200)
    p.add_argument("--dpt-end", type=int, default=9000)
    p.add_argument("--mono-stop", type=int, default=24000)
    p.add_argument("--mv-start", type=int, default=6000)
    p.add_argument("--seed-opacity", type=float, default=0.55)
    p.add_argument("--mono-mult", type=float, default=100.0)
    p.add_argument("--nsp-lambda-stab", type=float, default=1.0)
    p.add_argument("--nsp-tau-ent", type=float, default=0.20)
    p.add_argument("--nsp-gamma-geo-min", type=float, default=0.35)
    p.add_argument("--fisher-lambda-stab", type=float, default=1.05)
    p.add_argument("--fisher-gamma-cov-max", type=float, default=1.00)
    p.add_argument("--fisher-eta-topo-max", type=float, default=1.00)
    # Route A + Route B lossless acceleration controls (enabled by default; set --fast-mode 0 for unaccelerated baseline)
    p.add_argument("--fast-mode", type=int, choices=(0, 1), default=1)
    p.add_argument("--fast-cpu-adam", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--cpu-adam-overlap", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--decouple-neighbor-filter", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--unchunk-geometry", type=int, choices=(-1, 0, 1), default=-1)
    # Route C statistical-equivalent / near-lossless controls (default ON: K=1 validated at +0.004 dB, 4.08x 30k speedup)
    p.add_argument("--route-c", type=int, choices=(0, 1), default=1)
    p.add_argument("--sh-rest-interval", type=int, default=1)
    p.add_argument("--gpu-lncc", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--radius-clip", type=float, default=0.0)
    # Route-1 algorithmic breakthrough controls (0=off, 1=M1+M2 shield+rad, 2=+M3 stereo-topo+normal-grad, 3=+M4 floater-clean)
    p.add_argument("--route1-mode", type=int, choices=(0, 1, 2, 3), default=0)
    p.add_argument("--aux-views-per-batch", type=int, default=-1)
    p.add_argument("--enable-normal-grad", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--chrono-solar", type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument("--combine-mode", type=int, choices=(0, 1), default=0)
    p.add_argument("--allow-process-affinity-fallback", type=int, choices=(0, 1), default=0)
    p.add_argument("--max-gpu-sh-gaussians", type=int, default=32_500_000)
    p.add_argument("--cpu-threads", type=int, default=-1)
    p.add_argument("--use-mod-depth", type=int, choices=(-1, 0, 1), default=-1)
    return p.parse_args()


def build_train_argv(args, inp: dict) -> list[str]:
    iters = int(args.iterations)
    depth_init = 0.5 * float(args.mono_mult)
    depth_final = 0.01 * float(args.mono_mult)
    op_reset = max(iters, int(args.lr_max_steps)) + 4
    fast = bool(int(args.fast_mode) == 1)
    overlap = fast if int(args.cpu_adam_overlap) < 0 else bool(int(args.cpu_adam_overlap) == 1)

    argv = [
        str(args.citygs_mvs_root / "train.py"),
        "--source_path", str(inp["source"]),
        "--images", str(inp["images"]),
        "--model_path", str(args.output),
        "--decode_dataset_path", str(inp["decoded"]),
        "--split_mode", "experiment",
        "--eval_image_select_mode", "list",
        "--eval_image_list", str(inp["eval_list"]),
        "--llffhold", "9",
        "--eval",
        "--camera_intrinsics_mode", "colmap",
        "--clm_offload",
        *(["--experimental_citygsmvs_cpu_adam_overlap"] if overlap else ["--serialize_cpu_adam"]),
        "--sparse_adam",
        "--prealloc_capacity", str(args.prealloc_capacity),
        "--comm_stream_priority", "-1",
        "--grid_size_H", "32",
        "--grid_size_D", "128",
        "--reorder_by_min_sparsity_at_end",
        "--dataset_cache_and_stream_mode", "load_from_disk_on_demand",
        "--num_workers", "0",
        "--sharing_strategy", "default",
        "--initial_point_cloud_downsampled_ratio", "1.0",
        "--gpu", "0",
        "--sh_degree", "3",
        "--radius_clip", format(float(args.radius_clip), ".6g"),
        "--iterations", str(iters),
        "--bsz", "4",
        "--log_interval", "250",
        "--runtime_timing_interval", ("500" if fast else "200"),
        "--runtime_timing_momentum_rows", "8192",
        "--cpu_adam_denormal_mode", "on",
        "--test_iterations", (str(iters + 100000) if fast else str(iters)),
        "--pre_mutation_save_iterations", str(iters),
        "--num_save_images_during_eval", ("0" if fast else "2"),
        "--position_lr_init", "0.0000016",
        "--position_lr_final", "0.000000016",
        "--position_lr_delay_mult", "0.01",
        "--position_lr_max_steps", str(args.lr_max_steps),
        "--feature_lr", "0.0025",
        "--opacity_lr", "0.05",
        "--scaling_lr", "0.005",
        "--rotation_lr", "0.001",
        "--lr_scale_loss", "1.0",
        "--lr_scale_pos_and_scale", "1.0",
        "--lr_scale_mode", "sqrt",
        "--lambda_dssim", "0.2",
        "--percent_dense", "0.001",
        "--densify_from_iter", str(args.densify_from),
        "--densify_until_iter", str(args.densify_until),
        "--densification_interval", str(args.densify_interval),
        "--densify_grad_threshold", "0.0002",
        "--opacity_reset_interval", str(op_reset),
        "--min_opacity", "0.005",
        "--exact_filter",
        "--citygsmvs",
        "--citygsmvs_disable_cost_volume",
        "--citygsmvs_pair_file", str(inp["pair_file"]),
        "--citygsmvs_depth_dir", str(inp["depth_dir"]),
        "--citygsmvs_depth_scale_file", str(inp["scale_file"]),
        "--citygsmvs_depth_scale_min_ratio", "0.01",
        "--citygsmvs_depth_scale_max_ratio", "5.0",
        "--citygsmvs_multi_view_num", "8",
        "--citygsmvs_multi_view_max_angle", "30",
        "--citygsmvs_multi_view_min_distance", "0.01",
        "--citygsmvs_multi_view_max_distance", "200",
        "--citygsmvs_scale_start", "0",
        "--citygsmvs_single_view_start", str(args.sv_start),
        "--citygsmvs_single_view_weight", "0.015",
        "--citygsmvs_dpt_start", str(args.dpt_start),
        "--citygsmvs_dpt_end", str(args.dpt_end),
        "--citygsmvs_mono_depth_stop", str(args.mono_stop),
        "--citygsmvs_mono_depth_normalization", "target_median",
        "--citygsmvs_mono_depth_eps", "0.000001",
        "--citygsmvs_multi_view_start", str(args.mv_start),
        "--citygsmvs_depth_weight_init", format(depth_init, ".12g"),
        "--citygsmvs_depth_weight_final", format(depth_final, ".12g"),
        "--citygsmvs_patch_size", "3",
        "--citygsmvs_aux_views_per_batch", str(
            (2 if int(args.route1_mode) >= 2 else 1)
            if int(args.aux_views_per_batch) < 0
            else int(args.aux_views_per_batch)
        ),
        "--citygsmvs_ncc_samples", "16384",
        "--citygsmvs_ncc_weight", "0.15",
        *(
            ["--citygsmvs_enable_normal_grad"]
            if (
                (int(args.route1_mode) >= 2)
                if int(args.enable_normal_grad) < 0
                else bool(int(args.enable_normal_grad) == 1)
            )
            else []
        ),
        *(
            [
                "--citygsmvs_gray_cache_size", "-1",
                "--citygsmvs_gray_cache_storage", "uint8",
                "--citygsmvs_camera_cache_size", "1878",
                "--citygsmvs_depth_cache_size", "2048",
            ]
            if fast
            else []
        ),
        "--max_num_images_to_evaluate", "1000000000",
        "--save_tensors",
        "--end2end_time",
        *([] if fast else ["--enable_timer", "--check_gpu_memory", "--check_cpu_memory"]),
        "--load_pt_path", str(args.base_tensors),
    ]
    return argv


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if int(args.cpu_threads) > 0:
        os.environ["OMP_NUM_THREADS"] = str(int(args.cpu_threads))
        os.environ["MKL_NUM_THREADS"] = str(int(args.cpu_threads))
    try:
        check_cpu_isolation()
    except SystemExit:
        if int(args.allow_process_affinity_fallback) == 1:
            safe_cpus = {c for c in os.sched_getaffinity(0) if c not in (10, 11)}
            os.sched_setaffinity(0, safe_cpus)
            print(
                f"[CPU-Guard] Applied user-space CPU10/11 process affinity exclusion ({len(safe_cpus)} active CPUs).",
                flush=True,
            )
        else:
            raise

    out_dir = (ROOT / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    args.output = out_dir
    if (out_dir / ".done").is_file():
        print(f"[SKIP] Completed run already exists: {out_dir}", flush=True)
        return
    if out_dir.exists():
        shutil.rmtree(out_dir)

    package = args.package.expanduser().resolve()
    proto_dir = package / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    cache_root = package / "generated/rerun_100k_v2"
    is_v4_1 = args.arm in (
        "ours_full_30k_v4_1_stitch",
        "ours_full_30k_v4_1_growv2",
        "ours_full_30k_v4_1_growv3",
        "ours_full_30k_v4_1_base50",
        "ours_full_30k_v4_1_combine",
        "ours_nsp_v1_stitch",
        "ours_nsp_v2_stitch",
    )
    use_stitch = args.arm in (
        "ours_full_30k_v4_stitch",
        "ours_full_30k_v4_1_stitch",
        "ours_full_30k_v4_1_growv2",
        "ours_full_30k_v4_1_growv3",
        "ours_full_30k_v4_1_base50",
        "ours_full_30k_v4_1_combine",
        "ours_nsp_v1_stitch",
        "ours_nsp_v2_stitch",
        "ours_nsp_v2_stitch_b",
        "ours_nsp_v2_stitch_b_chrono",
        "ours_fisher_nsp_stitch_b",
    )
    use_chrono_solar = (
        (args.arm == "ours_nsp_v2_stitch_b_chrono")
        if int(args.chrono_solar) < 0
        else bool(int(args.chrono_solar) == 1)
    )
    base_train_names = read_names(proto_dir / "base_train.txt")
    update_train_names = read_names(proto_dir / "update_train.txt")
    total_budget_iters = int(args.iterations)
    chrono_quota = (
        compute_strict_chrono_quota_split(
            total_exposures=total_budget_iters,
            base_percent=float(args.base_percent),
            n_base_train=len(base_train_names),
            n_update_train=len(update_train_names),
            batch_size=4,
        )
        if use_chrono_solar
        else None
    )
    phase1_iters = int(chrono_quota["phase1_iters"]) if chrono_quota is not None else total_budget_iters

    if args.arm in ("ours_nsp_v2_stitch_b", "ours_nsp_v2_stitch_b_chrono", "ours_fisher_nsp_stitch_b"):
        stitch_cfg = StitchConfig(
            alpha_unif=0.80,
            tau_cov=0.20,
            gamma_cov=0.65,
            opt_baseline_m=40.0,
            max_baseline_m=175.0,
            max_b_slots_for_u=1,
            base_keep_native_ncc=True,
            wide_stitch_until_iter=(22000 if phase1_iters == 30000 else int(round(0.7333 * phase1_iters))),
        )
    elif is_v4_1:
        stitch_cfg = StitchConfig(alpha_unif=0.55, tau_cov=0.20, gamma_cov=0.65, base_keep_native_ncc=True)
    else:
        stitch_cfg = StitchConfig()
    fast = bool(int(args.fast_mode) == 1)
    use_fast_cpu_adam = fast if int(args.fast_cpu_adam) < 0 else bool(int(args.fast_cpu_adam) == 1)
    use_decouple_nb = fast if int(args.decouple_neighbor_filter) < 0 else bool(int(args.decouple_neighbor_filter) == 1)
    use_unchunk_geo = fast if int(args.unchunk_geometry) < 0 else bool(int(args.unchunk_geometry) == 1)
    precomp_cache_dir = (cache_root / "cache_fast_precompute") if fast else None

    is_combine = bool(int(args.combine_mode) == 1) or (args.arm == "ours_full_30k_v4_1_combine")
    stitch_prep_t0 = time.perf_counter()
    if use_stitch:
        n_b_tr = len(base_train_names)
        n_u_tr = len(update_train_names)
        combine_quota = (
            23119
            if (is_combine and phase1_iters == 30000 and n_b_tr == 1448 and n_u_tr == 430)
            else (
                int(round(phase1_iters * n_b_tr / max(n_b_tr + n_u_tr, 1)))
                if is_combine
                else None
            )
        )
        eval_names_set = set(read_names(proto_dir / "eval.txt"))
        if chrono_quota is not None:
            sampling_plan, covis_replay_stats = make_phase1_chrono_plan(
                base_train_names=base_train_names,
                update_train_names=update_train_names,
                covis_plan_fn=make_covis_replay_plan,
                proto_dir=proto_dir,
                joint_sparse_dir=cache_root / "joint_source/sparse/0",
                stitch_cfg=stitch_cfg,
                quota=chrono_quota,
                batch_size=4,
                seed=0,
                cache_dir=precomp_cache_dir,
            )
        else:
            sampling_plan, covis_replay_stats = make_covis_replay_plan(
                proto_dir,
                cache_root / "joint_source/sparse/0",
                float(args.base_percent),
                total_views=phase1_iters,
                batch_size=4,
                seed=0,
                cfg=stitch_cfg,
                base_quota_override=combine_quota,
                cache_dir=precomp_cache_dir,
            )
        lncc_table_by_stem, covis_lncc_stats = build_covis_lncc_table(
            base_names=base_train_names,
            update_names=update_train_names,
            joint_sparse_dir=cache_root / "joint_source/sparse/0",
            fallback_pair_file=cache_root / "multi_view_joint.json",
            forbidden_eval_names=eval_names_set,
            cfg=stitch_cfg,
            cache_dir=precomp_cache_dir,
        )
        stitch_prep_sec = time.perf_counter() - stitch_prep_t0
        print(
            f"[CoVisStitch] Built replay plan + K={stitch_cfg.top_k_lncc} co-visible LNCC table in {stitch_prep_sec:.2f}s "
            f"(U->B coverage={covis_lncc_stats['update_covis_base_coverage_pct']:.1f}%, "
            f"expected U->B LNCC rate={covis_lncc_stats['expected_u_to_b_lncc_rate_pct']:.1f}%, "
            f"median stereo baseline={covis_lncc_stats['median_selected_baseline_m']:.1f}m)",
            flush=True,
        )
    else:
        if is_combine and chrono_quota is None:
            sampling_plan = None
        elif chrono_quota is not None:
            p1_pct = 100.0 * float(chrono_quota["phase1_base"]) / float(phase1_iters)
            sampling_plan = make_plan(proto_dir, p1_pct, total_views=phase1_iters, batch_size=4, seed=0)
        else:
            sampling_plan = make_plan(
                proto_dir, float(args.base_percent), total_views=phase1_iters, batch_size=4, seed=0
            )
        covis_replay_stats = None
        lncc_table_by_stem = None
        covis_lncc_stats = None
        stitch_prep_sec = 0.0

    inp = {
        "proto_lists": proto_dir,
        "source": cache_root / "joint_source",
        "images": package / "dataset/images_4",
        "decoded": cache_root / "decoded_real_images_4",
        "pair_file": cache_root / "multi_view_joint.json",
        "depth_dir": cache_root / "da2_joint/inverse_depths",
        "scale_file": cache_root / "da2_joint/scales.json",
        "train_list": proto_dir / "joint_train.txt",
        "eval_list": proto_dir / "eval.txt",
        "sampling_plan": sampling_plan,
    }

    seed_ply = (ROOT / args.seed_ply).resolve() if not args.seed_ply.is_absolute() else args.seed_ply.resolve()
    prof_pt = (ROOT / args.grow_profile).resolve() if not args.grow_profile.is_absolute() else args.grow_profile.resolve()

    is_fisher_nsp = args.arm in ("ours_fisher_nsp", "ours_fisher_nsp_stitch_b")
    is_nsp_v2 = args.arm in (
        "ours_nsp_v2",
        "ours_nsp_v2_stitch",
        "ours_nsp_v2_stitch_b",
        "ours_nsp_v2_stitch_b_chrono",
    )
    is_nsp = is_nsp_v2 or args.arm in ("ours_nsp_v1", "ours_nsp_v1_stitch")
    is_grow_v2 = args.arm in ("ours_full_30k_v3_growv2", "ours_full_30k_v4_1_growv2")
    is_grow_v3 = args.arm in ("ours_full_30k_v3_growv3", "ours_full_30k_v3_growv3", "ours_full_30k_v4_1_growv3")
    is_v3_family = is_fisher_nsp or args.arm in (
        "ablation_30k_seed_only",
        "ours_full_30k_v3",
        "ours_full_30k_v3_growv2",
        "ours_full_30k_v3_growv3",
        "ours_full_30k_v4_stitch",
        "ours_full_30k_v4_1_stitch",
        "ours_full_30k_v4_1_growv2",
        "ours_full_30k_v4_1_growv3",
        "ours_full_30k_v4_1_base50",
        "ours_full_30k_v4_1_combine",
        "ours_nsp_v1",
        "ours_nsp_v1_stitch",
        "ours_nsp_v2",
        "ours_nsp_v2_stitch",
        "ours_nsp_v2_stitch_b",
        "ours_nsp_v2_stitch_b_chrono",
    )
    use_seeds = is_fisher_nsp or args.arm in (
        "seed_gdags_las",
        "ablation_30k_seed_only",
        "ours_full_sym",
        "ours_full_asym",
        "ours_full_30k_v2",
        "ours_full_30k_v3",
        "ours_full_30k_v3_growv2",
        "ours_full_30k_v3_growv3",
        "ours_full_30k_v4_stitch",
        "ours_full_30k_v4_1_stitch",
        "ours_full_30k_v4_1_growv2",
        "ours_full_30k_v4_1_growv3",
        "ours_full_30k_v4_1_base50",
        "ours_full_30k_v4_1_combine",
        "ours_nsp_v1",
        "ours_nsp_v1_stitch",
        "ours_nsp_v2",
        "ours_nsp_v2_stitch",
        "ours_nsp_v2_stitch_b",
        "ours_nsp_v2_stitch_b_chrono",
    )
    use_ours_grow = args.arm in (
        "ours_full_sym",
        "ours_full_asym",
        "ours_full_30k_v2",
        "ours_full_30k_v3",
        "ours_full_30k_v3_growv2",
        "ours_full_30k_v3_growv3",
        "ours_full_30k_v4_stitch",
        "ours_full_30k_v4_1_stitch",
        "ours_full_30k_v4_1_growv2",
        "ours_full_30k_v4_1_growv3",
        "ours_full_30k_v4_1_base50",
        "ours_full_30k_v4_1_combine",
    )
    use_mod_depth_default = is_fisher_nsp or args.arm in (
        "ablation_30k_seed_only",
        "ours_full_30k_v2",
        "ours_full_30k_v3",
        "ours_full_30k_v3_growv2",
        "ours_full_30k_v3_growv3",
        "ours_full_30k_v4_stitch",
        "ours_full_30k_v4_1_stitch",
        "ours_full_30k_v4_1_growv2",
        "ours_full_30k_v4_1_growv3",
        "ours_full_30k_v4_1_base50",
        "ours_full_30k_v4_1_combine",
        "ours_nsp_v1",
        "ours_nsp_v1_stitch",
        "ours_nsp_v2",
        "ours_nsp_v2_stitch",
        "ours_nsp_v2_stitch_b",
        "ours_nsp_v2_stitch_b_chrono",
    )
    use_mod_depth = (
        use_mod_depth_default
        if int(args.use_mod_depth) < 0
        else bool(int(args.use_mod_depth) == 1)
    )
    mod_skip_base = not is_v3_family

    seed_t0 = time.perf_counter()
    seed_pack = prepare_seed_tensors_from_ply(seed_ply, seed_opacity=args.seed_opacity) if use_seeds else None
    seed_prep_sec = time.perf_counter() - seed_t0 if use_seeds else 0.0

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import torch.utils.data as tud

    grow_profile = torch.load(prof_pt, map_location="cpu", weights_only=True) if use_ours_grow else None
    mod_target_names = (
        read_names(proto_dir / "joint_train.txt")
        if is_v3_family
        else read_names(proto_dir / "update_train.txt")
    )
    mod_dtype = torch.float16 if is_v3_family else torch.float32
    max_depth_map = (
        {n: 1000.0 for n in read_names(proto_dir / "update_train.txt")}
        if is_v4_1
        else None
    )
    update_inv_depths, mod_depth_stats = (
        precompute_update_modulated_inv_depths(
            update_names=mod_target_names,
            colmap_source=inp["source"],
            da2_dir=cache_root / "da2_joint",
            decoded_dir=inp["decoded"],
            images_dir=inp["images"],
            device=torch.device("cuda:0"),
            point_max_error=1.7,
            conf_min=0.05,
            storage_dtype=mod_dtype,
            smooth_global_fallback=(args.arm == "ours_full_30k_v4_stitch"),
            max_depth_by_name=max_depth_map,
            default_max_depth=250.0,
            cache_dir=precomp_cache_dir,
        )
        if use_mod_depth
        else (None, None)
    )
    if use_mod_depth:
        torch.cuda.empty_cache()

    use_overlap = fast if int(args.cpu_adam_overlap) < 0 else bool(int(args.cpu_adam_overlap) == 1)
    sys.path.insert(0, str(args.citygs_mvs_root))
    if use_fast_cpu_adam:
        install_fast_cpu_adam(args.citygs_mvs_root)
    if int(args.cpu_threads) > 0:
        torch.set_num_threads(int(args.cpu_threads))
    elif use_overlap:
        # 14 threads (7 P-cores) saturate DDR5 RMW bandwidth while leaving cores free for CUDA dispatch
        torch.set_num_threads(min(torch.get_num_threads(), 14))
    import utils.general_utils as native_utils
    from strategies import base_engine
    import strategies.clm_offload as clm_pkg
    from strategies.clm_offload import GaussianModelCLMOffload, engine
    from citygsmvs import (
        geometry as citygsmvs_geometry,
        objective as citygsmvs_objective_mod,
        rendering as citygsmvs_rendering,
    )
    from citygsmvs.data import CityGSMVSData
    from citygsmvs.runtime import CityGSMVSRuntime

    iters = int(phase1_iters)
    p1_final_label = ((iters - 1) // 4) * 4 + 1
    total_final_label = ((total_budget_iters - 1) // 4) * 4 + 1
    expected_events = [
        it
        for it in range(1, iters, 4)
        if it < args.densify_until
        and it > args.densify_from
        and any((x % args.densify_interval == 0) for x in range(it, min(it + 4, iters + 1)))
    ]

    orig_args_iters = args.iterations
    orig_args_lr_max = args.lr_max_steps
    args.iterations = iters
    if chrono_quota is not None:
        args.lr_max_steps = min(int(orig_args_lr_max), iters)
    argv = build_train_argv(args, inp)
    args.iterations = orig_args_iters
    args.lr_max_steps = orig_args_lr_max
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(inp["train_list"], out_dir / "train.txt")
    shutil.copyfile(inp["eval_list"], out_dir / "eval.txt")
    shutil.copytree(proto_dir, out_dir / "protocol")
    write_json(
        out_dir / "sampling_plan.json",
        inp["sampling_plan"]
        if inp["sampling_plan"] is not None
        else {"mode": "combine", "sampling_counts": "native_random_sampler"},
    )
    (out_dir / "command.txt").write_text(" ".join(argv) + "\n")

    sampler_records = {"consumed": 0, "base": 0, "update": 0}
    aux_records = {"total": 0, "base": 0, "update": 0}
    base_stems = {Path(n).stem for n in read_names(proto_dir / "base_train.txt")}
    update_stems = {Path(n).stem for n in read_names(proto_dir / "update_train.txt")}

    orig_random_sampler = tud.RandomSampler
    SamplerCls = make_sampler_class(
        tud, orig_random_sampler, inp["sampling_plan"], base_stems, update_stems, sampler_records
    )

    hook_state = {"events": []}
    seed_only_state = {}
    orig_argv = sys.argv[:]
    orig_cwd = os.getcwd()
    train_t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    try:
        tud.RandomSampler = SamplerCls
        sys.argv = argv
        os.chdir(args.citygs_mvs_root)
        with ExitStack() as stack:
            stack.enter_context(
                compact_save_and_lncc_tracker(
                    GaussianModelCLMOffload,
                    CityGSMVSRuntime,
                    CityGSMVSData,
                    base_stems,
                    update_stems,
                    aux_records,
                    allow_empty_pairs=False,
                )
            )
            if fast or use_decouple_nb or use_unchunk_geo:
                stack.enter_context(
                    fast_lossless_train_hooks(
                        GaussianModelCLMOffload,
                        engine,
                        citygsmvs_rendering,
                        CityGSMVSData,
                        native_utils,
                        state=hook_state,
                        decouple_neighbor_filter=use_decouple_nb,
                        unchunk_geometry=use_unchunk_geo,
                    )
                )
            use_rc = bool(int(args.route_c) == 1)
            use_gpu_lncc = use_rc if int(args.gpu_lncc) < 0 else bool(int(args.gpu_lncc) == 1)
            if use_rc or use_gpu_lncc:
                stack.enter_context(
                    route_c_acceleration_hooks(
                        GaussianModelCLMOffload,
                        clm_pkg,
                        engine,
                        citygsmvs_rendering,
                        citygsmvs_geometry,
                        citygsmvs_objective_mod,
                        native_utils,
                        state=hook_state,
                        enable_gpu_sh=use_rc,
                        sh_rest_interval=int(args.sh_rest_interval),
                        enable_gpu_lncc=use_gpu_lncc,
                        max_gpu_sh_gaussians=int(args.max_gpu_sh_gaussians),
                    )
                )
            if args.arm == "baseline_gdags_las":
                stack.enter_context(
                    citygsmvs_gdags_hooks(
                        GaussianModelCLMOffload,
                        engine,
                        citygsmvs_rendering,
                        hook_state,
                        native_utils,
                        expected_events,
                    )
                )
            elif args.arm in ("seed_gdags_las", "ablation_30k_seed_only"):
                if use_mod_depth:
                    stack.enter_context(
                        modulated_mono_depth_hook(
                            CityGSMVSData,
                            update_inv_depths=update_inv_depths,
                            base_stems=base_stems,
                            state=hook_state,
                            skip_base=mod_skip_base,
                        )
                    )
                # Enter seed_injection_only_hook BEFORE citygsmvs_gdags_hooks so GDAGS reset()
                # allocates its accumulator at the post-seeding length (26.16M)!
                stack.enter_context(seed_injection_only_hook(GaussianModelCLMOffload, seed_pack, seed_only_state))
                stack.enter_context(
                    citygsmvs_gdags_hooks(
                        GaussianModelCLMOffload,
                        engine,
                        citygsmvs_rendering,
                        hook_state,
                        native_utils,
                        expected_events,
                    )
                )
            else:
                if use_stitch:
                    stack.enter_context(
                        covis_lncc_hook(
                            CityGSMVSData,
                            lncc_table_by_stem=lncc_table_by_stem,
                            base_stems=base_stems,
                            update_stems=update_stems,
                            state=hook_state,
                            wide_stitch_until_iter=stitch_cfg.wide_stitch_until_iter,
                        )
                    )
                if use_mod_depth:
                    stack.enter_context(
                        modulated_mono_depth_hook(
                            CityGSMVSData,
                            update_inv_depths=update_inv_depths,
                            base_stems=base_stems,
                            state=hook_state,
                            skip_base=mod_skip_base,
                        )
                    )
                if is_fisher_nsp:
                    base_views_for_nsp = read_views(
                        inp["source"] / "sparse/0", inp["images"], proto_dir / "base_train.txt"
                    )
                    fnsp_cfg = FisherNSPConfig(
                        lambda_stab=float(args.fisher_lambda_stab),
                        gamma_cov_max=float(args.fisher_gamma_cov_max),
                        eta_topo_max=float(args.fisher_eta_topo_max),
                    )
                    stack.enter_context(
                        fisher_nsp_grow_hooks(
                            GaussianModelCLMOffload,
                            engine,
                            native_utils,
                            base_stems=base_stems,
                            update_stems=update_stems,
                            seed_pack=seed_pack,
                            expected_events=expected_events,
                            state=hook_state,
                            cfg=fnsp_cfg,
                            base_views=base_views_for_nsp,
                            citygsmvs_rendering=citygsmvs_rendering,
                            save_net_dir=out_dir,
                        )
                    )
                elif is_nsp:
                    base_views_for_nsp = read_views(
                        inp["source"] / "sparse/0", inp["images"], proto_dir / "base_train.txt"
                    )
                    r1_mode = int(args.route1_mode)
                    if is_nsp_v2:
                        nsp_cfg = NSPConfig(
                            lambda_stab=0.95,
                            tau_ent=0.20,
                            gamma_geo_min=(0.12 if r1_mode >= 2 else 0.25),
                            gamma_pos_max=(10.0 if r1_mode >= 2 else 3.50),
                            gamma_cov_max=(1.35 if r1_mode >= 2 else 1.15),
                            eta_topo_max=1.00,
                            unconsolidated_prior=0.75,
                            protect_consolidated_split=(r1_mode >= 1),
                            protect_consolidated_prune=(r1_mode >= 1),
                        )
                    else:
                        nsp_cfg = NSPConfig(
                            lambda_stab=float(args.nsp_lambda_stab),
                            tau_ent=float(args.nsp_tau_ent),
                            gamma_geo_min=float(args.nsp_gamma_geo_min),
                            protect_consolidated_split=(r1_mode >= 1),
                            protect_consolidated_prune=(r1_mode >= 1),
                        )
                    stack.enter_context(
                        nsp_grow_hooks(
                            GaussianModelCLMOffload,
                            engine,
                            native_utils,
                            base_stems=base_stems,
                            update_stems=update_stems,
                            seed_pack=seed_pack,
                            expected_events=expected_events,
                            state=hook_state,
                            cfg=nsp_cfg,
                            base_views=base_views_for_nsp,
                            citygsmvs_rendering=citygsmvs_rendering,
                            save_net_dir=out_dir,
                        )
                    )
                    if r1_mode >= 1:
                        stack.enter_context(
                            route1_breakthrough_hooks(
                                engine,
                                base_engine,
                                native_utils,
                                base_stems=base_stems,
                                update_stems=update_stems,
                                state=hook_state,
                                enable_sh_shield=True,
                                enable_rad_adapter=True,
                                enable_floater_clean=(r1_mode >= 3),
                                floater_start_iter=int(args.mv_start),
                            )
                        )
                    # Keep Phase I canonical geometry & SH optimization 100% uncorrupted;
                    # Phase II executes exact global 2-scale Chrono-Solar + canonical SH0 MM consolidation!
                else:
                    if is_grow_v3:
                        grow_cfg = GrowConfig(
                            m0_view=0.35,
                            n_mv=3.0,
                            kappa_conflict=1.0,
                            rho_delete_max=0.25,
                            enable_absgrad_u=True,
                            w_split_prot_max=4.0,
                            gamma_u_deduct=0.50,
                            wp_retain_max=0.70,
                            align_plastic_las_opacity=True,
                            tau_u_exposure=1.50,
                            convex_pool_weights=True,
                        )
                    elif is_grow_v2:
                        grow_cfg = GrowConfig(
                            m0_view=0.35,
                            n_mv=3.0,
                            kappa_conflict=1.0,
                            rho_delete_max=0.25,
                            enable_absgrad_u=True,
                            w_split_prot_max=4.0,
                            gamma_u_deduct=0.50,
                            wp_retain_max=0.70,
                            align_plastic_las_opacity=True,
                        )
                    elif is_v3_family:
                        grow_cfg = GrowConfig(m0_view=0.35, n_mv=3.0, kappa_conflict=1.0, rho_delete_max=0.25)
                    else:
                        grow_cfg = GrowConfig()
                    stack.enter_context(
                        excess_grow_hooks(
                            GaussianModelCLMOffload,
                            engine,
                            native_utils,
                            base_stems=base_stems,
                            update_stems=update_stems,
                            seed_pack=seed_pack,
                            grow_profile=grow_profile,
                            expected_events=expected_events,
                            state=hook_state,
                            cfg=grow_cfg,
                            deduct_on_u=(
                                args.arm
                                in (
                                    "ours_full_sym",
                                    "ours_full_30k_v2",
                                    "ours_full_30k_v3",
                                    "ours_full_30k_v3_growv2",
                                    "ours_full_30k_v3_growv3",
                                    "ours_full_30k_v4_stitch",
                                    "ours_full_30k_v4_1_stitch",
                                    "ours_full_30k_v4_1_growv2",
                                    "ours_full_30k_v4_1_growv3",
                                    "ours_full_30k_v4_1_base50",
                                    "ours_full_30k_v4_1_combine",
                                )
                            ),
                            use_plastic_total_grad=(
                                args.arm
                                in (
                                    "ours_full_30k_v2",
                                    "ours_full_30k_v3",
                                    "ours_full_30k_v3_growv2",
                                    "ours_full_30k_v3_growv3",
                                    "ours_full_30k_v4_stitch",
                                    "ours_full_30k_v4_1_stitch",
                                    "ours_full_30k_v4_1_growv2",
                                    "ours_full_30k_v4_1_growv3",
                                    "ours_full_30k_v4_1_base50",
                                    "ours_full_30k_v4_1_combine",
                                )
                            ),
                            plastic_tot_boost=1.0,
                            citygsmvs_rendering=citygsmvs_rendering,
                        )
                    )
            runpy.run_path(str(args.citygs_mvs_root / "train.py"), run_name="__main__")
    finally:
        tud.RandomSampler = orig_random_sampler
        sys.argv = orig_argv
        os.chdir(orig_cwd)

    torch.cuda.synchronize()
    phase1_sec = time.perf_counter() - train_t0

    if sampler_records["consumed"] != iters:
        raise RuntimeError(f"Expected {iters} Phase-I consumed views, got {sampler_records['consumed']}")

    p1_snap = out_dir / "saved_tensors_pre_mutation" / f"iteration_{p1_final_label}"
    pre_snap = out_dir / "saved_tensors_pre_mutation" / f"iteration_{total_final_label}"

    chrono_summary = None
    if chrono_quota is not None:
        if sampler_records["base"] != int(chrono_quota["phase1_base"]):
            raise RuntimeError(
                f"Phase-I Base quota mismatch: got {sampler_records['base']}, expected {chrono_quota['phase1_base']}"
            )
        p1_holder = hook_state.pop("phase1_chrono_holder", None)
        warm_w34 = {k: v.detach().cpu() for k, v in p1_holder["train_W34"].items()} if p1_holder else None
        p1_holder = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        chrono_pyr_path = out_dir / "chrono_solar_pyramid.pt"
        phase2_stats = run_phase2_chrono_mm_consolidation(
            pre_snap_dir=p1_snap,
            final_snap_dir=pre_snap,
            chrono_save_path=chrono_pyr_path,
            sparse_dir=inp["source"] / "sparse/0",
            images_dir=inp["images"],
            base_train_names=base_train_names,
            update_train_names=update_train_names,
            quota=chrono_quota,
            warm_W34=warm_w34,
            seed=42,
        )
        if p1_snap.resolve() != pre_snap.resolve() and p1_snap.exists():
            shutil.rmtree(p1_snap)

        phase1_records = dict(sampler_records)
        sampler_records = {
            "consumed": phase1_records["consumed"] + int(phase2_stats["phase2_total_exposures"]),
            "base": phase1_records["base"] + int(phase2_stats["phase2_base_exposures"]),
            "update": phase1_records["update"] + int(phase2_stats["phase2_update_exposures"]),
        }
        if sampler_records["consumed"] != total_budget_iters:
            raise RuntimeError(f"Total budget mismatch: {sampler_records['consumed']} != {total_budget_iters}")
        chrono_summary = {
            "enabled": True,
            "quota": chrono_quota,
            "phase1_wall_seconds": round(phase1_sec, 2),
            "phase1_exposures": phase1_records,
            "phase1_live_stats": hook_state.get("phase1_chrono_stats"),
            "phase2": phase2_stats,
            "pyramid_path": str(chrono_pyr_path.resolve()),
        }

    torch.cuda.synchronize()
    train_sec = time.perf_counter() - train_t0
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    xyz_t = torch.load(pre_snap / "xyz.pt", map_location="cpu", mmap=True, weights_only=True)
    g_count = int(xyz_t.shape[0])
    snap_gib = sum(p.stat().st_size for p in pre_snap.iterdir() if p.is_file()) / (1024 ** 3)

    with (out_dir / "density_events.jsonl").open("w") as f:
        for ev in hook_state["events"]:
            f.write(json.dumps(ev) + "\n")

    result_meta = {
        "arm": args.arm,
        "iterations": total_budget_iters,
        "lr_max_steps": int(args.lr_max_steps),
        "base_percent": float(args.base_percent),
        "checkpoint": str(pre_snap.resolve()),
        "gaussian_count": g_count,
        "snapshot_total_gib": round(snap_gib, 3),
        "seed_prep_seconds": round(seed_prep_sec, 2),
        "seed_only_state": seed_only_state or None,
        "stitch_prep_seconds": round(stitch_prep_sec, 2),
        "covis_replay_stats": covis_replay_stats,
        "covis_lncc_table_stats": covis_lncc_stats,
        "covis_lncc_pairs": hook_state.get("covis_lncc_pairs"),
        "modulated_depth_stats": mod_depth_stats,
        "mono_depth_queries": hook_state.get("mono_depth_queries"),
        "nsp_base_scan_seconds": hook_state.get("base_footprint_scan_sec"),
        "nsp_diagnostics": hook_state.get("nsp_final_diagnostics"),
        "fast_acceleration": {
            "fast_mode": fast,
            "fast_cpu_adam": use_fast_cpu_adam,
            "cpu_adam_overlap": use_overlap,
            "decouple_neighbor_filter": use_decouple_nb,
            "unchunk_geometry": use_unchunk_geo,
            "radius_clip": float(args.radius_clip),
            "stats": hook_state.get("fast_hooks_stats"),
            "route_c": hook_state.get("route_c_stats"),
        },
        "route1_mode": int(args.route1_mode),
        "route1_breakthrough": hook_state.get("route1_breakthrough"),
        "chrono_solar": chrono_summary,
        "training_wall_seconds": round(train_sec, 2),
        "peak_cuda_allocated_gib": round(peak_gib, 3),
        "training_image_exposures": sampler_records,
        "auxiliary_lncc_exposures": aux_records,
        "density_events_count": len(hook_state["events"]),
    }
    write_json(out_dir / "result.json", result_meta)
    (out_dir / ".done").touch()
    print(f"\n[Worker Done] {args.arm} -> {g_count:,} Gaussians in {train_sec:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
