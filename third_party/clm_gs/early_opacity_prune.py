"""Opt-in, one-shot opacity pruning before the ordinary densification window."""
from argparse import SUPPRESS
import json
import math
from pathlib import Path
import time


def add_arguments(parser):
    # SUPPRESS keeps ordinary runs' args.json identical to the existing protocol.
    parser.add_argument("--early_opacity_prune_iter", type=int, default=SUPPRESS,
                        help="Prune once after this many image exposures (CLM offload only)")
    parser.add_argument("--early_opacity_prune_threshold", type=float, default=SUPPRESS)


def validate_arguments(args):
    target = getattr(args, "early_opacity_prune_iter", None)
    if target is None:
        if hasattr(args, "early_opacity_prune_threshold"):
            raise ValueError("An early pruning threshold requires --early_opacity_prune_iter")
        return
    threshold = getattr(args, "early_opacity_prune_threshold", 0.005)
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Early opacity threshold must be finite and between 0 and 1")
    if not args.clm_offload or args.sh_degree != 3 or args.stop_update_param:
        raise ValueError("Early pruning requires CLM offload, SH degree 3 and parameter updates")
    if args.start_checkpoint or args.auto_start_checkpoint:
        raise ValueError("Early pruning supports a fresh update from --load_pt_path, not checkpoint resume")
    if (target <= 0 or args.bsz <= 0 or target % args.bsz
            or target >= min(args.densify_from_iter, args.iterations)):
        raise ValueError("Early prune exposure must be a positive multiple of bsz before densification/training end")


def should_prune(args, iteration):
    target = getattr(args, "early_opacity_prune_iter", None)
    return target is not None and iteration <= target < iteration + args.bsz


def prune_once(args, gaussians, iteration, log_file):
    """Called after CLM's joined optimizer step; returns whether topology changed.

    Native prune_points slices CPU/GPU Adam moments and all densification buffers;
    it does not recreate the optimizer or alter surviving parameters' learning rates.
    """
    import torch

    started = time.perf_counter()
    threshold = getattr(args, "early_opacity_prune_threshold", 0.005)
    with torch.no_grad():
        opacity = gaussians.get_opacity.flatten()
        if not torch.isfinite(opacity).all().item():
            raise ValueError("Nonfinite opacity before early pruning")
        mask = opacity < threshold
        before = mask.numel()
        removed = int(mask.sum().item())
        if removed == before:
            raise ValueError("Early pruning would remove every Gaussian")
        if removed:
            gaussians.optimizer.zero_grad(set_to_none=True)
            gaussians.prune_points(mask)
        if gaussians.get_xyz.is_cuda:
            torch.cuda.synchronize()
    event = dict(iteration_label=iteration, completed_image_exposures=iteration + args.bsz - 1,
                 threshold=threshold, criterion="sigmoid(opacity_logit) < threshold",
                 gaussian_count_before=before, removed_count=removed,
                 gaussian_count_after=before - removed, pruning_wall_seconds=time.perf_counter() - started,
                 optimizer_state="native prune_points preserves surviving Adam moments and step counters",
                 learning_rate_restart=False)
    message = "EARLY_OPACITY_PRUNE " + json.dumps(event)
    print(message, flush=True)
    log_file.write(message + "\n")
    log_file.flush()
    # Exclusive creation catches an accidental repeated trigger in one experiment.
    with (Path(args.model_path) / "early_opacity_prune.json").open("x") as handle:
        json.dump(event, handle, indent=2)
        handle.write("\n")
    return removed > 0
