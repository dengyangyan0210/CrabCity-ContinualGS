#!/usr/bin/env python3
"""Prepare exact-quota sampling plans and verify the actual native training log."""
from __future__ import annotations

import argparse
import ast
from collections import deque
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/clm_gs"))
from continual_gs.utils.data_tools import read_names, sha256

sys.path.insert(0, str(ROOT / "baselines/CLM-GS"))
from utils.fixed_view_sampler import FixedViewBatchSampler, batch_digest


def make_plan(split_dir, percent, total_views=30000, batch_size=4, seed=0):
    exact = Decimal(str(percent)) * total_views / 100
    if not 0 <= exact <= total_views or exact != exact.to_integral_value():
        raise ValueError("Requested percentage must have an integer exposure quota")
    if total_views % batch_size:
        raise ValueError("Budget must be divisible by batch size")
    pools = {key: read_names(split_dir / f"{key}_train.txt") for key in ("base", "update")}
    heldout = set(read_names(split_dir / "eval.txt"))
    joint = read_names(split_dir / "joint_train.txt")
    if (set(pools["base"]) & set(pools["update"]) or set(joint) & heldout
            or set(joint) != set(pools["base"]) | set(pools["update"])):
        raise ValueError("Invalid disjoint training and evaluation pools")
    counts = {"base": int(exact), "update": total_views - int(exact)}
    # Independent deterministic RNG streams: the group quota and each pool order.
    flags = ["base"] * counts["base"] + ["update"] * counts["update"]
    random.Random(f"{seed}:group").shuffle(flags)
    rng = {key: random.Random(f"{seed}:{key}") for key in pools}
    queues = {key: deque() for key in pools}
    batches = []
    for start in range(0, total_views, batch_size):
        batch, deferred = [], {key: [] for key in pools}
        for key in flags[start:start + batch_size]:
            while True:
                if not queues[key]:
                    cycle = pools[key].copy()
                    rng[key].shuffle(cycle)
                    queues[key].extend(cycle)
                name = queues[key].popleft()
                if name not in batch:
                    batch.append(name)
                    break
                deferred[key].append(name)
        for key in pools:
            queues[key].extendleft(reversed(deferred[key]))
        batches.append(batch)
    return {"version": 1, "requested_base_percent": float(percent), "seed": seed,
            "total_views": total_views, "batch_size": batch_size,
            "parameter_updates": total_views // batch_size, "counts": counts,
            "actual_base_percent": 100 * counts["base"] / total_views,
            "algorithm": "Shuffled exact group quotas; shuffled cyclic draws within each group; no duplicate camera in a batch",
            "training_pool": joint, "base_pool": pools["base"], "update_pool": pools["update"],
            "list_sha256": {file: sha256(split_dir / file) for file in
                            ("base_train.txt", "update_train.txt", "joint_train.txt", "eval.txt")},
            "batches_sha256": batch_digest(batches), "batches": batches}


def actual_batches(model_dir):
    batches, iterations = [], []
    for line in (model_dir / "python.log").read_text().splitlines():
        match = re.search(r" image: (\[.*\])", line)
        if match:
            batches.append(ast.literal_eval(match[1]))
            iteration = re.search(r"iteration\[(\d+),", line)
            if iteration:
                iterations.append(int(iteration[1]))
    return batches, iterations


def verify_run(model_dir, split_dir, plan_path=None):
    config = json.loads((model_dir / "args.json").read_text())
    if config["iterations"] != 30000 or config["bsz"] != 4 or config["locality_aware_sampling"]:
        raise ValueError("Training budget/batch size/sampler does not match the ablation")
    batches, iterations = actual_batches(model_dir)
    base = {Path(name).stem for name in read_names(split_dir / "base_train.txt")}
    update = {Path(name).stem for name in read_names(split_dir / "update_train.txt")}
    if base & update:
        raise ValueError("Ambiguous training camera stems")
    if len(batches) != 7500 or any(len(b) != 4 or len(set(b)) != 4 for b in batches):
        raise ValueError("Expected 7,500 complete distinct-camera training batches")
    if iterations != list(range(1, 30001, 4)):
        raise ValueError("Unexpected optimization iteration labels in native log")
    counts = {"base": 0, "update": 0}
    for batch in batches:
        for name in batch:
            if name in base:
                counts["base"] += 1
            elif name in update:
                counts["update"] += 1
            else:
                raise ValueError(f"Sampled a held-out/unknown camera: {name}")
    if plan_path:
        plan = json.loads(plan_path.read_text())
        expected = [[Path(name).stem for name in batch] for batch in plan["batches"]]
        # CLM-GS order_calculation permutes cameras INSIDE each batch for its
        # retention-based offload. Preserve that native mechanism; require the
        # same camera membership at every ordered optimization step.
        if ([sorted(batch) for batch in batches] != [sorted(batch) for batch in expected]
                or counts != plan["counts"]):
            raise ValueError("Actual native batch membership differs from the schedule")
        if Path(config["base_sampling_plan"]).resolve() != plan_path.resolve():
            raise ValueError("Native args reference a different sampling plan")
    return {"status": "verified", "parameter_updates": len(batches),
            "total_views": sum(counts.values()), "counts": counts,
            "actual_base_percent": 100 * counts["base"] / sum(counts.values()),
            "python_log_sha256": sha256(model_dir / "python.log"),
            "plan_sha256": sha256(plan_path) if plan_path else None,
            "actual_batches_sha256": batch_digest(batches),
            "exact_batch_membership_matches_plan": bool(plan_path),
            "native_within_batch_reordering_preserved": True,
            "verifier_sha256": sha256(Path(__file__)), "heldout_samples": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "verify"))
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--percent", type=str)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    result = (make_plan(args.split_dir, args.percent) if args.mode == "plan"
              else verify_run(args.model_dir, args.split_dir, args.plan))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ("batches", "training_pool", "base_pool", "update_pool")}, indent=2))


if __name__ == "__main__":
    main()
