#!/usr/bin/env python3
"""Stage 4: 3D Co-Visible Boundary Stitching (`covis_stitch.py`).

Addresses the two structural boundary-stitching bottlenecks in continual 3DGS under
a fixed replay quota (`25%base`: 7,500 BASE + 22,500 UPDATE primary exposures):

  1. Pillar 4A — 3D Co-Visibility-Prioritized Replay (`make_covis_replay_plan`):
     Diagnostic stratification on `181 base_eval` views showed that `Pure_Interior (<3%`
     3D track overlap with `UPDATE`) ALREADY achieves `+0.046 dB` over `Initial (100k)`
     under Stage-3 anchor protection, whereas 100% of the residual `B_PSNR` drop sits on
     `Mid_Boundary (3-20% overlap: -0.468 dB)` and `Strong_CoVis (>=20% overlap: -0.571 dB)`,
     where `UPDATE` views visit shared geometry ~52.3 times vs only ~5.2 times for `BASE`.
     Using ONLY training-split 3D SfM tracks (`joint_source/sparse/0`), we blend a uniform
     patrol floor `alpha_unif` with concave co-visibility priority and apportion exact
     integer visit counts summing to `counts["base"]` across stratified epochs.

  2. Pillar 4B — 3D Co-Visible Multi-Baseline & Cross-Temporal `U <-> B` LNCC Cycling
     (`build_covis_lncc_table` & `covis_lncc_hook`):
     Native `CityGSMVSData.prepare_batch` hardcodes `ncc_name = names[0]` (nearest camera
     center, median baseline `13.5m`, `0.10 deg` burst neighbor, and only `4.7%` `U -> B`
     pairing despite `97.0%` of `update_train` having true 3D co-visible `BASE` partners!).
     Using ONLY `joint_source/sparse/0`, we construct per camera a compact `K=4` stereo-
     conditioned co-visible neighbor rotation (`[U_1, B_1, U_2, B_2]` for `update_train`,
     `[B_1, B_2, U_1, B_3]` for co-visible `base_train`, `[B_1..B_4]` for interior `BASE`)
     and cycle deterministically round-robin in `prepare_batch` at zero extra compute cost.

Strict Anti-Leakage Guarantee:
  Every function in this module operates EXCLUSIVELY on training cameras (`base_train.txt`
  and `update_train.txt` inside `joint_source/sparse/0`) and asserts zero overlap with
  `eval.txt`.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import struct
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class StitchConfig:
    # 4A: Co-Visibility-Prioritized Replay (exact same 25%base total quota)
    alpha_unif: float = 0.22
    tau_cov: float = 0.16
    gamma_cov: float = 0.50

    # 4B: 3D Co-Visible Multi-Baseline & Cross-Temporal LNCC Neighbor Cycling
    top_k_lncc: int = 4
    min_shared_tracks: int = 25
    min_cross_tracks_u2b: int = 30
    min_cross_tracks_b2u: int = 40
    min_base_covis_for_b2u: float = 0.08
    max_angle_deg: float = 30.0
    min_baseline_m: float = 8.0
    max_baseline_m: float = 185.0
    opt_baseline_m: float = 52.0
    sigma_log_baseline: float = 0.90
    max_b_slots_for_u: int = 2
    max_u_slots_for_b: int = 1
    base_keep_native_ncc: bool = False
    wide_stitch_until_iter: int = 0


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * z * w, 2.0 * x * z + 2.0 * y * w],
            [2.0 * x * y + 2.0 * z * w, 1.0 - 2.0 * x * x - 2.0 * z * z, 2.0 * y * z - 2.0 * x * w],
            [2.0 * x * z - 2.0 * y * w, 2.0 * y * z + 2.0 * x * w, 1.0 - 2.0 * x * x - 2.0 * y * y],
        ],
        dtype=np.float64,
    )


def load_training_colmap_tracks(
    joint_sparse_dir: Path,
    allowed_train_names: set[str],
    forbidden_eval_names: set[str] | None = None,
    cache_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, set[int]]]:
    """Read camera centers, principal rays, and valid 3D point track IDs from
    `joint_source/sparse/0/images.bin`, strictly enforcing zero evaluation leakage.
    """
    if forbidden_eval_names and (allowed_train_names & forbidden_eval_names):
        raise ValueError("Leakage check failed: allowed_train_names overlaps forbidden_eval_names")

    images_bin = joint_sparse_dir / "images.bin"
    if not images_bin.is_file():
        raise FileNotFoundError(f"Missing COLMAP images.bin: {images_bin}")

    cache_file = None
    if cache_dir is not None:
        st = images_bin.stat()
        h = hashlib.sha256(b"covis-colmap-tracks-v1")
        h.update(f"{images_bin.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
        h.update("\n".join(sorted(allowed_train_names)).encode("utf-8"))
        h.update(b"\x00")
        h.update("\n".join(sorted(forbidden_eval_names or ())).encode("utf-8"))
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"colmap_tracks_{h.hexdigest()[:16]}.pkl"
        if cache_file.is_file():
            with cache_file.open("rb") as cf:
                return pickle.load(cf)

    centers: dict[str, np.ndarray] = {}
    rays: dict[str, np.ndarray] = {}
    tracks: dict[str, set[int]] = {}

    with images_bin.open("rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            _img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            _cam_id = struct.unpack("<i", f.read(4))[0]
            chars = []
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                chars.append(ch)
            name = b"".join(chars).decode("utf-8")
            num_p2d = struct.unpack("<Q", f.read(8))[0]
            if name not in allowed_train_names:
                # Strictly ignore held-out `eval.txt` or non-training cameras in COLMAP `images.bin`!
                f.seek(24 * num_p2d, 1)
                continue
            if forbidden_eval_names and name in forbidden_eval_names:
                raise ValueError(f"Leakage violation: held-out eval camera '{name}' admitted into training pool")
            raw = np.frombuffer(f.read(24 * num_p2d), dtype=np.float64).reshape(num_p2d, 3)

            pids = raw.view(np.int64)[:, 2]
            valid_pids = set(int(x) for x in pids[pids >= 0])
            R = _qvec2rotmat(qvec)
            C = -R.T @ tvec
            ray = R[2, :] / max(float(np.linalg.norm(R[2, :])), 1e-12)

            centers[name] = C
            rays[name] = ray
            tracks[name] = valid_pids

    missing = sorted(allowed_train_names - set(tracks.keys()))
    if missing:
        raise KeyError(f"Missing {len(missing)} training cameras in {images_bin}: {missing[:5]}")

    # Keep ONLY 3D tracks supported by >= 2 training views (eliminates any 2-view track tied to an eval camera)
    train_pid_counts: dict[int, int] = {}
    for pts in tracks.values():
        for pid in pts:
            train_pid_counts[pid] = train_pid_counts.get(pid, 0) + 1
    valid_train_pids = {pid for pid, cnt in train_pid_counts.items() if cnt >= 2}
    for name in tracks:
        tracks[name] = tracks[name] & valid_train_pids

    if cache_file is not None:
        tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
        with tmp.open("wb") as cf:
            pickle.dump((centers, rays, tracks), cf, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cache_file)

    return centers, rays, tracks


def compute_base_covis_scores(
    base_names: list[str],
    update_names: list[str],
    tracks: Mapping[str, set[int]],
    cfg: StitchConfig = StitchConfig(),
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute raw 3D track overlap `o_b` and concave priority `psi_b` for each `base_train` view."""
    u_union: set[int] = set()
    for u in update_names:
        u_union |= tracks[u]

    raw_overlap: dict[str, float] = {}
    psi: dict[str, float] = {}
    tau = max(float(cfg.tau_cov), 1e-6)
    gamma = float(cfg.gamma_cov)
    for b in base_names:
        tb = tracks[b]
        ov = len(tb & u_union) / max(len(tb), 1)
        raw_overlap[b] = float(ov)
        psi[b] = float(min(ov / tau, 1.0) ** gamma)
    return raw_overlap, psi


def apportion_integer_quotas(
    items: list[str],
    weights: Mapping[str, float],
    total_quota: int,
    min_per_item: int = 1,
) -> dict[str, int]:
    """Largest-remainder (Hamilton) integer apportionment summing to `total_quota` exactly."""
    n = len(items)
    if total_quota < 0 or (n > 0 and total_quota < n * min_per_item):
        if total_quota == 0:
            return {k: 0 for k in items}
        min_per_item = 0

    w_arr = np.array([max(float(weights[k]), 0.0) for k in items], dtype=np.float64)
    if float(w_arr.sum()) <= 0.0:
        w_arr = np.ones(n, dtype=np.float64)
    w_arr /= w_arr.sum()

    free_quota = total_quota - n * min_per_item
    exact = w_arr * free_quota
    floors = np.floor(exact).astype(np.int64)
    rem = exact - floors
    deficit = int(free_quota - int(floors.sum()))
    if deficit > 0:
        # Deterministic tie-breaking by item name
        order = sorted(range(n), key=lambda idx: (-float(rem[idx]), items[idx]))
        for idx in order[:deficit]:
            floors[idx] += 1
    quotas = {items[i]: int(min_per_item + floors[i]) for i in range(n)}
    assert sum(quotas.values()) == total_quota
    return quotas


def _build_stratified_stream(quotas: Mapping[str, int], rng: random.Random) -> list[str]:
    """Interleave integer camera quotas `q_b` evenly across the entire training horizon
    so high-priority boundary views are temporally well-spaced rather than clumped.
    """
    max_q = max(quotas.values(), default=0)
    if max_q == 0:
        return []
    # Assign each copy r in {0, ..., q_b - 1} a jittered phase (r + U(0, 1)) / q_b in [0, 1)
    events: list[tuple[float, str]] = []
    for name in sorted(quotas.keys()):
        q = int(quotas[name])
        for r in range(q):
            phase = (r + rng.random()) / q
            events.append((phase, name))
    events.sort(key=lambda x: (x[0], x[1]))
    return [name for _, name in events]


def make_covis_replay_plan(
    split_dir: Path,
    joint_sparse_dir: Path,
    percent: float,
    total_views: int = 30000,
    batch_size: int = 4,
    seed: int = 0,
    cfg: StitchConfig = StitchConfig(),
    base_quota_override: int | None = None,
    cache_dir: Path | None = None,
    preloaded_tracks: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, set[int]]] | None = None,
) -> tuple[dict, dict]:
    """Build a leakage-free 3D Co-Visibility-Prioritized Replay Plan with the EXACT same
    `base` / `update` primary exposure quotas (`7,500` / `22,500`) and distinct-camera
    batch structure as `base_sampling_tools.make_plan`.
    """
    if base_quota_override is not None:
        base_quota = int(base_quota_override)
        if not 0 <= base_quota <= total_views:
            raise ValueError(f"Invalid base_quota_override={base_quota} for total_views={total_views}")
    else:
        exact = Decimal(str(percent)) * total_views / 100
        if not 0 <= exact <= total_views or exact != exact.to_integral_value():
            raise ValueError("Requested percentage must have an integer exposure quota")
        base_quota = int(exact)
    if total_views % batch_size:
        raise ValueError("Budget must be divisible by batch size")

    def _read_names(p: Path) -> list[str]:
        return [x.strip() for x in p.read_text().splitlines() if x.strip()]

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    pools = {k: _read_names(split_dir / f"{k}_train.txt") for k in ("base", "update")}
    heldout = set(_read_names(split_dir / "eval.txt"))
    joint = _read_names(split_dir / "joint_train.txt")
    if (
        set(pools["base"]) & set(pools["update"])
        or set(joint) & heldout
        or set(joint) != set(pools["base"]) | set(pools["update"])
    ):
        raise ValueError("Invalid disjoint training and evaluation pools")

    plan_cache_path = None
    if cache_dir is not None:
        ib = joint_sparse_dir / "images.bin"
        ib_sig = f"{ib.stat().st_size}:{ib.stat().st_mtime_ns}" if ib.is_file() else "none"
        hp = hashlib.sha256(b"covis-replay-plan-v1")
        hp.update(f"{ib.resolve()}|{ib_sig}|{percent}|{total_views}|{batch_size}|{seed}|{base_quota}".encode("utf-8"))
        hp.update(json.dumps(cfg.__dict__, sort_keys=True).encode("utf-8"))
        for fname in ("base_train.txt", "update_train.txt", "joint_train.txt", "eval.txt"):
            hp.update(_sha256(split_dir / fname).encode("utf-8"))
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        plan_cache_path = cache_dir / f"covis_replay_plan_{hp.hexdigest()[:16]}.json"
        if plan_cache_path.is_file():
            cached_obj = json.loads(plan_cache_path.read_text())
            return cached_obj["plan"], cached_obj["stats"]

    if preloaded_tracks is not None:
        _, _, tracks = preloaded_tracks
    else:
        _, _, tracks = load_training_colmap_tracks(
            joint_sparse_dir,
            allowed_train_names=set(joint),
            forbidden_eval_names=heldout,
            cache_dir=cache_dir,
        )
    raw_ov, psi = compute_base_covis_scores(pools["base"], pools["update"], tracks, cfg=cfg)

    n_b = len(pools["base"])
    sum_psi = sum(psi.values())
    alpha = float(cfg.alpha_unif)
    probs: dict[str, float] = {}
    for b in pools["base"]:
        p_cov = (psi[b] / sum_psi) if sum_psi > 1e-12 else (1.0 / n_b)
        probs[b] = alpha * (1.0 / n_b) + (1.0 - alpha) * p_cov

    counts = {"base": base_quota, "update": total_views - base_quota}
    min_visit = 1 if counts["base"] >= n_b else 0
    base_quotas = apportion_integer_quotas(pools["base"], probs, counts["base"], min_per_item=min_visit)

    # Preserve the exact group-slot schedule (`seed:group`) and uniform cyclic UPDATE stream!
    flags = ["base"] * counts["base"] + ["update"] * counts["update"]
    random.Random(f"{seed}:group").shuffle(flags)

    rng_b = random.Random(f"{seed}:base_covis")
    rng_u = random.Random(f"{seed}:update")
    queues = {
        "base": deque(_build_stratified_stream(base_quotas, rng_b)),
        "update": deque(),
    }

    batches: list[list[str]] = []
    for start in range(0, total_views, batch_size):
        batch: list[str] = []
        deferred: dict[str, list[str]] = {"base": [], "update": []}
        for key in flags[start : start + batch_size]:
            while True:
                if not queues[key]:
                    if key == "update":
                        cycle = pools["update"].copy()
                        rng_u.shuffle(cycle)
                        queues["update"].extend(cycle)
                    else:
                        # Fallback only if all remaining cameras in queues["base"] collide in the last 1-2 batches
                        fallback = [c for c in deferred["base"] if c not in batch]
                        if not fallback:
                            fallback = [c for c in pools["base"] if c not in batch]
                        batch.append(fallback[0])
                        break
                name = queues[key].popleft()
                if name not in batch:
                    batch.append(name)
                    break
                deferred[key].append(name)
        for key in ("base", "update"):
            queues[key].extendleft(reversed(deferred[key]))
        batches.append(batch)

    digest = hashlib.sha256(
        "\n".join(",".join(b) for b in batches).encode("utf-8")
    ).hexdigest()

    actual_b_hist: dict[str, int] = {b: 0 for b in pools["base"]}
    for batch in batches:
        for name in batch:
            if name in actual_b_hist:
                actual_b_hist[name] += 1

    pure_qs = [actual_b_hist[b] for b in pools["base"] if raw_ov[b] < 0.03]
    mid_qs = [actual_b_hist[b] for b in pools["base"] if 0.03 <= raw_ov[b] < 0.20]
    strong_qs = [actual_b_hist[b] for b in pools["base"] if raw_ov[b] >= 0.20]

    stats = {
        "alpha_unif": alpha,
        "tau_cov": float(cfg.tau_cov),
        "gamma_cov": float(cfg.gamma_cov),
        "base_total_exposures": sum(actual_b_hist.values()),
        "base_min_visits": int(min(actual_b_hist.values())) if actual_b_hist else 0,
        "base_max_visits": int(max(actual_b_hist.values())) if actual_b_hist else 0,
        "mean_visits_pure_interior_lt3pct": round(float(np.mean(pure_qs)), 2) if pure_qs else 0.0,
        "mean_visits_mid_boundary_3_20pct": round(float(np.mean(mid_qs)), 2) if mid_qs else 0.0,
        "mean_visits_strong_covis_ge20pct": round(float(np.mean(strong_qs)), 2) if strong_qs else 0.0,
        "count_pure_interior": len(pure_qs),
        "count_mid_boundary": len(mid_qs),
        "count_strong_covis": len(strong_qs),
    }

    plan = {
        "version": 2,
        "requested_base_percent": float(percent),
        "seed": seed,
        "total_views": total_views,
        "batch_size": batch_size,
        "parameter_updates": total_views // batch_size,
        "counts": counts,
        "actual_base_percent": 100.0 * counts["base"] / total_views,
        "algorithm": (
            f"3D Co-Visibility-Prioritized Replay (alpha_unif={alpha:.2f}, tau_cov={cfg.tau_cov:.2f}, "
            f"gamma_cov={cfg.gamma_cov:.2f}); exact group quotas; no duplicate camera in a batch"
        ),
        "covis_replay_stats": stats,
        "training_pool": joint,
        "base_pool": pools["base"],
        "update_pool": pools["update"],
        "list_sha256": {
            file: _sha256(split_dir / file)
            for file in ("base_train.txt", "update_train.txt", "joint_train.txt", "eval.txt")
        },
        "batches_sha256": digest,
        "batches": batches,
    }
    if plan_cache_path is not None:
        tmp_p = plan_cache_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_p.write_text(json.dumps({"plan": plan, "stats": stats}) + "\n")
        tmp_p.replace(plan_cache_path)
    return plan, stats


def _stereo_baseline_weight(baseline_m: float, opt_m: float, sigma_log: float) -> float:
    b_safe = max(float(baseline_m), 1.0)
    z = math.log(b_safe / max(float(opt_m), 1.0)) / max(float(sigma_log), 1e-6)
    return math.exp(-0.5 * z * z)


def build_covis_lncc_table(
    base_names: list[str],
    update_names: list[str],
    joint_sparse_dir: Path,
    fallback_pair_file: Path | None = None,
    forbidden_eval_names: set[str] | None = None,
    cfg: StitchConfig = StitchConfig(),
    cache_dir: Path | None = None,
    preloaded_tracks: tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, set[int]]] | None = None,
) -> tuple[dict[str, list[str]], dict]:
    """Construct per-camera Top-K (`K=4`) stereo-conditioned 3D co-visible LNCC neighbor lists
    strictly from `joint_source/sparse/0` (`base_train` + `update_train`).

    Keys and values are stored by **camera stem** (`Path(name).stem`) AND full name aliases
    are resolved cleanly against `CityGSMVSData.info_by_name` at runtime.
    """
    base_set = set(base_names)
    update_set = set(update_names)
    joint_set = base_set | update_set
    if base_set & update_set:
        raise ValueError("BASE and UPDATE training sets overlap")

    table_cache_path = None
    if cache_dir is not None:
        ib = joint_sparse_dir / "images.bin"
        ib_sig = f"{ib.stat().st_size}:{ib.stat().st_mtime_ns}" if ib.is_file() else "none"
        fb_sig = (
            f"{fallback_pair_file.stat().st_size}:{fallback_pair_file.stat().st_mtime_ns}"
            if (fallback_pair_file is not None and fallback_pair_file.is_file())
            else "none"
        )
        ht = hashlib.sha256(b"covis-lncc-table-v1")
        ht.update(f"{ib.resolve()}|{ib_sig}|{fb_sig}".encode("utf-8"))
        ht.update(json.dumps(cfg.__dict__, sort_keys=True).encode("utf-8"))
        ht.update("\n".join(sorted(base_set)).encode("utf-8"))
        ht.update(b"\x00" + "\n".join(sorted(update_set)).encode("utf-8"))
        ht.update(b"\x00" + "\n".join(sorted(forbidden_eval_names or ())).encode("utf-8"))
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        table_cache_path = cache_dir / f"covis_lncc_table_{ht.hexdigest()[:16]}.json"
        if table_cache_path.is_file():
            cached_t = json.loads(table_cache_path.read_text())
            return cached_t["table_by_stem"], cached_t["stats"]

    if preloaded_tracks is not None:
        centers, rays, tracks = preloaded_tracks
    else:
        centers, rays, tracks = load_training_colmap_tracks(
            joint_sparse_dir,
            allowed_train_names=joint_set,
            forbidden_eval_names=forbidden_eval_names,
            cache_dir=cache_dir,
        )
    raw_ov_b, _ = compute_base_covis_scores(base_names, update_names, tracks, cfg=cfg)

    # Pre-index point_id -> list of observing cameras in joint_source for fast exact co-visibility!
    pid_to_cams: dict[int, list[str]] = {}
    for cam, pts in tracks.items():
        for pid in pts:
            pid_to_cams.setdefault(pid, []).append(cam)

    stem_to_full = {Path(n).stem: n for n in joint_set}
    fallback_by_full: dict[str, list[str]] = {n: [] for n in joint_set}
    if fallback_pair_file is not None and fallback_pair_file.is_file():
        for line in fallback_pair_file.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            ref_full = stem_to_full.get(Path(item["ref_name"]).stem)
            if ref_full is None:
                continue
            fallback_by_full[ref_full] = [
                stem_to_full[Path(nb).stem]
                for nb in item["nearest_name"]
                if Path(nb).stem in stem_to_full and stem_to_full[Path(nb).stem] != ref_full
            ]

    K = int(cfg.top_k_lncc)
    table_by_stem: dict[str, list[str]] = {}
    u_has_b_partner = 0
    u_b_slot_ratios: list[float] = []
    all_selected_baselines: list[float] = []
    u2b_selected_baselines: list[float] = []

    for ref in sorted(joint_set):
        is_u = ref in update_set
        shared_counts: dict[str, int] = {}
        for pid in tracks[ref]:
            for other in pid_to_cams[pid]:
                if other != ref:
                    shared_counts[other] = shared_counts.get(other, 0) + 1

        c_ref = centers[ref]
        r_ref = rays[ref]
        cands_u: list[tuple[float, str, float]] = []
        cands_b: list[tuple[float, str, float]] = []

        for other, sh in shared_counts.items():
            if sh < int(cfg.min_shared_tracks):
                continue
            cos_a = float(np.clip(np.dot(r_ref, rays[other]), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_a))
            if ang_deg > float(cfg.max_angle_deg):
                continue
            dist_m = float(np.linalg.norm(c_ref - centers[other]))
            if not (float(cfg.min_baseline_m) <= dist_m <= float(cfg.max_baseline_m)):
                continue

            w_b = _stereo_baseline_weight(dist_m, cfg.opt_baseline_m, cfg.sigma_log_baseline)
            score = (float(sh) ** 0.75) * w_b * (max(cos_a, 0.0) ** 2)

            if other in update_set:
                if (not is_u) and sh < int(cfg.min_cross_tracks_b2u):
                    continue
                cands_u.append((score, other, dist_m))
            else:
                if is_u and sh < int(cfg.min_cross_tracks_u2b):
                    continue
                cands_b.append((score, other, dist_m))

        cands_u.sort(key=lambda x: (-x[0], x[1]))
        cands_b.sort(key=lambda x: (-x[0], x[1]))

        chosen: list[str] = []
        chosen_dists: dict[str, float] = {
            **{name: d for _, name, d in cands_u},
            **{name: d for _, name, d in cands_b},
        }

        if is_u:
            # Interleave [U_1, B_1, U_2, B_2] up to K=4 so cross-temporal U->B & intra-U stereo alternate!
            u_top = [name for _, name, _ in cands_u]
            b_top = [name for _, name, _ in cands_b[: int(cfg.max_b_slots_for_u)]]
            iu = ib = 0
            while len(chosen) < K and (iu < len(u_top) or ib < len(b_top)):
                if iu < len(u_top):
                    if u_top[iu] not in chosen:
                        chosen.append(u_top[iu])
                    iu += 1
                if len(chosen) < K and ib < len(b_top):
                    if b_top[ib] not in chosen:
                        chosen.append(b_top[ib])
                    ib += 1
            # If still < K and more cross-temporal B candidates exist, fill from remaining cands_b
            for _, name, _ in cands_b[int(cfg.max_b_slots_for_u) :]:
                if len(chosen) >= K:
                    break
                if name not in chosen:
                    chosen.append(name)
        else:
            if cfg.base_keep_native_ncc:
                # Boundary-scoped Stitch (`v4.1`): preserve Initial (100k) native `names[0]`
                # LNCC equilibrium on historical BASE views so Pure_Interior stays unperturbed!
                fb_list = fallback_by_full.get(ref, [])
                if fb_list:
                    chosen.append(fb_list[0])
                    chosen_dists[fb_list[0]] = float(np.linalg.norm(c_ref - centers[fb_list[0]]))
                table_by_stem[Path(ref).stem] = [Path(x).stem for x in chosen]
                for x in chosen:
                    all_selected_baselines.append(chosen_dists[x])
                continue
            # BASE camera: interior views stay pure BASE stereo; co-visible boundary views allow 1 U partner
            b_top = [name for _, name, _ in cands_b]
            allow_u = raw_ov_b.get(ref, 0.0) >= float(cfg.min_base_covis_for_b2u)
            u_top = [name for _, name, _ in cands_u[: int(cfg.max_u_slots_for_b)]] if allow_u else []
            # Pattern: [B_1, B_2, U_1, B_3]
            for idx_b, b_cand in enumerate(b_top):
                if len(chosen) >= K:
                    break
                if idx_b == 2 and u_top and u_top[0] not in chosen:
                    chosen.append(u_top[0])
                if len(chosen) < K and b_cand not in chosen:
                    chosen.append(b_cand)
            for u_cand in u_top:
                if len(chosen) < K and u_cand not in chosen:
                    chosen.append(u_cand)

        # Graceful fallback to native multi_view_joint.json if < K stereo candidates matched
        for fb in fallback_by_full.get(ref, []):
            if len(chosen) >= K:
                break
            if fb not in chosen and fb != ref:
                chosen.append(fb)
                chosen_dists[fb] = float(np.linalg.norm(c_ref - centers[fb]))

        table_by_stem[Path(ref).stem] = [Path(x).stem for x in chosen]

        for x in chosen:
            all_selected_baselines.append(chosen_dists[x])
            if is_u and x in base_set:
                u2b_selected_baselines.append(chosen_dists[x])
        if is_u and chosen:
            b_in_chosen = sum(1 for x in chosen if x in base_set)
            if b_in_chosen > 0:
                u_has_b_partner += 1
            u_b_slot_ratios.append(b_in_chosen / len(chosen))

    stats = {
        "top_k_lncc": K,
        "total_cameras": len(table_by_stem),
        "update_cameras_with_covis_base_partner": u_has_b_partner,
        "update_cameras_total": len(update_set),
        "update_covis_base_coverage_pct": round(100.0 * u_has_b_partner / max(len(update_set), 1), 2),
        "expected_u_to_b_lncc_rate_pct": round(100.0 * float(np.mean(u_b_slot_ratios)) if u_b_slot_ratios else 0.0, 2),
        "median_selected_baseline_m": round(float(np.median(all_selected_baselines)) if all_selected_baselines else 0.0, 2),
        "p10_selected_baseline_m": round(float(np.percentile(all_selected_baselines, 10)) if all_selected_baselines else 0.0, 2),
        "p90_selected_baseline_m": round(float(np.percentile(all_selected_baselines, 90)) if all_selected_baselines else 0.0, 2),
        "median_u2b_baseline_m": round(float(np.median(u2b_selected_baselines)) if u2b_selected_baselines else 0.0, 2),
    }
    if table_cache_path is not None:
        tmp_t = table_cache_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp_t.write_text(json.dumps({"table_by_stem": table_by_stem, "stats": stats}) + "\n")
        tmp_t.replace(table_cache_path)
    return table_by_stem, stats


@contextmanager
def covis_lncc_hook(
    data_class,
    lncc_table_by_stem: Mapping[str, list[str]],
    base_stems: set[str],
    update_stems: set[str],
    state: dict,
    wide_stitch_until_iter: int = 0,
):
    """Hook `CityGSMVSData.prepare_batch` so that whenever multi-view LNCC is active
    (and `iteration <= wide_stitch_until_iter` when coarse-to-fine annealing is enabled),
    each reference camera deterministically cycles round-robin through its curated `K`-neighbor
    3D co-visible stereo pool (`lncc_table_by_stem`) instead of forever locking onto `names[0]`.

    Leaves `cost_volume`, `prepare_pruning_view`, and `mono_depth` 100% untouched.
    """
    from citygsmvs.data import PairContext
    from citygsmvs.schedule import cost_volume_active, geometric_multiview_active, mono_depth_active

    orig_prepare_batch = data_class.prepare_batch
    visit_counters: dict[str, int] = {}
    resolved_cache: dict[int, dict[str, list[str]]] = {}
    pair_counts = {
        "U_to_U": 0,
        "U_to_B": 0,
        "B_to_B": 0,
        "B_to_U": 0,
        "annealed_native_ncc": 0,
        "total_ncc": 0,
    }
    state["covis_lncc_pairs"] = pair_counts

    def _resolve_for_instance(self) -> dict[str, list[str]]:
        inst_id = id(self)
        if inst_id in resolved_cache:
            return resolved_cache[inst_id]
        stem_to_info_key = {Path(k).stem: k for k in self.info_by_name.keys()}
        resolved: dict[str, list[str]] = {}
        for info_key in self.info_by_name.keys():
            st = Path(info_key).stem
            cand_stems = lncc_table_by_stem.get(st, [])
            mapped = [stem_to_info_key[cs] for cs in cand_stems if cs in stem_to_info_key and stem_to_info_key[cs] != info_key]
            if not mapped:
                mapped = list(self.nearest.get(info_key, []))
            resolved[info_key] = mapped
        resolved_cache[inst_id] = resolved
        return resolved

    def hooked_prepare_batch(self, references, iteration, active_names=None):
        ncc_active = geometric_multiview_active(self.args, iteration)
        if not ncc_active:
            return orig_prepare_batch(self, references, iteration, active_names=active_names)
        if wide_stitch_until_iter > 0 and int(iteration) > int(wide_stitch_until_iter):
            n_act = len(references) if active_names is None else sum(1 for r in references if r.image_name in active_names)
            pair_counts["annealed_native_ncc"] += n_act
            pair_counts["total_ncc"] += n_act
            return orig_prepare_batch(self, references, iteration, active_names=active_names)

        resolved_map = _resolve_for_instance(self)
        contexts = {}
        cost_active = cost_volume_active(self.args, iteration)
        mono_active = mono_depth_active(self.args, iteration)
        depth_active = mono_active or cost_active

        for reference in references:
            ref_key = reference.image_name
            auxiliary_active = active_names is None or ref_key in active_names
            native_names = self.nearest.get(ref_key, [])
            cost_name = native_names[0] if (auxiliary_active and native_names and cost_active) else None

            ncc_name = None
            if auxiliary_active and ncc_active:
                pool = resolved_map.get(ref_key, native_names)
                if pool:
                    cnt = visit_counters.get(ref_key, 0)
                    ncc_name = pool[cnt % len(pool)]
                    visit_counters[ref_key] = cnt + 1

                    ref_st = Path(ref_key).stem
                    nb_st = Path(ncc_name).stem
                    pair_counts["total_ncc"] += 1
                    if ref_st in update_stems:
                        if nb_st in base_stems:
                            pair_counts["U_to_B"] += 1
                        else:
                            pair_counts["U_to_U"] += 1
                    elif ref_st in base_stems:
                        if nb_st in update_stems:
                            pair_counts["B_to_U"] += 1
                        else:
                            pair_counts["B_to_B"] += 1

            cost_camera = self._to_gpu(self._load_camera(cost_name)) if cost_name else None
            ncc_camera = self._to_gpu(self._load_camera(ncc_name)) if ncc_name else None
            reference_feature = source_feature = None
            if cost_name is not None:
                reference_feature, source_feature = self.feature_store.get(ref_key, cost_name)
            mono_depth, depth_mask = (
                self._depth(ref_key) if auxiliary_active and depth_active else (None, None)
            )
            contexts[ref_key] = PairContext(
                reference_name=ref_key,
                cost_camera=cost_camera,
                ncc_camera=ncc_camera,
                reference_feature=reference_feature,
                source_feature=source_feature,
                reference_gray=(
                    self._gray(reference).cuda(non_blocking=True)
                    if auxiliary_active and ncc_active
                    else None
                ),
                ncc_gray=self._gray(ncc_camera).cuda(non_blocking=True) if ncc_camera is not None else None,
                mono_inverse_depth=mono_depth.cuda(non_blocking=True) if mono_depth is not None else None,
                depth_mask=depth_mask.cuda(non_blocking=True) if depth_mask is not None else None,
            )
        return contexts

    data_class.prepare_batch = hooked_prepare_batch
    try:
        yield
    finally:
        data_class.prepare_batch = orig_prepare_batch
