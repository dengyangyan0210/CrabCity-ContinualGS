"""Opt-in short Adam A/B observer. Ordinary training never instantiates it.

CUDA events are read after the training loop's existing batch-end synchronize;
no stage-level synchronization is added. CPU worker time includes signal waits.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from argparse import SUPPRESS


def add_arguments(parser):
    parser.add_argument("--adam_benchmark_config", default=SUPPRESS,
                        help="Audited short-test config from training/clm_gs/adam_ab_benchmark.py")


def validate_arguments(args):
    if not getattr(args, "adam_benchmark_config", ""):
        return
    config = json.loads(Path(args.adam_benchmark_config).read_text())
    expected = (config["warmup_batches"] + config["measure_batches"]) * config["batch_size"]
    checks = {
        "known group": config["group"] in ("A", "B"),
        "native CLM offload": args.clm_offload and not args.naive_offload and not args.no_offload,
        "fixed sampling": bool(args.base_sampling_plan) and not args.locality_aware_sampling,
        "fresh optimizer": bool(args.load_pt_path) and not args.start_checkpoint and not args.auto_start_checkpoint,
        "fixed topology": args.disable_auto_densification and args.densify_until_iter == 0,
        "SH degree 3": args.sh_degree == 3,
        "no early prune": not getattr(args, "early_opacity_prune_iter", 0),
        "no native evaluation/save": args.test_iterations == [-1] and not args.save_iterations
                                      and not args.checkpoint_iterations,
        "no synchronizing/debug observers": not any((args.enable_timer, args.nsys_profile,
            args.trace_cuda_mem, args.reset_each_iter, args.log_cpu_adam_trailing_overhead,
            args.detect_anomaly, args.check_gpu_memory, args.check_cpu_memory)),
        "full parameter updates": not args.stop_update_param,
        "native LR schedule": args.position_lr_max_steps == 30000 and args.lr_scale_mode == "sqrt",
        "fixed budget": args.iterations == expected and args.bsz == config["batch_size"],
        "expected optimizer": args.sparse_adam == (config["group"] == "B"),
        "positive measured budget": config["warmup_batches"] >= 0 and config["measure_batches"] > 0,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Invalid Adam benchmark: " + ", ".join(failed))


def validate_order(order, batch_size):
    if (len(order) != batch_size or any(type(i) is not int for i in order)
            or sorted(order) != list(range(batch_size))):
        raise ValueError(f"Invalid camera permutation: {order}")
    return list(order)


def distribution(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("Empty or non-finite benchmark values")
    ordered = sorted(values)
    at = (len(ordered) - 1) * 0.9
    lo, hi = math.floor(at), math.ceil(at)
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "p90": ordered[lo] + (ordered[hi] - ordered[lo]) * (at - lo)}


class AdamBenchmark:
    def __init__(self, args, gaussians):
        import torch
        self.torch = torch
        self.args = args
        self.config = json.loads(Path(args.adam_benchmark_config).read_text())
        self.plan = json.loads(Path(args.base_sampling_plan).read_text())
        self.camera_names = {name.split(".")[0]: name for name in self.plan["training_pool"]}
        if len(self.camera_names) != len(self.plan["training_pool"]):
            raise ValueError("Camera names collide after native extension stripping")
        self.output = Path(args.model_path)
        self.rows = []
        self.index = -1
        self.initial_points = int(gaussians.get_xyz.shape[0])
        if self.initial_points != self.config["initial_points"]:
            raise ValueError("Loaded checkpoint point count differs from the input audit")
        # numba.pinned_array is uninitialized storage. In particular dense Adam
        # reads the invisible-point bucket before any GPU writes to those rows.
        # Start both groups with explicitly zero gradients outside the window.
        gaussians.parameters_grad_buffer[:self.initial_points].zero_()
        self.initial_health = self.health(gaussians)
        import importlib
        import os
        import platform
        self.runtime = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(args.gpu),
            "torch_num_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "environment": {name: os.environ.get(name) for name in (
                "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES")},
            "gpu_optimizer": type(gaussians.optimizer.gpu_adam).__name__,
            "cpu_optimizer": type(gaussians.optimizer.cpu_adam).__name__, "modules": {}}
        for name in ("cpu_adam", "cpu_adam._C", "clm_kernels", "clm_kernels._C", "gsplat"):
            module = importlib.import_module(name)
            path = Path(module.__file__)
            checksum = hashlib.sha256()
            with path.open("rb") as handle:
                while chunk := handle.read(4 * 1024 * 1024):
                    checksum.update(chunk)
            self.runtime["modules"][name] = {"path": str(path), "sha256": checksum.hexdigest()}
        # Both processes read exactly the same raw images before warmup. This keeps
        # the second process's filesystem cache advantage outside measured batches.
        self.cache_prewarm_bytes = 0
        for name in sorted({name for batch in self.plan["batches"] for name in batch}):
            raw = Path(args.decode_dataset_path) / "dataset_raw" / (name.split(".")[0] + ".raw")
            with raw.open("rb") as handle:
                while chunk := handle.read(4 * 1024 * 1024):
                    self.cache_prewarm_bytes += len(chunk)
        self.replay = None
        if self.config["replay_orders"]:
            replay = json.loads(Path(self.config["replay_orders"]).read_text())
            if (replay["batches_sha256"] != self.plan["batches_sha256"]
                    or len(replay["orders"]) != len(self.plan["batches"])):
                raise ValueError("Camera-order replay uses a different sampling plan")
            self.replay = [validate_order(x, args.bsz) for x in replay["orders"]]
        self.orders = []

    def health(self, gaussians):
        """Full parameter finite check + deterministic small fingerprint, outside timing."""
        from utils.sampling_utils import uniform_row_indices
        torch = self.torch
        digest = hashlib.sha256()
        shapes = []
        with torch.no_grad():
            for tensor in gaussians.all_parameters():
                shapes.append(list(tensor.shape))
                for chunk in tensor.detach().split(131072):
                    if not torch.isfinite(chunk).all().item():
                        raise FloatingPointError("Non-finite Gaussian parameters")
                ids = uniform_row_indices(len(tensor), 256, device=tensor.device)
                sample = tensor.detach()[ids].contiguous().cpu().numpy()
                digest.update(sample.tobytes())
        return {"all_parameters_finite": True, "parameter_shapes": shapes,
                "sample_sha256": digest.hexdigest()}

    def begin_batch(self, iteration):
        self.index += 1
        self.measured = self.index >= self.config["warmup_batches"]
        if self.index == self.config["warmup_batches"]:
            self.torch.cuda.reset_peak_memory_stats()
            self.window_start = time.perf_counter()
        self.row = {"batch_index": self.index, "iteration_label": iteration,
                    "view_exposures_end": iteration + self.args.bsz - 1,
                    "measured": self.measured}
        self.events, self.host_starts = [], {}
        self.worker_error = None
        self.batch_start = time.perf_counter()

    def check_input(self, cameras):
        names = [self.camera_names[c.image_name] for c in cameras]
        if names != self.plan["batches"][self.index]:
            raise ValueError("Actual DataLoader batch differs from immutable view plan")
        self.row["input_views"] = names

    def camera_order(self, native_order):
        native_order = validate_order([int(i) for i in native_order], self.args.bsz)
        order = native_order if self.replay is None else self.replay[self.index]
        self.orders.append(order)
        self.row["processing_order"] = order
        # Both groups still execute native TSP/order computation before this override.
        return order

    def visibility(self, n_points, finish_filters, filters):
        self.row["gaussians"] = n_points
        self.row["visible_union"] = n_points - len(finish_filters[0])
        self.row["visible_per_view"] = [len(f) for f in filters]

    def host_start(self, name):
        self.host_starts[name] = time.perf_counter()

    def host_end(self, name):
        self.row[name] = 1000 * (time.perf_counter() - self.host_starts.pop(name))

    def cuda_start(self, name, stream=None):
        if not self.measured:
            return None
        stream = stream if stream is not None else self.torch.cuda.current_stream()
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        start.record(stream)
        return name, start, end, stream

    def cuda_end(self, token):
        if token is not None:
            name, start, end, stream = token
            end.record(stream)
            self.events.append((name, start, end))

    def cpu_worker(self, function):
        def run(*args):
            start = time.perf_counter()
            try:
                function(*args)
            except BaseException as error:
                self.worker_error = error
            finally:
                self.row["cpu_adam_worker_including_wait_ms"] = 1000 * (time.perf_counter() - start)
        return run

    def check_worker(self):
        if self.worker_error is not None:
            raise RuntimeError("CPU Adam worker failed") from self.worker_error

    def end_batch(self, gaussians, losses):
        # Native loop has synchronized CUDA and joined the CPU worker already.
        end = time.perf_counter()
        self.row["batch_total_ms"] = 1000 * (end - self.batch_start)
        self.window_end = end
        if int(gaussians.get_xyz.shape[0]) != self.initial_points:
            raise ValueError("Topology changed during fixed-topology benchmark")
        self.row["loss_per_view"] = [float(x) for x in losses]
        if not all(math.isfinite(x) for x in self.row["loss_per_view"]):
            raise FloatingPointError("Non-finite training loss")
        self.row["loss_mean"] = statistics.mean(self.row["loss_per_view"])
        for name, start, finish in self.events:
            self.row[name] = self.row.get(name, 0.0) + start.elapsed_time(finish)
        self.rows.append(self.row)
        if (self.index + 1) % 50 == 0:
            print(f"Adam benchmark progress: {self.index + 1}/{len(self.plan['batches'])} batches "
                  f"({'measured' if self.measured else 'warmup'}), loss={self.row['loss_mean']:.6f}", flush=True)

    def finish(self, gaussians):
        if len(self.rows) != len(self.plan["batches"]) or len(self.orders) != len(self.rows):
            raise ValueError("Incomplete benchmark")
        measured = [r for r in self.rows if r["measured"]]
        if len(measured) != self.config["measure_batches"]:
            raise ValueError("Incorrect measured budget")
        seconds = self.window_end - self.window_start
        memory = {"peak_allocated_gib": self.torch.cuda.max_memory_allocated() / 1024**3,
                  "peak_reserved_gib": self.torch.cuda.max_memory_reserved() / 1024**3}
        final_health = self.health(gaussians)
        result = {
            "schema_version": 1, "config": self.config,
            "runtime": self.runtime,
            "batches_sha256": self.plan["batches_sha256"],
            "initial_points": self.initial_points, "final_points": int(gaussians.get_xyz.shape[0]),
            "initial_health": self.initial_health, "final_health": final_health,
            "sampled_parameters_changed": self.initial_health["sample_sha256"] != final_health["sample_sha256"],
            "first_loss_per_view": self.rows[0]["loss_per_view"],
            "measured_batches": len(measured), "measured_wall_seconds": seconds,
            "views_per_second": len(measured) * self.args.bsz / seconds,
            "ms_per_batch_wall": 1000 * seconds / len(measured),
            "stage_statistics": {key: distribution([r[key] for r in measured])
                                 for key in measured[0] if key.endswith("_ms")},
            "visible_union_mean": statistics.mean(r["visible_union"] for r in measured),
            "first_50_measured_loss_mean": statistics.mean(r["loss_mean"] for r in measured[:50]),
            "last_50_measured_loss_mean": statistics.mean(r["loss_mean"] for r in measured[-50:]),
            "memory": memory,
            "cache_prewarm_bytes": self.cache_prewarm_bytes,
            "timing_scope": "Measured native training batches including data loading, CPU/GPU updates, "
                "native batch sync and logging; window includes observer overhead. Excludes initialization, "
                "warmup, final finite check, JSON/CSV export; no pseudo labels, evaluation or model saving.",
            "stage_notes": "Stages overlap and must not be added. CPU worker includes gradient-signal waits; "
                "host join is not pure exposed GPU stall. Join CUDA spans measure stream gaps; CUDA spans "
                "can include stream waits/idle. SH transfer kernels also perform retention copies. "
                "Native synchronizing --enable_timer is disabled in both groups.",
        }
        orders = {"batches_sha256": self.plan["batches_sha256"], "orders": self.orders}
        (self.output / "camera_orders.json").write_text(json.dumps(orders, indent=2) + "\n")
        (self.output / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        columns = sorted(set().union(*(r.keys() for r in self.rows)))
        with (self.output / "batches.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
        (self.output / ".benchmark_complete").touch()
        print(f"Adam {self.config['group']}: {result['ms_per_batch_wall']:.2f} ms/batch, "
              f"{result['views_per_second']:.2f} views/s; results: {self.output}", flush=True)
