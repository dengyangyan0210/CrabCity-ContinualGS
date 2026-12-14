"""Sampled runtime observer. CUDA events are read after the existing batch sync.

CPU update time excludes gradient-signal waits. CUDA spans may include waits;
stages overlap and must not be summed. Momentum checks use IEEE-754 integer bits.
"""
from argparse import SUPPRESS
import json
from pathlib import Path
import time
import warnings

import torch
from utils import cpu_adam_runtime
from utils.sampling_utils import uniform_row_indices


def add_arguments(parser):
    group = parser.add_argument_group("CLM runtime diagnostics")
    group.add_argument("--cpu_adam_denormal_mode", choices=("inherit", "off", "on"), default=SUPPRESS)
    group.add_argument("--runtime_diagnostics_interval", type=int, default=SUPPRESS,
                       help="Sample one batch per this many view exposures (0 disables)")
    group.add_argument("--runtime_momentum_sample_rows", type=int, default=SUPPRESS)
    group.add_argument("--skip_final_opacity_reset", action="store_true", default=SUPPRESS)


def validate_arguments(args):
    interval = getattr(args, "runtime_diagnostics_interval", 0)
    if interval < 0 or getattr(args, "runtime_momentum_sample_rows", 8192) <= 0:
        raise ValueError("Invalid runtime diagnostics interval/sample size")
    enabled = interval > 0 or getattr(args, "cpu_adam_denormal_mode", "inherit") != "inherit"
    if enabled and not args.clm_offload:
        raise ValueError("CPU runtime controls currently require --clm_offload")
    if enabled and getattr(args, "adam_benchmark_config", ""):
        raise ValueError("Use separate runs for the legacy Adam benchmark and runtime diagnostics")


def momentum_sample(optimizer, parameter, count):
    state = optimizer.state.get(parameter, {})
    result = {}
    for key in ("exp_avg", "exp_avg_sq"):
        tensor = state.get(key)
        if tensor is None or not len(tensor):
            continue
        ids = uniform_row_indices(len(tensor), count, device=tensor.device)
        sample = tensor.detach()[ids].contiguous()
        bits = sample.view(torch.int32).bitwise_and(0x7fffffff)
        subnormal = (bits > 0) & (bits < 0x00800000)
        result[key] = dict(rows=len(ids), coefficients=sample.numel(),
                           subnormal_count=int(subnormal.sum()),
                           subnormal_fraction=float(subnormal.double().mean()),
                           zero_fraction=float((bits == 0).double().mean()),
                           nonfinite_count=int((bits >= 0x7f800000).sum()))
    return result


class RuntimeDiagnostics:
    def __init__(self, args):
        self.args = args
        self.interval = args.runtime_diagnostics_interval
        self.path = Path(args.model_path) / "runtime_diagnostics.jsonl"
        self.active = False

    def begin_batch(self, iteration):
        self.row = dict(iteration=iteration, batch_size=self.args.bsz,
                        denormal_mode=getattr(self.args, "cpu_adam_denormal_mode", "inherit"))
        for name in ("test_iterations", "save_iterations", "checkpoint_iterations"):
            self.row[name + "_due"] = any(iteration <= step < iteration+self.args.bsz
                                                for step in getattr(self.args, name, []))
        self.row['schedule_boundaries'] = {
            name: getattr(self.args, name) for name in
            ('densify_until_iter', 'geometry_scale_start', 'geometry_scale_switch',
             'geometry_normal_start', 'geometry_mono_start', 'geometry_mono_end')
            if hasattr(self.args, name) and iteration <= getattr(self.args, name) < iteration+self.args.bsz
        }
        reset_interval = getattr(self.args, 'opacity_reset_interval', 0)
        self.row['opacity_reset_due'] = bool(
            reset_interval > 0 and not getattr(self.args, 'disable_auto_densification', False)
            and iteration <= getattr(self.args, 'densify_until_iter', 0)
            and ((iteration+reset_interval-1)//reset_interval)*reset_interval < iteration+self.args.bsz)
        self.active = (iteration == 1 or (iteration-1) % self.interval < self.args.bsz
                       or bool(self.row['schedule_boundaries']) or self.row['opacity_reset_due']
                       or any(self.row[name+'_due'] for name in
                              ('test_iterations','save_iterations','checkpoint_iterations')))
        self.events, self.host_starts = [], {}
        self.worker_error = None
        self.batch_start = time.perf_counter()

    def camera_order(self, order):
        return order

    def visibility(self, n_points, finish_filters, filters):
        if self.active:
            self.row.update(gaussians=n_points, visible_union=n_points-len(finish_filters[0]),
                            visible_per_view=[len(f) for f in filters])

    def host_start(self, name):
        if self.active:
            self.host_starts[name] = time.perf_counter()

    def host_end(self, name):
        if self.active:
            self.row[name] = 1000*(time.perf_counter()-self.host_starts.pop(name))

    def cuda_start(self, name, stream=None):
        if not self.active:
            return None
        stream = stream if stream is not None else torch.cuda.current_stream()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record(stream)
        return name, start, end, stream

    def cuda_end(self, token):
        if token is not None:
            name, start, end, stream = token
            end.record(stream)
            self.events.append((name, start, end))

    def cpu_worker(self, function):
        def run(*args):
            optimizer = args[4]
            start = time.perf_counter()
            try:
                cpu_adam_runtime.configure(optimizer, self.row["denormal_mode"], self.active)
                function(*args)
                if self.active:
                    self.row.update(cpu_adam_runtime.stats(optimizer))
            except BaseException as error:
                self.worker_error = error
            finally:
                if self.active:
                    self.row["cpu_adam_worker_including_wait_ms"] = 1000*(time.perf_counter()-start)
        return run

    def check_worker(self):
        if self.worker_error is not None:
            raise RuntimeError("CPU Adam worker failed") from self.worker_error

    def end_batch(self, gaussians, losses):
        if not self.active:
            return
        # Both streams have already synchronized and the CPU worker has joined.
        self.row["batch_total_ms"] = 1000*(time.perf_counter()-self.batch_start)
        self.row["gaussians_after"] = len(gaussians._parameters)
        for name, start, end in self.events:
            self.row[name] = self.row.get(name, 0.) + start.elapsed_time(end)
        start = time.perf_counter()
        try:
            self.row["moments"] = momentum_sample(
                gaussians.optimizer.cpu_adam, gaussians._parameters,
                getattr(self.args, "runtime_momentum_sample_rows", 8192))
        except Exception as error:
            # Sampling is an observer: report a failed sample explicitly without
            # discarding a completed training batch. Worker/mode checks still fail.
            self.row["momentum_sample_error"] = dict(type=type(error).__name__, message=str(error))
            warnings.warn(f"Momentum sampling failed at iteration {self.row['iteration']}; "
                          f"training continues: {type(error).__name__}: {error}", RuntimeWarning)
        self.row["momentum_observer_ms"] = 1000*(time.perf_counter()-start)
        self.row["loss_per_view"] = [float(v) for v in losses]
        if self.row.get("cpu_adam_mode_mismatches", 0):
            raise RuntimeError("FTZ/DAZ mode did not reach every CPU Adam worker")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(self.row, allow_nan=False) + "\n")


def initialize(args):
    """Call before constructing any CPU optimizers, including checkpoint restore."""
    if (getattr(args, "runtime_diagnostics_interval", 0) > 0
            or getattr(args, "cpu_adam_denormal_mode", "inherit") != "inherit"):
        extension = cpu_adam_runtime.load_extension()
        print(f"CPU Adam runtime extension: {extension.__file__}", flush=True)


def attach(args, gaussians):
    enabled = (getattr(args, "runtime_diagnostics_interval", 0) > 0
               or getattr(args, "cpu_adam_denormal_mode", "inherit") != "inherit")
    if enabled:
        cpu_adam_runtime.configure(gaussians.optimizer.cpu_adam,
                                   getattr(args, "cpu_adam_denormal_mode", "inherit"))
    if getattr(args, "runtime_diagnostics_interval", 0) > 0:
        observer = RuntimeDiagnostics(args)
        args._runtime_diagnostics = observer
        return observer
    return None
