"""Isolated extension build: never overwrites the installed cpu_adam binary."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys


def load_extension():
    import cpu_adam
    if getattr(cpu_adam, "_clm_runtime_ready", False):
        return cpu_adam._C
    from torch.utils.cpp_extension import load
    root = Path(__file__).resolve().parents[1] / "submodules/cpu-adam/csrc"
    digest = hashlib.sha256(b"clm-runtime-v1")
    for path in sorted(root.glob("*")):
        if path.is_file():
            digest.update(path.read_bytes())
    # Source hash prevents an old binary from being reused after a code change.
    name = "clm_cpu_adam_" + digest.hexdigest()[:12]
    os.environ.setdefault("MAX_JOBS", "1")
    extension = load(name=name, sources=[str(root / n) for n in ("cpu_adam.cpp", "cpu_adam_impl.cpp")],
                     extra_cflags=["-O3", "-std=c++17", "-D__AVX256__", "-march=native",
                                   "-fopenmp", "-D__DISABLE_CUDA__", "-Wno-reorder"],
                     extra_ldflags=["-fopenmp"], with_cuda=False, verbose=False)
    # The shared environment may contain another project's row-LR API. Load the
    # matching Python wrapper as well; never mix the 24-argument installed API
    # with this repository's 20-argument kernel or modify site-packages.
    package = root.parent / "cpu_adam"
    module_name = "_clm_local_cpu_adam"
    spec = importlib.util.spec_from_file_location(module_name, package / "__init__.py",
                                                  submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.modules[module_name + "._C"] = extension
    spec.loader.exec_module(module)
    cpu_adam._C = extension
    cpu_adam.CPUAdam = module.CPUAdam
    cpu_adam.FusedCPUAdam = module.FusedCPUAdam
    cpu_adam._clm_runtime_ready = True
    return extension


def configure(optimizer, mode="inherit", measure=False):
    import cpu_adam
    values = {"inherit": -1, "off": 0, "on": 1}
    cpu_adam._C.set_runtime_options(optimizer.opt_id, values[mode], measure)


def stats(optimizer):
    import cpu_adam
    values = cpu_adam._C.get_runtime_stats(optimizer.opt_id)
    return dict(zip(("cpu_adam_compute_ms", "cpu_adam_signal_wait_ms",
                     "cpu_adam_thread_checks", "cpu_adam_mode_mismatches"), values))
