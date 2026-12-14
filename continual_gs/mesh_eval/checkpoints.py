"""Validate Gaussian snapshots and resumable CLM optimizer checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from EVAL.evaluate_depth import read_names, sha256

TENSORS = {"xyz": 3, "opacity": 1, "scaling": 3, "rotation": 4, "parameters": 48}


def iteration_label(iteration, batch_size):
    if iteration <= 0 or batch_size <= 0:
        raise ValueError("Iteration and batch size must be positive")
    return ((iteration - 1) // batch_size) * batch_size + 1


def training_config(args):
    path = args.model_dir / "args.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text())
    for key, expected in (("source_path", args.source), ("images", args.images),
                          ("eval_image_list", args.split_dir / "eval.txt")):
        if Path(config[key]).resolve() != expected.resolve():
            raise ValueError(f"Evaluation differs from actual training {key}")
    if (not config.get("citygsmvs") or not config.get("eval")
            or config.get("split_mode") != "experiment" or config.get("eval_image_select_mode") != "list"
            or config.get("sh_degree") != 3 or config.get("bsz", 0) <= 0
            or config.get("iterations", 0) < args.iteration):
        raise ValueError("Expected a CityGSMVS SH3 experiment/list run covering the requested milestone")
    if config.get("white_background") or config.get("random_background") or config.get("radius_clip", 0) != 0:
        raise ValueError("This evaluator follows the current fixed black-background/radius_clip=0 recipe")
    for name in ("train.txt", "eval.txt", "split.json"):
        if sha256(args.model_dir / name) != sha256(args.split_dir / name):
            raise ValueError(f"Split changed after training launched: {name}")
    return config


def snapshot_phase(args, config):
    phase = getattr(args, "snapshot_phase", "auto")
    if phase == "auto":
        return ("pre_mutation" if config and args.iteration in config.get("pre_mutation_save_iterations", [])
                else "post_mutation")
    if phase not in ("pre_mutation", "post_mutation"):
        raise ValueError(f"Unknown snapshot phase: {phase}")
    return phase


def inspect_checkpoint(args):
    config = training_config(args)
    label = iteration_label(args.iteration, config["bsz"] if config else 4)
    phase = snapshot_phase(args, config)
    root = "saved_tensors_pre_mutation" if phase == "pre_mutation" else "saved_tensors"
    checkpoint = args.model_dir / root / f"iteration_{label}"
    # Runtime.save() publishes this atomically AFTER all five Gaussian tensors.
    # A directory or xyz.pt alone can exist while parameters.pt is still writing.
    published = (checkpoint / "snapshot.json" if phase == "pre_mutation" else
                 args.model_dir / "citygsmvs" / f"iteration_{label}" / "citygsmvs_state.pt")
    missing = [str(checkpoint / f"{name}.pt") for name in TENSORS
               if not (checkpoint / f"{name}.pt").is_file() or (checkpoint / f"{name}.pt").stat().st_size == 0]
    if not published.is_file() or published.stat().st_size == 0:
        missing.append(str(published))
    if config is None:
        missing.append(str(args.model_dir / "args.json"))
    if missing:
        return checkpoint, label, config, missing, None
    metadata = None
    if phase == "pre_mutation":
        metadata = json.loads(published.read_text())
        if (metadata.get("format_version") != 1 or metadata.get("phase") != phase
                or metadata.get("iteration_label") != label
                or args.iteration not in metadata.get("scheduled_iterations", [])
                or metadata.get("processed_exposures") != label + config["bsz"] - 1):
            raise ValueError("Pre-mutation snapshot manifest has inconsistent phase/iteration")
        for name in TENSORS:
            filename = f"{name}.pt"
            if metadata.get("tensor_bytes", {}).get(filename) != (checkpoint / filename).stat().st_size:
                raise ValueError(f"Pre-mutation snapshot size differs from manifest: {filename}")
    import torch

    count = None
    for name, columns in TENSORS.items():
        value = torch.load(checkpoint / f"{name}.pt", mmap=True, map_location="cpu", weights_only=True)
        if value.ndim != 2 or value.dtype != torch.float32:
            raise ValueError(f"Invalid checkpoint tensor: {name}")
        count = value.shape[0] if count is None else count
        if count <= 0 or tuple(value.shape) != (count, columns):
            raise ValueError(f"Checkpoint tensors have inconsistent counts/shapes: {name}")
    if metadata is not None and metadata.get("gaussian_count") != count:
        raise ValueError("Pre-mutation snapshot Gaussian count differs from manifest")
    return checkpoint, label, config, [], count



# These fields control exports/logging rather than the continued optimization.
OUTPUT_OPTIONS = {
    'model_path', 'log_folder', 'start_checkpoint', 'tensorboard_visualizer',
    'tensorboard_interval', 'tensorboard_views', 'tensorboard_view_mode',
    'test_iterations', 'save_iterations', 'pre_mutation_save_iterations',
    'checkpoint_iterations', 'checkpoint_keep_last', 'num_save_images_during_eval',
    'runtime_timing_interval', 'runtime_timing_momentum_rows',
}

# Explicit numerical runtime intervention allowed for the FTZ/DAZ experiment.
# All optimizer hyperparameters and supervision settings still require equality.
RUNTIME_OVERRIDES = {'cpu_adam_denormal_mode': {'inherit', 'off', 'on'}}


def command_options(tokens):
    result = {}
    key = None
    for token in tokens:
        if token.startswith('--'):
            key = token[2:]
            if key in result:
                raise ValueError(f'Duplicate training option: {token}')
            result[key] = []
        elif key is None:
            raise ValueError(f'Expected a training option, got {token!r}')
        else:
            result[key].append(token)
    return result


def inspect_resume_checkpoint(checkpoint, expected_next, training_options):
    import torch

    checkpoint = Path(checkpoint).resolve()
    path = checkpoint / 'chkpnt.pth'
    if (checkpoint.parent.name != 'checkpoints' or not checkpoint.name.isdigit()
            or not path.is_file()):
        raise ValueError(f'Expected a completed checkpoints/<label>/chkpnt.pth: {checkpoint}')
    config = json.loads((checkpoint.parents[1] / 'args.json').read_text())
    for key, values in command_options(training_options).items():
        if key in RUNTIME_OVERRIDES:
            if len(values) != 1 or values[0] not in RUNTIME_OVERRIDES[key]:
                raise ValueError(f'Invalid runtime override {key}: {values}')
            continue
        if key in OUTPUT_OPTIONS:
            continue
        if key not in config:
            raise ValueError(f'Source run did not record training option {key}')
        original = config[key]
        if isinstance(original, bool):
            value = True if not values else values
        elif isinstance(original, list):
            value = [type(original[0])(v) for v in values] if original else values
        else:
            if len(values) != 1:
                raise ValueError(f'Expected one value for {key}, got {values}')
            value = type(original)(values[0])
        if value != original:
            raise ValueError(f'Resume changes {key}: saved={original!r}, requested={value!r}')
    capture, next_iteration = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    if not isinstance(capture, (tuple, list)) or len(capture) != 12:
        raise ValueError('Expected the 12-field CLM Gaussian/optimizer checkpoint')
    if int(next_iteration) != expected_next:
        raise ValueError(f'Checkpoint next iteration {next_iteration} differs from {expected_next}')
    if capture[10] is None or capture[10].get('format') != 'clm_unified_adam_v1':
        raise ValueError('Checkpoint is missing the mixed CPU/GPU Adam state')
    if not (checkpoint / 'citygsmvs_state.pt').is_file():
        raise ValueError('Checkpoint is missing citygsmvs_state.pt')
    return int(next_iteration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--expected-next', type=int, required=True)
    parser.add_argument('training_options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    options = args.training_options
    if options[:1] == ['--']:
        options = options[1:]
    print(inspect_resume_checkpoint(args.checkpoint, args.expected_next, options))


if __name__ == '__main__':
    main()
