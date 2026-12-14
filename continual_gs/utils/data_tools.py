#!/usr/bin/env python3
"""Prepare BASE split lists or check trained tensors; never launch training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct


def read_images(path):
    """Read COLMAP image headers, skipping the large observation arrays."""
    images = {}
    with path.open("rb") as handle:
        count, = struct.unpack("<Q", handle.read(8))
        for _ in range(count):
            record = struct.unpack("<i7di", handle.read(64))
            raw_name = bytearray()
            while (byte := handle.read(1)) != b"\0":
                if not byte:
                    raise EOFError(f"Truncated COLMAP model: {path}")
                raw_name.extend(byte)
            name = raw_name.decode("utf-8")
            observations, = struct.unpack("<Q", handle.read(8))
            handle.seek(observations * 24, os.SEEK_CUR)
            images[name] = record
        if handle.tell() != path.stat().st_size or len(images) != count:
            raise ValueError(f"Invalid COLMAP model or duplicate names: {path}")
    if len({record[0] for record in images.values()}) != count:
        raise ValueError(f"Duplicate COLMAP image IDs: {path}")
    return images


def read_names(path):
    names = path.read_text().splitlines()
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Empty list or duplicate image names: {path}")
    if any(not name or Path(name).name != name for name in names):
        raise ValueError(f"Expected image basenames without blank lines: {path}")
    return names


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_stable(path, content):
    """Allow identical preparation reruns, but never silently replace a split."""
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Existing preparation differs; use a new split_dir: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)


def prepare(args):
    from PIL import Image

    source = args.source
    package = args.package
    sparse = source / "sparse/0"
    required = [sparse / name for name in
                ("cameras.bin", "images.bin", "points3D.bin", "points3D.ply")]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    base = read_names(package / "manifests/base.txt")
    update = set(read_names(package / "manifests/update_all.txt"))
    images = read_images(sparse / "images.bin")
    if set(base) != set(images) or set(base) & update:
        raise ValueError("BASE sparse model must match base.txt exactly and exclude UPDATE")
    aligned = read_images(package / "dataset/aligned_source/sparse/0/images.bin")
    if any(images[name] != aligned.get(name) for name in base):
        raise ValueError("BASE IDs, poses or camera IDs differ from the aligned package")
    ordered = sorted(base, key=lambda name: images[name][0])
    ratio = args.eval_ratio
    if not 0 < ratio < 1:
        raise ValueError("eval_ratio must be between 0 and 1")
    eval_step = len(ordered) // math.ceil(ratio * len(ordered))
    if eval_step < 2:
        raise ValueError("Ratio formula leaves no usable training split")
    evaluation = ordered[::eval_step]
    eval_set = set(evaluation)
    train = [name for name in ordered if name not in eval_set]
    dimensions = set()
    for name in ordered:
        with Image.open(args.images / name) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected RGB image: {name}")
            dimensions.add(image.size)
    if len(dimensions) != 1:
        raise ValueError("CLM-GS crops mixed image sizes; expected uniform BASE resolution")
    width, height = next(iter(dimensions))
    check_decoded_cache(args.decoded_dir, ordered, width * height * 3)
    split_dir = args.split_dir
    if args.train_list != split_dir / "train.txt" or args.eval_list != split_dir / "eval.txt":
        raise ValueError("TRAIN_LIST/EVAL_LIST must be train.txt/eval.txt within SPLIT_DIR")
    lists = {"base_ordered.txt": ordered, "train.txt": train, "eval.txt": evaluation}
    hashes = {}
    for filename, names in lists.items():
        content = ("\n".join(names) + "\n").encode()
        write_stable(split_dir / filename, content)
        hashes[filename] = hashlib.sha256(content).hexdigest()
    report = {
        "source": str(source), "package": str(package),
        "ordering": "COLMAP image_id ascending, filtered to manifests/base.txt",
        "formula": "eval_step = N // ceil(eval_ratio * N); eval_indices = range(0, N, eval_step)",
        "eval_ratio": ratio, "eval_step": eval_step,
        "base_count": len(ordered), "train_count": len(train),
        "eval_count": len(evaluation), "actual_eval_ratio": len(evaluation) / len(ordered),
        "image_size": [width, height], "update_overlap": 0,
        "aligned_base_image_headers_identical": True,
        "list_sha256": hashes,
        "source_sha256": {path.name: sha256(path) for path in required},
    }
    write_stable(split_dir / "split.json", (json.dumps(report, indent=2) + "\n").encode())
    return report


def check_decoded_cache(decoded_dir, names, expected_bytes):
    raw_dir = decoded_dir / "dataset_raw"
    if not raw_dir.exists():
        return
    for name in names:
        raw_path = raw_dir / (name.split(".")[0] + ".raw")
        if not raw_path.is_file() or raw_path.stat().st_size != expected_bytes:
            raise ValueError(f"Incomplete decoded cache: {raw_path}; use a new decoded_dir")


def verify_output(args):
    import torch

    checkpoint = args.tensor_dir / f"iteration_{args.final_iteration}"
    if (args.model_dir / "saved_tensors").resolve() != args.tensor_dir.resolve():
        raise ValueError("Model saved_tensors does not point to the requested tensor directory")
    shapes = {"xyz": 3, "opacity": 1, "scaling": 3, "rotation": 4,
              "parameters": 3 * (args.sh_degree + 1) ** 2}
    count = None
    torch.set_num_threads(4)
    for name, columns in shapes.items():
        tensor = torch.load(checkpoint / f"{name}.pt", map_location="cpu",
                            mmap=True, weights_only=True)
        if count is None:
            count = tensor.shape[0]
        if count <= 0 or tuple(tensor.shape) != (count, columns) or tensor.dtype != torch.float32:
            raise ValueError(f"Invalid tensor: {name} {tensor.shape} {tensor.dtype}")
        for chunk in tensor.split(262144):
            if not torch.isfinite(chunk).all().item():
                raise ValueError(f"Non-finite values in {name}.pt")
    log = (args.model_dir / "python.log").read_text()
    match = re.search(rf"\[ITER {args.final_iteration}\] Evaluating test: L1 (\S+) PSNR (\S+)", log)
    if not match or not all(math.isfinite(float(v)) for v in match.groups()):
        raise ValueError("Missing finite final test metrics in python.log")
    return {"checkpoint": str(checkpoint), "gaussian_count": count,
            "final_iteration_label": args.final_iteration,
            "test_l1": float(match[1]), "test_psnr": float(match[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Validate data and write the explicit split lists")
    for name in ("source", "package", "images", "split-dir", "train-list", "eval-list", "decoded-dir"):
        preparation.add_argument("--" + name, type=Path, required=True)
    preparation.add_argument("--eval-ratio", type=float, required=True)
    verification = commands.add_parser("verify", help="Check final tensors and native test metrics on CPU")
    for name in ("model-dir", "tensor-dir", "split-dir"):
        verification.add_argument("--" + name, type=Path, required=True)
    verification.add_argument("--final-iteration", type=int, required=True)
    verification.add_argument("--sh-degree", type=int, required=True)
    verification.add_argument("--wall-seconds", type=float, required=True)
    verification.add_argument("--gpu", type=int, required=True)
    cli = parser.parse_args()
    if cli.command == "prepare":
        report = prepare(cli)
        print(f"BASE {report['base_count']}: train={report['train_count']}, "
              f"eval={report['eval_count']}, eval_step={report['eval_step']}")
        return
    result = verify_output(cli)
    report = json.loads((cli.split_dir / "split.json").read_text())
    result.update(training_wall_seconds=cli.wall_seconds, physical_gpu=cli.gpu,
                  train_count=report["train_count"], eval_count=report["eval_count"],
                  split_manifest=str(cli.split_dir / "split.json"))
    (cli.model_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (cli.model_dir / ".done").touch()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
