"""Fixed Gymnasium inputs for shared-checkpoint method comparisons."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TENSOR_SHAPES = {"xyz.pt": 3, "opacity.pt": 1, "scaling.pt": 3,
                 "rotation.pt": 4, "parameters.pt": 48}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def names(path):
    values = Path(path).read_text().splitlines()
    if not values or len(set(values)) != len(values) or any(Path(n).name != n or not n for n in values):
        raise ValueError(f"Invalid image list: {path}")
    return values


def audit_protocol(source, images, checkpoint, base_model, split_dir):
    import torch

    source, images, checkpoint, base_model, split_dir = map(Path, (source, images, checkpoint, base_model, split_dir))
    protocol_path = split_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if not (base_model / ".done").is_file():
        raise ValueError("BASE training/checkpoint verification is incomplete")
    result = json.loads((base_model / "result.json").read_text())
    if checkpoint.resolve() != Path(protocol["initial_checkpoint"]).resolve() or checkpoint.resolve() != Path(result["checkpoint"]).resolve():
        raise ValueError("The requested BASE is not the fixed protocol checkpoint")
    if source.resolve() != Path(protocol["source"]).resolve() or images.resolve() != Path(protocol["images"]).resolve():
        raise ValueError("Source/images differ from the fixed training protocol")
    hashes = {name: sha(split_dir / name) for name in protocol["list_sha256"]}
    if hashes != protocol["list_sha256"]:
        raise ValueError("Fixed split lists changed")
    splits = {name: names(split_dir / f"{name}.txt") for name in ("base_train", "base_eval", "update_train", "update_eval")}
    all_names = sum(splits.values(), [])
    if len(set(all_names)) != len(all_names):
        raise ValueError("BASE/UPDATE train/test lists overlap")
    if names(split_dir / "eval.txt") != splits["base_eval"]+splits["update_eval"]:
        raise ValueError("Combined test list differs")
    if names(split_dir / "joint_train.txt") != splits["base_train"]+splits["update_train"]:
        # Ordering is not relevant to random sampling; membership must be exact.
        if set(names(split_dir / "joint_train.txt")) != set(splits["base_train"]+splits["update_train"]):
            raise ValueError("Combined training membership differs")
    for key, values in splits.items():
        if len(values) != protocol[key+"_count"]:
            raise ValueError(f"Split count differs: {key}")
    source_hashes = {name: sha(source / "sparse/0" / name) for name in protocol["source_sha256"]}
    if source_hashes != protocol["source_sha256"]:
        raise ValueError("Registered source geometry/cameras changed")
    sys.path.insert(0, str(ROOT / "preprocess/lidar_GT"))
    from continual_gs.utils.lidar_sfm import read_views
    views = {v["name"]: v for v in read_views(source / "sparse/0", images)}
    if not set(all_names) <= set(views):
        raise ValueError("Missing registered cameras")
    sizes = {(views[n]["width"], views[n]["height"]) for n in all_names}
    if sizes != {tuple(protocol["image_size"])}:
        raise ValueError(f"Image sizes differ: {sizes}")
    count = result["gaussian_count"]
    checkpoint_hashes = {}
    for filename, width in TENSOR_SHAPES.items():
        tensor = torch.load(checkpoint / filename, map_location="cpu", weights_only=True, mmap=True)
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != (count, width):
            raise ValueError(f"Incorrect BASE tensor shape or dtype: {filename}")
        checkpoint_hashes[filename] = sha(checkpoint / filename)
    audit = {"status": "ready", "checkpoint": str(checkpoint.resolve()),
             "checkpoint_sha256": checkpoint_hashes, "gaussian_count": count,
             "protocol_sha256": sha(protocol_path), "list_sha256": hashes,
             "source_sha256": source_hashes, "counts": {k: len(v) for k, v in splits.items()},
             "image_size": protocol["image_size"], "sfm_or_ba_launched": False,
             "optimizer_state": "new Adam state; BASE tensors contain weights only"}
    return audit, views, splits


def camera_extent(views, names):
    centers = np.stack([np.linalg.inv(views[n]["T_w2c"])[:3, 3] for n in names])
    return float(np.linalg.norm(centers-centers.mean(0), axis=1).max()*1.1)


def load_raw_tensors(checkpoint, device):
    """Preserve raw logits/log-scales/quaternions and basis-major RGB SH."""
    import torch

    mapping = {"xyz.pt": "means", "scaling.pt": "scales", "rotation.pt": "quats", "opacity.pt": "opacities"}
    raw, checks = {}, {}
    for filename, key in mapping.items():
        tensor = torch.load(Path(checkpoint)/filename, map_location="cpu", mmap=True, weights_only=True)
        value = tensor.squeeze(-1) if key == "opacities" else tensor
        raw[key] = value.to(device).contiguous()
        for start in range(0, len(tensor), 262144):
            if not torch.isfinite(value[start:start+262144]).all():
                raise ValueError(f"Nonfinite BASE tensor: {filename}")
            if not torch.equal(raw[key][start:start+262144].cpu(), value[start:start+262144]):
                raise ValueError(f"BASE import changed raw values: {filename}")
        checks[filename] = True
    tensor = torch.load(Path(checkpoint)/"parameters.pt", map_location="cpu", mmap=True, weights_only=True)
    for key, values in (("sh0", tensor[:, :3].reshape(-1, 1, 3)), ("shN", tensor[:, 3:].reshape(-1, 15, 3))):
        raw[key] = values.to(device).contiguous()
        for start in range(0, len(tensor), 262144):
            if not torch.isfinite(values[start:start+262144]).all() or not torch.equal(raw[key][start:start+262144].cpu(), values[start:start+262144]):
                raise ValueError(f"Nonfinite or changed imported SH: {key}")
    checks["parameters.pt"] = True
    return raw, checks


def save_raw_tensors(raw, checkpoint):
    import torch

    checkpoint = Path(checkpoint)
    checkpoint.mkdir(parents=True, exist_ok=False)
    for filename, key in (("xyz.pt", "means"), ("scaling.pt", "scales"), ("rotation.pt", "quats"), ("opacity.pt", "opacities")):
        value = raw[key].detach().cpu()
        if key == "opacities":
            value = value[:, None]
        torch.save(value.contiguous(), checkpoint / filename)
    sh = torch.cat([raw["sh0"].detach().cpu().flatten(1), raw["shN"].detach().cpu().flatten(1)], dim=1)
    torch.save(sh, checkpoint / "parameters.pt")
