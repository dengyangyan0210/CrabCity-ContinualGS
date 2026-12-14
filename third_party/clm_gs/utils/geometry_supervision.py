"""CityGSMVS scale, differentiable normal, and monocular inverse-depth losses.

Only stock gsplat rasterization is required. Geometry shares the RGB projection
and tile intersections; no cost volume, learned network, or new CUDA kernel.
"""
from __future__ import annotations

from collections import OrderedDict
from argparse import SUPPRESS
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


DEFAULTS = dict(
    geometry_supervision=False,
    geometry_disable_scale=False, geometry_disable_normal=False, geometry_disable_mono=False,
    geometry_scale_start=0, geometry_scale_switch=20_000,
    geometry_scale_weight_init=10., geometry_scale_weight_final=4.,
    geometry_normal_start=10_000, geometry_normal_weight=0.015,
    geometry_mono_start=10_000, geometry_mono_end=15_000,
    geometry_depth_weight_init=0.5, geometry_depth_weight_final=0.01,
    geometry_depth_weight_steps=30_000, geometry_depth_dir="",
    geometry_depth_scale_file="", geometry_mask_dir="", geometry_depth_cache_size=32,
    geometry_length_scale=1., geometry_scale_floor_ratio=0., geometry_depth_weight_origin=0,
)


def add_arguments(parser):
    # Match existing optional extensions: legacy args.json/replay contracts keep
    # exactly their previous fields when this feature has not been requested.
    group = parser.add_argument_group("Single-view geometry supervision")
    for name, value in DEFAULTS.items():
        options = dict(default=SUPPRESS)
        if isinstance(value, bool):
            options["action"] = "store_true"
        else:
            options["type"] = type(value)
        group.add_argument("--" + name, **options)


def validate_arguments(args):
    if not getattr(args, "geometry_supervision", False):
        if any(name in vars(args) for name in DEFAULTS):
            raise ValueError("Geometry arguments require --geometry_supervision")
        return
    for name, value in DEFAULTS.items():
        if not hasattr(args, name):
            setattr(args, name, value)
    for name in ("geometry_scale_weight_init", "geometry_scale_weight_final",
                 "geometry_normal_weight", "geometry_depth_weight_init",
                 "geometry_depth_weight_final"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be finite and nonnegative")
    for name in ("geometry_scale_start", "geometry_scale_switch",
                 "geometry_normal_start", "geometry_mono_start"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name} must be nonnegative")
    if args.geometry_mono_end <= args.geometry_mono_start:
        raise ValueError("geometry_mono_end must exceed geometry_mono_start")
    if args.geometry_depth_weight_steps <= 0 or args.geometry_depth_cache_size < 0:
        raise ValueError("Depth decay steps must be positive; cache size must be nonnegative")
    endpoints = args.geometry_depth_weight_init, args.geometry_depth_weight_final
    if (endpoints[0] == 0) != (endpoints[1] == 0):
        raise ValueError("Depth weight endpoints must both be positive, or both zero to disable")
    if not math.isfinite(args.geometry_length_scale) or args.geometry_length_scale < 0:
        raise ValueError("geometry_length_scale must be positive, or 0 for scene radius")
    if not 0 <= args.geometry_scale_floor_ratio < 1 or args.geometry_depth_weight_origin < 0:
        raise ValueError("Invalid geometry floor ratio/weight origin")


def camera_rays(camera, intrinsic, height, width):
    y, x = torch.meshgrid(
        torch.arange(height, device=intrinsic.device, dtype=intrinsic.dtype),
        torch.arange(width, device=intrinsic.device, dtype=intrinsic.dtype), indexing="ij",
    )
    return torch.stack(((x - intrinsic[0, 2]) / intrinsic[0, 0],
                        (y - intrinsic[1, 2]) / intrinsic[1, 1], torch.ones_like(x)), -1)


def quaternion_to_matrix(quaternions):
    w, x, y, z = F.normalize(quaternions, dim=-1).unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), -1).reshape(-1, 3, 3)


def plane_maps(means, scales, rotations, opacities, camera, intrinsic,
               means2d, conics, offsets, flatten_ids, width, height, tile_size, length_scale=1.):
    from gsplat import rasterize_to_pixels

    rotation = quaternion_to_matrix(rotations)
    axis = scales.argmin(-1)[:, None, None].expand(-1, 3, 1)
    normal = rotation.gather(2, axis).squeeze(-1)
    view = camera.world_view_transform
    center = torch.linalg.inv(view.T)[:3, 3]
    sign = torch.where((normal * (center - means)).sum(-1, keepdim=True) < 0, -1., 1.)
    normal = (normal * sign) @ view[:3, :3]
    points = means @ view[:3, :3] + view[3, :3]
    distance = (normal * points).sum(-1, keepdim=True).abs()
    channels = torch.cat((normal, torch.ones_like(distance), distance), -1)[None]
    maps, _ = rasterize_to_pixels(
        means2d=means2d, conics=conics, colors=channels,
        opacities=opacities.squeeze(-1)[None], image_width=width, image_height=height,
        tile_size=tile_size, isect_offsets=offsets, flatten_ids=flatten_ids,
        backgrounds=means.new_zeros((1, 5)),
    )
    maps = maps[0].permute(2, 0, 1)
    normal, alpha, distance = maps[:3], maps[3:4], maps[4:5]
    rays = camera_rays(camera, intrinsic, height, width)
    denominator = -(normal * rays.permute(2, 0, 1)).sum(0, keepdim=True)
    valid = (torch.isfinite(distance) & torch.isfinite(denominator) & (alpha > 1e-4)
             & (distance > 0) & (denominator.abs() > 1e-6))
    candidate = distance / torch.where(valid, denominator, torch.ones_like(denominator))
    valid = valid & torch.isfinite(candidate) & (candidate > 1e-4 * length_scale)
    depth = torch.where(valid, candidate, torch.zeros_like(candidate))
    return dict(plane_depth=depth, depth_valid=valid.detach(), rendered_normal=normal,
                rendered_alpha=alpha, rays=rays)


def normal_consistency(package, image, length_scale=1.):
    """Both normals retain gradients. Require a valid central-difference stencil."""
    depth, rays = package["plane_depth"], package["rays"]
    if min(depth.shape[-2:]) < 3:
        return depth.sum() * 0
    points = rays * (depth[0, ..., None] / length_scale)
    cross = torch.cross(points[1:-1, 2:] - points[1:-1, :-2],
                        points[:-2, 1:-1] - points[2:, 1:-1], dim=-1)
    normal = F.normalize(cross, dim=-1).permute(2, 0, 1)
    normal = normal * package["rendered_alpha"][:, 1:-1, 1:-1].detach()
    gradient_x = (image[:, 1:-1, 2:] - image[:, 1:-1, :-2]).abs().mean(0)
    gradient_y = (image[:, 2:, 1:-1] - image[:, :-2, 1:-1]).abs().mean(0)
    edge = torch.maximum(gradient_x, gradient_y)
    edge = (edge - edge.min()) / (edge.max() - edge.min()).clamp_min(1e-8)
    weight = (1 - edge).clamp(0, 1).detach().square()
    valid = package["depth_valid"][0]
    stencil = (valid[1:-1, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
               & valid[:-2, 1:-1] & valid[2:, 1:-1]
               & (cross.detach().norm(dim=-1) > 1e-8))
    error = (normal - package["rendered_normal"][:, 1:-1, 1:-1]).abs().sum(0)
    # Full-image normalization retains the original CityGSMVS loss scale.
    return torch.where(stencil, weight * error, torch.zeros_like(error)).sum() / valid.numel()


def inverse_depth_l1(package, target, mask):
    depth = package["plane_depth"]
    valid = package["depth_valid"] & mask & torch.isfinite(target) & (target > 0)
    safe_depth = torch.where(valid, depth, torch.ones_like(depth))
    error = (safe_depth.reciprocal() - torch.where(valid, target, torch.zeros_like(target))).abs()
    return torch.where(valid, error, torch.zeros_like(error)).sum() / valid.sum().clamp_min(1)


class InverseDepthStore:
    """Bounded CPU LRU; inputs are inverse camera-Z in the COLMAP world units."""
    def __init__(self, args, cameras_info):
        def source_path(value):
            path = Path(value).expanduser()
            return path if path.is_absolute() else Path(args.source_path) / path

        if not args.geometry_depth_dir:
            raise ValueError("Monocular supervision requires --geometry_depth_dir (aligned inverse depth)")
        self.root = source_path(args.geometry_depth_dir)
        self.mask_root = source_path(args.geometry_mask_dir) if args.geometry_mask_dir else None
        scale_path = args.geometry_depth_scale_file
        default_scale = Path(args.source_path) / "sparse/0/depth_params.json"
        self.params = json.loads(source_path(scale_path).read_text()) if scale_path else (
            json.loads(default_scale.read_text()) if default_scale.is_file() else None)
        if self.params is not None and not isinstance(self.params, dict):
            raise ValueError("Depth scale JSON must map image names to scale/offset objects")
        self.paths, self.affines = {}, {}
        for info in cameras_info:
            filename = Path(info.image_path).name
            stem = Path(filename).stem
            candidates = [self.root / (filename + ".npy"), self.root / (stem + ".npy"),
                          self.root / (stem + ".png")]
            path = next((path for path in candidates if path.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Missing monocular inverse depth for {filename} in {self.root}")
            affine = (1., 0.)
            if self.params is not None:
                entry = next((self.params[key] for key in (filename, stem, info.image_name)
                              if key in self.params), None)
                if not isinstance(entry, dict) or "scale" not in entry:
                    raise ValueError(f"Missing inverse-depth scale parameters for {filename}")
                affine = float(entry["scale"]), float(entry.get("offset", 0.))
                if not all(map(math.isfinite, affine)) or affine[0] <= 0:
                    raise ValueError(f"Invalid inverse-depth scale/offset for {filename}")
            mask = self.mask_root / (stem + ".png") if self.mask_root else None
            if mask is not None and not mask.is_file():
                raise FileNotFoundError(f"Missing depth mask: {mask}")
            if info.image_name in self.paths:
                raise ValueError(f"Ambiguous training image name: {info.image_name}")
            self.paths[info.image_name] = path, mask
            self.affines[info.image_name] = affine
        self.capacity = args.geometry_depth_cache_size
        self.cache = OrderedDict()

    def get(self, name, height, width, device):
        key = name, height, width
        if key in self.cache:
            value = self.cache.pop(key)
            self.cache[key] = value
        else:
            path, mask_path = self.paths[name]
            if path.suffix == ".npy":
                data = np.load(path, allow_pickle=False).astype(np.float32)
            else:
                with Image.open(path) as image:
                    raw = np.array(image)
                if raw.dtype not in (np.uint16, np.int32) or raw.ndim != 2:
                    raise ValueError(f"Expected a 16-bit inverse-depth PNG: {path}")
                data = raw.astype(np.float32) / 65536.
            if data.ndim == 3 and data.shape[0] == 1:
                data = data[0]
            elif data.ndim == 3 and data.shape[-1] == 1:
                data = data[..., 0]
            if data.ndim != 2 or min(data.shape) < 1:
                raise ValueError(f"Expected an HxW inverse-depth array: {path}")
            valid = np.isfinite(data) & (data > 0)
            data = np.where(valid, data, 0).astype(np.float32)
            target = torch.from_numpy(data)[None, None]
            # Normalize interpolation by valid support: holes must not dilute depth.
            support = torch.from_numpy(valid.astype(np.float32))[None, None]
            target = F.interpolate(target, size=(height, width), mode="bilinear", align_corners=False)
            support = F.interpolate(support, size=(height, width), mode="bilinear", align_corners=False)
            mask = support > 0.999
            target = target / support.clamp_min(1e-8)
            scale, offset = self.affines[name]
            target = target * scale + offset
            if mask_path is not None:
                with Image.open(mask_path) as image:
                    mask_data = np.array(image)
                if mask_data.ndim == 3:
                    mask_data = np.any(mask_data != 0, axis=-1)
                mask_tensor = torch.from_numpy((mask_data != 0).astype(np.float32))[None, None]
                mask &= F.interpolate(mask_tensor, size=(height, width), mode="nearest") > 0
            mask &= torch.isfinite(target) & (target > 0)
            target = torch.where(mask, target, torch.zeros_like(target))
            value = target[0].contiguous(), mask[0].contiguous()
            if self.capacity:
                self.cache[key] = value
                while len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
        return tuple(tensor.to(device=device, non_blocking=True) for tensor in value)


class GeometrySupervisor:
    def __init__(self, args, cameras_info, start_iteration=1, scene_extent=1.):
        validate_arguments(args)
        self.args = args
        self.iteration = start_iteration
        self.length_scale = args.geometry_length_scale or float(scene_extent)
        if not math.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("Resolved geometry scene length must be positive and finite")
        self.capture_components = False
        self.components = {}
        self.depth_store = None
        if (not args.geometry_disable_mono and args.geometry_depth_weight_init > 0
                and args.geometry_depth_weight_final > 0
                and max(start_iteration, args.geometry_mono_start + 1)
                < min(args.iterations + 1, args.geometry_mono_end)):
            self.depth_store = InverseDepthStore(args, cameras_info)
        self.log_path = Path(args.model_path) / "geometry_losses.jsonl"
        self.previous_stage = None
        self.records = []

    def stages(self):
        a, step = self.args, self.iteration
        return (not a.geometry_disable_scale and step > a.geometry_scale_start,
                not a.geometry_disable_normal and a.geometry_normal_weight > 0
                and step > a.geometry_normal_start,
                not a.geometry_disable_mono and a.geometry_mono_start < step < a.geometry_mono_end
                and a.geometry_depth_weight_init > 0 and a.geometry_depth_weight_final > 0)

    def begin_batch(self, iteration):
        self.iteration = iteration
        stage = self.stages()
        self.collect = (stage != self.previous_stage or iteration == 1
                        or (iteration - 1) % max(self.args.log_interval, 1) < self.args.bsz)
        self.previous_stage = stage
        self.records = []

    def render_loss(self, camera, means, scales, rotations, opacities, intrinsic,
                    means2d, radii, conics, offsets, flatten_ids, width, height, tile_size):
        a = self.args
        scale_active, normal_active, mono_active = self.stages()
        zero = scales.sum() * 0
        scale_loss = normal_loss = mono_loss = zero
        valid_ratio = zero.detach()
        if scale_active:
            visible = (radii[0] > 0) & torch.isfinite(scales).all(-1)
            # min(dim) selects one axis at an isotropic initialization, matching
            # CityGSMVS sort(...)[0]. amin would spread ties over all three axes
            # and turn the flattening penalty into isotropic shrinkage.
            minimum = scales.min(dim=-1).values
            if a.geometry_scale_floor_ratio:
                # Detached tangent size prevents reducing the penalty by simply
                # expanding the other two axes. Below the floor there is no
                # additional flattening force from this regularizer.
                floor = a.geometry_scale_floor_ratio * scales.median(dim=-1).values.detach()
                minimum = (minimum - floor).clamp_min(0)
            minimum = torch.where(visible, minimum / self.length_scale, torch.zeros_like(minimum))
            weight = (a.geometry_scale_weight_init if self.iteration < a.geometry_scale_switch
                      else a.geometry_scale_weight_final)
            scale_loss = weight * minimum.sum() / visible.sum().clamp_min(1)
        if normal_active or mono_active:
            package = plane_maps(means, scales, rotations, opacities, camera, intrinsic,
                                 means2d, conics, offsets, flatten_ids, width, height, tile_size,
                                 self.length_scale)
            valid_ratio = package["depth_valid"].float().mean()
            if normal_active:
                image = (camera.original_image / 255.).clamp(0, 1)
                normal_loss = a.geometry_normal_weight * normal_consistency(package, image, self.length_scale)
            if mono_active:
                if self.depth_store is None:
                    raise RuntimeError("Monocular loss is active but inverse-depth inputs were not prepared")
                target, mask = self.depth_store.get(camera.image_name, height, width, means.device)
                t = min(max((self.iteration-a.geometry_depth_weight_origin) / a.geometry_depth_weight_steps, 0.), 1.)
                weight = math.exp((1-t)*math.log(a.geometry_depth_weight_init)
                                  + t*math.log(a.geometry_depth_weight_final))
                mono_loss = weight * self.length_scale * inverse_depth_l1(package, target, mask)
                valid_ratio = (package["depth_valid"] & mask).float().mean()
        if self.capture_components:
            self.components = dict(scale=scale_loss, normal=normal_loss, mono=mono_loss)
        if self.collect:
            self.records.append(torch.stack((scale_loss.detach(), normal_loss.detach(),
                                             mono_loss.detach(), valid_ratio.detach())))
        return scale_loss + normal_loss + mono_loss

    def finish_batch(self):
        if self.records:
            values = torch.stack(self.records).mean(0).cpu().tolist()
            record = dict(iteration=self.iteration, cameras=len(self.records),
                          scale=values[0], normal=values[1], mono=values[2],
                          valid_depth_fraction=values[3], stages=self.stages(), normal_grad=True,
                          length_scale=self.length_scale, scale_floor_ratio=self.args.geometry_scale_floor_ratio)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.records = []
        self.components = {}
