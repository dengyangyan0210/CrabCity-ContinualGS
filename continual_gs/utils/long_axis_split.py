"""Opt-in Long-Axis Split geometry; never changes the native CLM-GS default.

Adapted from Improved-GS (CVPR 2026 Findings), commit
20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a,
scene/gaussian_model_densification.py::long_axis_split.
Only child construction is transferred. Parent selection remains CLM-GS's
gradient/scale test; EAS, budget sampling, RAP and MU are not transferred.
"""
from __future__ import annotations

import math

import torch

UPSTREAM_COMMIT = "20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a"
SPLIT_DISTANCE = 0.45
OPACITY_REDUCTION = 0.6


def split_mask(model, grads, grad_threshold, scene_extent):
    """Native selection, including zero padding for preceding Clone children."""
    padded = torch.zeros(len(model.get_xyz), device=model.device)
    padded[:grads.shape[0]] = grads.squeeze()
    return ((padded >= grad_threshold)
            & (model.get_scaling.max(dim=1).values > model.percent_dense * scene_extent))


def long_axis_children(xyz, scaling, rotation, opacity, parameters, build_rotation,
                       split_distance=SPLIT_DISTANCE, opacity_reduction=OPACITY_REDUCTION):
    """Return two child blocks, first +axis, then -axis, in native tensor format.

    Inputs scaling/opacity are activated, rotation is the raw wxyz quaternion.
    Positions move by 3*d*s_long. Long-axis scale becomes (1-d)*s_long;
    the other two scales become sqrt(1-d^2)*s. Each opacity becomes r*alpha.
    These are upstream defaults/formulas, not an exact alpha-compositing identity.
    SH and rotation are copied without modification.
    """
    d, r = float(split_distance), float(opacity_reduction)
    if not 0 < d < 1 or not 0 < r <= 1:
        raise ValueError("Require 0 < split_distance < 1 and 0 < opacity_reduction <= 1")
    longest, axis = scaling.max(dim=1, keepdim=True)
    axis_mask = torch.zeros_like(scaling, dtype=torch.bool).scatter(1, axis, True)
    offsets = scaling * axis_mask * 3.0 * d
    offsets = torch.cat((offsets, -offsets), dim=0)
    rotations = build_rotation(rotation).repeat(2, 1, 1)
    child_xyz = torch.bmm(rotations, offsets.unsqueeze(-1)).squeeze(-1) + xyz.repeat(2, 1)
    rate_h = math.sqrt(max(1.0 - d*d, 1e-6))
    rate_w = max(1.0 - d, 1e-6)
    child_scaling = torch.log(scaling.scatter(1, axis, longest * rate_w / rate_h).repeat(2, 1) * rate_h)
    child_alpha = opacity * r
    child_opacity = torch.log(child_alpha / (1 - child_alpha)).repeat(2, 1)
    return dict(xyz=child_xyz, scaling=child_scaling, opacity=child_opacity,
                rotation=rotation.repeat(2, 1), parameters=parameters.repeat(2, 1))


def densify_and_split_long_axis(self, grads, grad_threshold, scene_extent, N=2):
    """Native-compatible opt-in Split, retaining all Initial/new candidates."""
    if N != 2:
        raise ValueError("The upstream Long-Axis Split is defined for two children")
    from utils.general_utils import build_rotation

    selected = split_mask(self, grads, grad_threshold, scene_extent)
    children = long_axis_children(
        self.get_xyz[selected], self.get_scaling[selected], self._rotation[selected],
        self.get_opacity[selected], self._parameters[selected.cpu()], build_rotation)
    self.densification_postfix(children["xyz"], None, None, children["opacity"],
                               children["scaling"], children["rotation"], children["parameters"])
    removed = torch.cat((selected, torch.zeros(2*int(selected.sum()), device=self.device, dtype=torch.bool)))
    self.prune_points(removed)
