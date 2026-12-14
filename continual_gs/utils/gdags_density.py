"""Opt-in GDAGS selection on the native CLM offload / LAS training path.

Reference: https://github.com/zzcqz/GDAGS, commit
64255fc0f4d6c56e81cbe8081cf25f18fb2b775a, scene/gaussian_model.py.
Follow its implementation: A is the norm of componentwise absolute pixel-gradient
sums, NOT abs(the final signed gradient), nor a BASE/UPDATE gradient conflict.
Only selection is transferred; no upstream optimizer/pruning/schedule changes.
"""
from __future__ import annotations

from contextlib import contextmanager
import json

import torch

from continual_gs.utils.long_axis_split import densify_and_split_long_axis

UPSTREAM_COMMIT = "64255fc0f4d6c56e81cbe8081cf25f18fb2b775a"
EPSILON, WEIGHT_OFFSET, WEIGHT_SCALE, WEIGHT_POWER = 1e-8, .8, 25., 15
EVENTS = list(range(297, 1800, 100))


def consistency_weight(signed_accum, absolute_accum, denom):
    """Same per-view normalization and epsilon placement as official GDAGS."""
    g = signed_accum / denom
    a = absolute_accum / denom
    g = torch.where(torch.isnan(g), 0., g)
    a = torch.where(torch.isnan(a), 0., a)
    consistency = (g + EPSILON) / (a + EPSILON)
    weight = WEIGHT_OFFSET + WEIGHT_SCALE * (1. - consistency).pow(WEIGHT_POWER)
    return g, a, consistency, weight


def accumulate_absolute(model, absgrad, indices, width, height):
    """Use exactly the native filtered rows, denominator and screen scaling.

    gsplat supplies absgrad BEFORE signed pixel contributions cancel. The native
    callback accumulates G and increments denom separately, once per same view.
    """
    values = absgrad.reshape(-1, 2)
    if values.shape[0] != indices.numel():
        raise ValueError("Absolute/signed gradient row alignment changed")
    scale = values.new_tensor([width * .5, height * .5])
    model.gdags_abs_accum[indices] += torch.linalg.vector_norm(
        values * scale, dim=-1, keepdim=True)


def distribution(values):
    flat = values.reshape(-1)
    if not flat.numel():
        return dict(count=0)
    # Bounded deterministic percentile sample: no RNG consumption or full sort
    # of a scene with tens of millions of Gaussians. Extrema/mean use all rows.
    sample = flat[::max(1, (flat.numel()+65535)//65536)]
    quantiles = torch.quantile(sample, sample.new_tensor([.1, .5, .9, .99])).tolist()
    return dict(count=flat.numel(), min=flat.min().item(), max=flat.max().item(),
                mean=flat.mean().item(), percentile_sample_count=sample.numel(),
                p10=quantiles[0], p50=quantiles[1], p90=quantiles[2], p99=quantiles[3])


def candidate_audit(model, grads, weight, threshold, extent):
    large = model.get_scaling.max(dim=1).values > model.percent_dense * extent
    g, w = grads.reshape(-1), weight.reshape(-1)
    native_clone, native_split = (g >= threshold) & ~large, (g >= threshold) & large
    clone, split = (g/w >= threshold) & ~large, (g*w >= threshold) & large
    def counts(old, new):
        return dict(native=int(old.sum()), weighted=int(new.sum()),
                    added=int((new & ~old).sum()), suppressed=int((old & ~new).sum()))
    return dict(clone=counts(native_clone, clone), split=counts(native_split, split))


@contextmanager
def gdags_hooks(model_class, engine, state, utils):
    """Scope all patches to this run; preserve native body/order and optimizer.

    Native densify_and_prune calls Clone -> LAS Split -> ordinary prune. Weight
    is snapshotted before Clone resets statistics, and retained through Split.
    New Clone rows retain the native zero-padding exclusion in that Split event.
    """
    model_names = ("training_setup", "densification_postfix", "prune_points",
                   "densify_and_clone", "densify_and_split", "densify_and_prune")
    inherited = {name: name not in model_class.__dict__ for name in model_names}
    original = {name: getattr(model_class, name) for name in model_names}
    raster = engine.rasterize_to_pixels
    stats = engine.update_densification_stats_offload_accum_grads
    pending = []
    context = {}
    state.setdefault("absolute_gradient_views", 0)
    state.setdefault("events", [])

    def active():
        args = utils.get_args()
        return not args.disable_auto_densification and utils.get_cur_iter() <= args.densify_until_iter

    def reset(model):
        model.gdags_abs_accum = torch.zeros_like(model.xyz_gradient_accum)

    def setup(model, *args, **kwargs):
        result = original["training_setup"](model, *args, **kwargs)
        reset(model)
        state["model"] = model
        return result

    def postfix(model, *args, **kwargs):
        new_xyz = args[0] if args else kwargs["new_xyz"]
        capacity = utils.get_args().prealloc_capacity
        if capacity > 0 and len(model.get_xyz)+len(new_xyz) > capacity:
            raise RuntimeError("GDAGS append exceeds unchanged prealloc_capacity; no budget prune applied")
        result = original["densification_postfix"](model, *args, **kwargs)
        reset(model)
        return result

    def prune(model, mask):
        accum = model.gdags_abs_accum
        result = original["prune_points"](model, mask)
        if accum is not None:
            model.gdags_abs_accum = accum[~mask]
        return result

    def render(*args, **kwargs):
        means = kwargs.get("means2d", args[0] if args else None)
        enabled = torch.is_grad_enabled() and means.requires_grad and active()
        if enabled:
            if pending:
                raise RuntimeError("Unexpected overlapping training renders in GDAGS adapter")
            # gsplat internally calls contiguous() and stores .absgrad on that
            # tensor. Keep the exact tensor it sees even for a strided input;
            # autograd still propagates ordinary gradients to native means2d.
            means = means.contiguous()
            if "means2d" in kwargs:
                kwargs["means2d"] = means
            else:
                args = (means, *args[1:])
            kwargs["absgrad"] = True
            result = raster(*args, **kwargs)
            pending.append(means)
            return result
        return raster(*args, **kwargs)

    def update(scene, model, height, width, indices, means_grad, radii):
        if active():
            if len(pending) != 1:
                raise RuntimeError("Missing matching absgrad-enabled training raster")
            means = pending.pop()
            absolute = getattr(means, "absgrad", None)
            if absolute is None or absolute.shape != means.shape:
                raise RuntimeError("Installed gsplat did not provide pixelwise absolute gradients")
            accumulate_absolute(model, absolute, indices, width, height)
            del means.absgrad
            state["absolute_gradient_views"] += 1
        elif pending:
            raise RuntimeError("Absolute gradient leaked beyond native density window")
        elif model.gdags_abs_accum is not None:
            # No further native densification after this window; free the extra
            # scalar per Gaussian for the remaining 28.2k view exposures.
            model.gdags_abs_accum = None
            state["absolute_accumulator_released"] = True
        return stats(scene, model, height, width, indices, means_grad, radii)

    def clone(model, grads, threshold, extent):
        before = len(model.get_xyz)
        result = original["densify_and_clone"](model, grads/context["weight"], threshold, extent)
        context["cloned"] = len(model.get_xyz)-before
        return result

    def split(model, grads, threshold, extent, N=2):
        before = len(model.get_xyz)
        densify_and_split_long_axis(model, grads*context["weight"], threshold, extent, N=N)
        context["split_parents"] = len(model.get_xyz)-before
        utils.get_log_file().write(f"Number of split gaussians: {context['split_parents']}\n")

    def densify(model, threshold, min_opacity, extent, max_screen_size):
        iteration = utils.get_cur_iter()
        if len(state["events"]) >= len(EVENTS) or iteration != EVENTS[len(state["events"])]:
            raise ValueError(f"Unexpected GDAGS density event: {iteration}")
        if context or pending:
            raise RuntimeError("Unfinished GDAGS density/render event")
        before, optimizer = len(model.get_xyz), model.optimizer
        g, a, c, w = consistency_weight(model.xyz_gradient_accum, model.gdags_abs_accum, model.denom)
        finite = bool(torch.isfinite(g).all() & torch.isfinite(a).all()
                      & torch.isfinite(c).all() & torch.isfinite(w).all())
        if not finite or bool((c > 1.0002).any()) or bool((w <= 0).any()):
            raise RuntimeError("Nonfinite/invalid GDAGS statistics; check pixel-gradient alignment")
        event = dict(native_iteration=iteration, view_exposures=iteration+3,
            optimizer_updates=(iteration+3)//4, before_count=before,
            observed_gaussians=int((model.denom > 0).sum()), statistics_finite=finite,
            consistency=distribution(c), weight=distribution(w),
            candidates=candidate_audit(model, g, w, threshold, extent),
            grad_threshold=float(threshold), percent_dense=float(model.percent_dense),
            min_opacity=float(min_opacity), scene_extent=float(extent))
        context["weight"] = w
        del g, a, c, w
        try:
            # Preserve the native body, including its ordinary prune operation.
            original["densify_and_prune"](model, threshold, min_opacity, extent, max_screen_size)
            after = len(model.get_xyz)
            cloned, parents = context["cloned"], context["split_parents"]
            if (model.optimizer is not optimizer or cloned != event["candidates"]["clone"]["weighted"]
                    or parents != event["candidates"]["split"]["weighted"]):
                raise RuntimeError("GDAGS candidate counts or native optimizer contract changed")
            event.update(after_count=after, cloned_count=cloned, split_parent_count=parents,
                split_child_count=2*parents, ordinary_pruned_count=before+cloned+parents-after,
                optimizer_object_preserved=True)
            state["events"].append(event)
            log_line = json.dumps(event, allow_nan=False)+"\n"
            utils.get_log_file().write("GDAGS_DENSITY "+log_line)
            if state.get("event_file") is not None:
                state["event_file"].write(log_line)
                state["event_file"].flush()
        finally:
            context.clear()

    replacements = dict(training_setup=setup, densification_postfix=postfix,
        prune_points=prune, densify_and_clone=clone, densify_and_split=split,
        densify_and_prune=densify)
    for name, implementation in replacements.items():
        setattr(model_class, name, implementation)
    engine.rasterize_to_pixels = render
    engine.update_densification_stats_offload_accum_grads = update
    try:
        yield
        if pending:
            raise RuntimeError("Unconsumed absolute gradient render at end of training")
    finally:
        pending.clear()
        context.clear()
        for name, implementation in original.items():
            if inherited[name]:
                delattr(model_class, name)
            else:
                setattr(model_class, name, implementation)
        engine.rasterize_to_pixels = raster
        engine.update_densification_stats_offload_accum_grads = stats
