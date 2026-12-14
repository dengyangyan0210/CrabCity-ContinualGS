"""Pre-TSDF round-trip filtering of Gaussian camera-Z depths.

The geometric vote follows CityGS-MVS render_mesh.py::use_depth_filter:
bilinear neighbour depth, < 1 px round-trip error, back-projected Z > 0.1,
and at least two agreeing neighbours. Each camera uses its own recorded K.
Raw float32 depths are immutable: filtering never feeds back into later votes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np


def read_training_pairs(path, train_names):
    """Resolve the CLM JSON-lines pair file without accepting held-out views."""
    aliases = {}
    for name in train_names:
        # CLM camera_infos use the filename up to its first dot as image_name.
        for alias in {name, Path(name).name.split('.')[0]}:
            if alias in aliases and aliases[alias] != name:
                raise ValueError(f'Ambiguous training camera alias: {alias}')
            aliases[alias] = name

    def resolve(name):
        if not isinstance(name, str) or name not in aliases:
            raise ValueError(f'Pair file contains an unknown/non-training view: {name}')
        return aliases[name]

    pairs = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        reference = resolve(row['ref_name'])
        if reference in pairs or not isinstance(row['nearest_name'], list):
            raise ValueError(f'Duplicate/invalid pair reference: {reference}')
        neighbours = [resolve(name) for name in row['nearest_name']]
        if reference in neighbours or len(neighbours) != len(set(neighbours)):
            raise ValueError(f'Self/duplicate neighbours: {reference}')
        pairs[reference] = neighbours
    if set(pairs) != set(train_names):
        raise ValueError('Pair references must match the complete training split')
    return pairs


def build_plan(views, train_names, fusion_names, config, *, pair_file=None,
               neighbours=8, min_consistent=2, max_reprojection_px=1.,
               min_z=.1, chunk_rows=128, device='cuda'):
    if (neighbours < max(3, min_consistent) or min_consistent < 1 or chunk_rows < 1
            or device not in ('cpu', 'cuda')
            or not all(np.isfinite(v) and v > 0 for v in (max_reprojection_px, min_z))):
        raise ValueError('Invalid depth consistency parameters (at least 3 neighbours required)')
    recorded = config.get('citygsmvs_pair_file')
    path = Path(pair_file or recorded).expanduser().resolve() if pair_file or recorded else None
    # A relocated model may no longer have its original pair cache. Reproduce
    # CLM's deterministic camera-neighbour selection instead of writing it back.
    if pair_file is not None and not path.is_file():
        raise FileNotFoundError(path)
    selection = None
    if path is not None and path.is_file():
        pairs = read_training_pairs(path, train_names)
        pair_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        pair_source = 'training_pair_file'
    else:
        path, pair_hash = None, None
        selection = dict(max_angle=float(config.get('citygsmvs_multi_view_max_angle', 30)),
                         min_distance=float(config.get('citygsmvs_multi_view_min_distance', .01)),
                         max_distance=float(config.get('citygsmvs_multi_view_max_distance', 200)),
                         training_neighbours=int(config.get('citygsmvs_multi_view_num', 8)))
        poses = np.stack([views[name]['T_w2c'] for name in train_names]).astype(np.float64)
        rotations, translations = poses[:, :3, :3], poses[:, :3, 3]
        centres = -np.einsum('nji,nj->ni', rotations, translations)
        rays = rotations[:, 2, :]
        rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        index = {name: i for i, name in enumerate(train_names)}
        pairs = {}
        for name in fusion_names:
            i = index[name]
            distance = np.linalg.norm(centres-centres[i], axis=1)
            angle = np.degrees(np.arccos(np.clip(rays @ rays[i], -1., 1.)))
            order = np.lexsort((angle, distance))
            valid = ((angle[order] < selection['max_angle'])
                     & (distance[order] > selection['min_distance'])
                     & (distance[order] < selection['max_distance']) & (order != i))
            pairs[name] = [train_names[j] for j in order[valid][:selection['training_neighbours']]]
        pair_source = 'training_camera_neighbours_rebuilt_in_memory'
    selected = {name: pairs[name][:neighbours] for name in fusion_names}
    insufficient = {name: len(value) for name, value in selected.items()
                    if len(value) < max(3, min_consistent)}
    if insufficient:
        raise ValueError('Depth consistency requires at least 3 training neighbours and '
                         f'min_consistent votes per reference; insufficient examples: {list(insufficient.items())[:5]}')
    required = set(fusion_names)
    required.update(name for values in selected.values() for name in values)
    return dict(enabled=True, method='CityGS-MVS bilinear camera-Z round-trip mask',
                pair_source=pair_source, pair_file=str(path) if path else None,
                pair_file_sha256=pair_hash, selection_config=selection,
                fusion_names=list(fusion_names), depth_names=[name for name in train_names if name in required],
                neighbours_by_reference=selected, neighbours_requested=neighbours,
                min_consistent=min_consistent, max_reprojection_px=max_reprojection_px,
                reprojection_comparison='strictly_less_than', min_backprojected_z_sfm=min_z,
                min_raw_depth_sfm=1e-4, chunk_rows=chunk_rows, device=device,
                sampling='bilinear; align_corners=True; border padding; strict in-image projection',
                positive_source_z_required=True, absolute_or_relative_depth_error_filter=False,
                insufficient_neighbours='error; never silently bypass filtering',
                held_out_neighbours=False, depth_update='mask only; keep original reference depth',
                temporary_depth_format='float32 NPY in output directory; removed after use',
                temporary_depth_bytes=sum(views[n]['width']*views[n]['height']*4 for n in required))


def _depth_tensor(depth, view, device):
    import torch
    result = torch.as_tensor(depth, dtype=torch.float32, device=device)
    if tuple(result.shape) == (1, view['height'], view['width']):
        result = result[0]
    if tuple(result.shape) != (view['height'], view['width']):
        raise ValueError('Depth dimensions do not match the camera')
    return torch.where(torch.isfinite(result) & (result > 1e-4), result, 0.)


def pair_consistency_mask(reference, source, reference_view, source_view, *,
                          max_reprojection_px=1., min_z=.1, chunk_rows=128):
    """One neighbour's vote, in row chunks on reference.device (CPU or CUDA).

    T_w2c is the conventional column-vector world-to-camera transform. Compute
    relative poses in float64 before moving the small matrices to the device.
    """
    import torch
    import torch.nn.functional as F
    height, width = reference.shape
    sh, sw = source.shape
    if min(height, width, sh, sw, chunk_rows) < 1:
        raise ValueError('Depth images and row chunks must be nonempty')
    kr, ks = np.asarray(reference_view['K']), np.asarray(source_view['K'])
    tr, ts = (np.asarray(v['T_w2c'], dtype=np.float64) for v in (reference_view, source_view))
    a = ts[:3, :3] @ tr[:3, :3].T
    b = ts[:3, 3] - a @ tr[:3, 3]
    back_a, back_b = a.T, -a.T @ b
    a, b, back_a, back_b = [torch.tensor(v, device=reference.device, dtype=torch.float32)
                           for v in (a, b, back_a, back_b)]
    output = torch.zeros_like(reference, dtype=torch.bool)
    x = torch.arange(width, device=reference.device, dtype=torch.float32)[None, :]
    for start in range(0, height, chunk_rows):
        stop = min(height, start+chunk_rows)
        z = reference[start:stop]
        y = torch.arange(start, stop, device=reference.device, dtype=torch.float32)[:, None]
        rx, ry = (x-kr[0, 2])/kr[0, 0]*z, (y-kr[1, 2])/kr[1, 1]*z
        sx = a[0, 0]*rx + a[0, 1]*ry + a[0, 2]*z + b[0]
        sy = a[1, 0]*rx + a[1, 1]*ry + a[1, 2]*z + b[1]
        sz = a[2, 0]*rx + a[2, 1]*ry + a[2, 2]*z + b[2]
        positive = torch.isfinite(sz) & (sz > 1e-4) & (z > 1e-4)
        safe_z = torch.where(positive, sz, 1.)
        u, v = ks[0, 0]*sx/safe_z+ks[0, 2], ks[1, 1]*sy/safe_z+ks[1, 2]
        inside = positive & torch.isfinite(u) & torch.isfinite(v) & (u > 0) & (u < sw) & (v > 0) & (v < sh)
        # Match the old renderer's pixel-centre convention; never sample NaNs.
        u, v = torch.where(inside, u, 0.), torch.where(inside, v, 0.)
        grid = torch.stack((2*u/max(sw-1, 1)-1, 2*v/max(sh-1, 1)-1), dim=-1)[None]
        sampled = F.grid_sample(source[None, None], grid, mode='bilinear',
                                padding_mode='border', align_corners=True)[0, 0]
        sx, sy = (u-ks[0, 2])/ks[0, 0]*sampled, (v-ks[1, 2])/ks[1, 1]*sampled
        bx = back_a[0, 0]*sx + back_a[0, 1]*sy + back_a[0, 2]*sampled + back_b[0]
        by = back_a[1, 0]*sx + back_a[1, 1]*sy + back_a[1, 2]*sampled + back_b[1]
        bz = back_a[2, 0]*sx + back_a[2, 1]*sy + back_a[2, 2]*sampled + back_b[2]
        valid = inside & torch.isfinite(sampled) & (sampled > 1e-4) & torch.isfinite(bz) & (bz > min_z)
        safe_back_z = torch.where(valid, bz, 1.)
        bu, bv = kr[0, 0]*bx/safe_back_z+kr[0, 2], kr[1, 1]*by/safe_back_z+kr[1, 2]
        error_squared = (bu-x).square() + (bv-y).square()
        output[start:stop] = valid & torch.isfinite(error_squared) & (error_squared < max_reprojection_px**2)
    return output


def filter_depth(reference_depth, reference_view, neighbours, *, min_consistent=2,
                 max_reprojection_px=1., min_z=.1, chunk_rows=128, device='cuda'):
    """Consume one (camera, raw depth) neighbour at a time; return CPU depth."""
    import torch
    with torch.inference_mode():
        reference = _depth_tensor(reference_depth, reference_view, device)
        votes = torch.zeros_like(reference, dtype=torch.int32)
        count = 0
        for view, depth in neighbours:
            source = _depth_tensor(depth, view, device)
            votes += pair_consistency_mask(reference, source, reference_view, view,
                                           max_reprojection_px=max_reprojection_px,
                                           min_z=min_z, chunk_rows=chunk_rows)
            count += 1
            del source, depth
        if count < max(3, min_consistent):
            raise ValueError('Insufficient training neighbours; refusing to bypass depth filtering')
        valid = reference > 1e-4
        keep = valid & (votes >= min_consistent)
        before, after = int(valid.sum()), int(keep.sum())
        stats = dict(neighbours=count, total_pixels=reference.numel(), input_valid_pixels=before,
                     output_valid_pixels=after, retained_fraction=after/before if before else 0.,
                     valid_pixel_vote_histogram=torch.bincount(votes[valid].long(), minlength=count+1).cpu().tolist())
        return torch.where(keep, reference, 0.)[None].cpu(), stats


def fuse_with_consistency(render_depth, release_geometry, integrate, views, plan, cache_parent):
    """Render once, release GPU Gaussians, then filter/fuse without depth cascades.

    Disk use is one raw float32 map per required training view. At most a
    reference and one neighbour are loaded for the filter, plus bounded chunks.
    """
    import torch
    from geo_eval.citygaussian_mesh import StreamingMaps
    started = time.perf_counter()
    rows = []
    names = plan['depth_names']
    print(f"Caching {len(names)} raw plane depths ({plan['temporary_depth_bytes']/2**30:.2f} GiB temporary disk)", flush=True)
    with tempfile.TemporaryDirectory(prefix='.depth-consistency-', dir=cache_parent) as temporary:
        paths = {name: Path(temporary)/f'{index:06d}.npy' for index, name in enumerate(names)}
        for name in names:
            depth = np.asarray(render_depth(name), dtype=np.float32).reshape(views[name]['height'], views[name]['width'])
            np.save(paths[name], depth, allow_pickle=False)
        del depth
        release_geometry()

        def render_filtered(index):
            name = plan['fusion_names'][index]
            neighbours = ((views[other], np.load(paths[other], allow_pickle=False))
                          for other in plan['neighbours_by_reference'][name])
            depth, stats = filter_depth(np.load(paths[name], allow_pickle=False), views[name], neighbours,
                                       min_consistent=plan['min_consistent'],
                                       max_reprojection_px=plan['max_reprojection_px'],
                                       min_z=plan['min_backprojected_z_sfm'], chunk_rows=plan['chunk_rows'],
                                       device=plan['device'])
            rows.append(dict(name=name, **stats))
            if index % 50 == 0 or index == len(plan['fusion_names'])-1:
                print(f"Depth consistency {index+1}/{len(plan['fusion_names'])}: {name}, "
                      f"valid={stats['input_valid_pixels']:,}->{stats['output_valid_pixels']:,}, "
                      f"retained={stats['retained_fraction']:.2%}", flush=True)
            return torch.zeros((3, views[name]['height'], views[name]['width'])), depth

        maps = StreamingMaps(render_filtered, len(plan['fusion_names']), lambda: None)
        mesh = integrate(maps)
    if [row['name'] for row in rows] != plan['fusion_names']:
        raise ValueError('TSDF integrator did not consume every filtered training depth exactly once')
    before = sum(row['input_valid_pixels'] for row in rows)
    after = sum(row['output_valid_pixels'] for row in rows)
    report = dict(complete=True, parameters=plan, views=rows, input_valid_pixels=before,
                  output_valid_pixels=after, retained_fraction=after/before if before else 0.,
                  empty_filtered_views=sum(row['output_valid_pixels'] == 0 for row in rows),
                  wall_seconds=time.perf_counter()-started, temporary_depths_removed=True)
    return mesh, report
