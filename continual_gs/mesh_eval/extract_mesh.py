#!/usr/bin/env python3
"""Extract the 100k pre-mutation mesh with depth consistency and native TSDF."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from continual_gs.mesh_eval.checkpoints import inspect_checkpoint, read_names
from geo_eval.reference_to_mesh import identity, sha256, write_json
from geo_eval.citygaussian_mesh import (DEFAULT_CITYGAUSSIAN_ROOT, StreamingMaps,
                                       load_source, make_camera, postprocess_mesh)
from training.citygs_mvs.depth_consistency import build_plan, fuse_with_consistency
from training.citygs_mvs.prepare_scene import scene_context, check_scene_record


def training_view(view, config):
    """Reproduce the K actually used by this model, including older runs."""
    result = dict(view)
    result['K'] = np.array(view['K'], dtype=np.float64, copy=True)
    mode = config.get('camera_intrinsics_mode', 'centered')
    if mode == 'centered':
        result['K'][0, 2], result['K'][1, 2] = view['width']/2, view['height']/2
    elif mode != 'colmap':
        raise ValueError(f'Unknown training camera intrinsics mode: {mode}')
    return result


def preflight(args):
    sys.path.insert(0, str(ROOT / 'preprocess/lidar_GT'))
    from continual_gs.utils.lidar_sfm import read_views
    if not (args.model_dir / '.done').is_file():
        raise ValueError('Expected a completed, verified training output (.done)')
    checkpoint, label, config, missing, count = inspect_checkpoint(args)
    if missing:
        raise FileNotFoundError('Incomplete requested checkpoint: ' + ', '.join(missing))
    split = json.loads((args.split_dir / 'split.json').read_text())
    scene, package = scene_context(getattr(args, 'scene', None), getattr(args, 'package', None))
    scene_file = args.model_dir/'scene.json'
    if scene_file.is_file():
        check_scene_record(json.loads(scene_file.read_text()), scene, package)
    # Older models have no scene.json; their fixed split still binds the package.
    check_scene_record(split, scene, package)
    names = {key: read_names(args.split_dir / (key+'.txt')) for key in ('train', 'eval')}
    union = names['train'] + names['eval']
    if (len(set(union)) != len(union) or not names['train'] or not names['eval']
            or any(len(names[k]) != split[k+'_count'] for k in names)):
        raise ValueError('Invalid fixed train/test membership')
    cameras = {v['name']: v for v in read_views(args.source / 'sparse/0', args.images)}
    camera_hashes = {name: sha256(args.source / 'sparse/0' / name) for name in ('cameras.bin', 'images.bin')}
    if any(digest != split['source_sha256'][name] for name, digest in camera_hashes.items()):
        raise ValueError('COLMAP cameras changed after training split preparation')
    fusion_names = names['train'][:args.max_fusion_views] if args.max_fusion_views else names['train']
    consistency = dict(enabled=False)
    if args.depth_consistency == 'on':
        consistency = build_plan(
            {name: training_view(view, config) for name, view in cameras.items()},
            names['train'], fusion_names, config, pair_file=args.depth_pair_file,
            neighbours=args.depth_filter_neighbors, min_consistent=args.depth_filter_min_consistent,
            max_reprojection_px=args.depth_filter_max_reprojection_px,
            min_z=args.depth_filter_min_z, chunk_rows=args.depth_filter_chunk_rows,
            device=args.depth_filter_device)
    source_files = ['strategies/base_engine.py', 'citygsmvs/rendering.py', 'citygsmvs/geometry.py',
                    'scene/cameras.py', 'utils/general_utils.py']
    upstream = args.citygaussian_root / 'internal/utils/gs2d_mesh_utils.py'
    code = {str(p): sha256(p) for p in [*(args.clm_root/n for n in source_files), upstream,
                                        Path(__file__), ROOT/'geo_eval/reference_to_mesh.py',
                                        ROOT/'geo_eval/citygaussian_mesh.py',
                                        ROOT/'training/citygs_mvs/depth_consistency.py',
                                        ROOT/'training/citygs_mvs/checkpoints.py',
                                        ROOT/'training/citygs_mvs/prepare_scene.py',
                                        ROOT/'EVAL/evaluate_depth.py']}
    signature = dict(schema_version=2, method='CityGS-MVS CLM native plane-depth TSDF',
                     scene=scene, package=str(package),
                     model_dir=str(args.model_dir), checkpoint=str(checkpoint),
                     snapshot_phase=checkpoint.parent.name, scheduled_iteration=args.iteration,
                     iteration_label=label, gaussian_count=count,
                     checkpoint_files={name+'.pt': identity(checkpoint / (name+'.pt'))
                                       for name in ('xyz', 'opacity', 'scaling', 'rotation', 'parameters')},
                     config_sha256=sha256(args.model_dir / 'args.json'),
                     snapshot_sha256=sha256(checkpoint / 'snapshot.json') if (checkpoint / 'snapshot.json').is_file() else None,
                     camera_sha256=camera_hashes, split_sha256=sha256(args.split_dir/'split.json'),
                     train_views=len(names['train']), test_views=len(names['eval']),
                     fusion_names=fusion_names, held_out_fusion=False,
                     is_full_training_view_fusion=len(fusion_names) == len(names['train']),
                     camera_model='native CLM Camera; same K in rasterizer and TSDF',
                     camera_intrinsics_mode=config.get('camera_intrinsics_mode', 'centered'),
                     depth_source='native strategies.base_engine.pipeline_forward_geometry_one_step / CityGSMVS plane_depth',
                     mesh_color='constant black fusion buffer; geometry only, no SH or MVS network required',
                     component_filter=args.mesh_cluster_to_keep > 0,
                     cluster_to_keep=args.mesh_cluster_to_keep,
                     depth_consistency=consistency,
                     extra_alpha_filter=False, native_2dgs_renderer=False,
                     tsdf_sfm=dict(voxel_size=args.mesh_voxel_size, sdf_trunc=args.mesh_sdf_trunc,
                                   depth_trunc=args.mesh_depth_trunc),
                     mesh_coordinates='native checkpoint/SfM', code_sha256=code)
    protocol_id = hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return checkpoint, config, count, cameras, signature, protocol_id


def native_camera(view, config, *, device='cuda'):
    calibrated = training_view(view, config)
    camera = make_camera(calibrated, device=device)
    camera.image_width, camera.image_height = view['width'], view['height']
    camera.Fx, camera.Fy = float(view['K'][0, 0]), float(view['K'][1, 1])
    camera.Cx, camera.Cy = float(calibrated['K'][0, 2]), float(calibrated['K'][1, 2])
    camera.R, camera.T = np.asarray(view['T_w2c'])[:3, :3].T, np.asarray(view['T_w2c'])[:3, 3]
    camera.create_k_on_gpu = lambda: camera.intrinsic
    return camera


def extract_mesh(args, checkpoint, config, count, views, signature, protocol_id):
    import torch
    import open3d as o3d
    # Import the actual training functions from the user's CLM port.
    sys.path.insert(0, str(args.clm_root))
    import utils.general_utils as native_utils
    from strategies.base_engine import calculate_filters, pipeline_forward_geometry_one_step
    from EVAL.evaluate_depth import load_geometry
    native_utils.set_args(argparse.Namespace(**config))
    cameras = [native_camera(views[name], config) for name in signature['fusion_names']]
    source = load_source(args.citygaussian_root/'internal/utils/gs2d_mesh_utils.py', 'native_clm_citygaussian_tsdf')
    geometry, hashes = load_geometry(checkpoint, count)
    del geometry['colors']
    started = time.perf_counter()

    rendered_count = 0

    @torch.inference_mode()
    def render_depth(name):
        nonlocal rendered_count
        camera = native_camera(views[name], config)
        native_utils.set_img_size(camera.image_height, camera.image_width)
        filters, _, _ = calculate_filters([camera], geometry['means'], geometry['opacities'],
                                         geometry['scales'], geometry['quats'])
        ids = filters[0]
        package = pipeline_forward_geometry_one_step(
            geometry['opacities'][ids, None], geometry['scales'][ids],
            geometry['quats'][ids], geometry['means'][ids], camera)
        depth = package['plane_depth']
        valid = package['depth_valid'] & torch.isfinite(depth) & (depth > 1e-4)
        depth = torch.where(valid, depth, torch.zeros_like(depth)).float().cpu()
        rendered_count += 1
        if rendered_count % 50 == 1:
            print(f'Plane depth {rendered_count}: {name}; valid={int(valid.sum()):,}; elapsed={time.perf_counter()-started:.1f}s', flush=True)
        return depth

    def release_geometry():
        geometry.clear()
        torch.cuda.empty_cache()

    def integrate(maps):
        return source.GS2DMeshUtils.extract_mesh_bounded(
            (maps.component(0), maps.component(1)), cameras,
            voxel_size=args.mesh_voxel_size, sdf_trunc=args.mesh_sdf_trunc,
            depth_trunc=args.mesh_depth_trunc)

    consistency_report = None
    if signature['depth_consistency']['enabled']:
        mesh, consistency_report = fuse_with_consistency(
            render_depth, release_geometry, integrate,
            {name: training_view(view, config) for name, view in views.items()},
            signature['depth_consistency'], args.output)
        write_json(args.output/'depth_consistency.json', consistency_report)
    else:
        def render(index):
            camera = cameras[index]
            return torch.zeros((3, camera.image_height, camera.image_width)), render_depth(signature['fusion_names'][index])
        maps = StreamingMaps(render, len(cameras), lambda: None)
        mesh = integrate(maps)
        del maps
        release_geometry()
    if not len(mesh.triangles):
        raise ValueError('TSDF produced an empty mesh; no score written')
    # Component filtering is explicit; retain the raw mesh before any deletion.
    mesh_dir = args.output / 'mesh'
    mesh_dir.mkdir(exist_ok=True)
    post_stats = None
    if args.mesh_cluster_to_keep:
        raw_path = mesh_dir/'fuse.ply'
        if not o3d.io.write_triangle_mesh(str(raw_path), mesh):
            raise OSError('Failed to save raw TSDF mesh')
        mesh, post_stats = postprocess_mesh(mesh, source, args.mesh_cluster_to_keep)
        if not len(mesh.triangles):
            raise ValueError('Component filtering removed all triangles; raw fuse.ply retained')
        mesh.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(mesh_dir/'fuse_post.ply'), mesh):
            raise OSError('Failed to save post-processed SfM mesh')
    # Keep native SfM coordinates; scoring is a separate PR/F1 stage.
    mesh.vertex_colors = o3d.utility.Vector3dVector()  # constant buffers are not model RGB
    pending, destination = mesh_dir/'.mesh.pending.ply', mesh_dir/'mesh.ply'
    if not o3d.io.write_triangle_mesh(str(pending), mesh):
        raise OSError('Failed to save TSDF triangle mesh')
    pending.replace(destination)
    record = dict(protocol_id=protocol_id, mesh=identity(destination), mesh_sha256=sha256(destination),
                  scene=signature['scene'], package=signature['package'],
                  units='native checkpoint/SfM',
                  vertices=len(mesh.vertices), triangles=len(mesh.triangles),
                  bounds=[mesh.get_min_bound().tolist(), mesh.get_max_bound().tolist()],
                  checkpoint_sha256=hashes, tsdf_sfm=signature['tsdf_sfm'],
                  component_filter=args.mesh_cluster_to_keep > 0,
                  cluster_to_keep=args.mesh_cluster_to_keep, component_filter_stats=post_stats,
                  depth_consistency=signature['depth_consistency'],
                  depth_consistency_stats=None if consistency_report is None else {
                      key: consistency_report[key] for key in ('input_valid_pixels', 'output_valid_pixels',
                                                               'retained_fraction', 'empty_filtered_views')},
                  intermediate_mesh_units='native checkpoint/SfM', fusion_views=len(cameras),
                  is_full_training_view_fusion=signature['is_full_training_view_fusion'],
                  extraction_wall_seconds=time.perf_counter()-started)
    write_json(mesh_dir/'mesh_extraction.json', record)
    print(f'Saved mesh: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', help='Case-sensitive scene directory name (default: Gymnasium)')
    parser.add_argument('--package', type=Path)
    for name in ('clm-root', 'source', 'images', 'model-dir', 'split-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--citygaussian-root', type=Path, default=DEFAULT_CITYGAUSSIAN_ROOT)
    parser.set_defaults(iteration=100000, snapshot_phase='pre_mutation')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mesh-voxel-size', type=float, default=.5, help='SfM units, existing project city-scale preset')
    parser.add_argument('--mesh-sdf-trunc', type=float, default=1.5, help='SfM units')
    parser.add_argument('--mesh-depth-trunc', type=float, default=250., help='SfM units; no scoring error truncation')
    parser.add_argument('--mesh-cluster-to-keep', type=int, default=50,
                        help='0: retain raw TSDF; positive: upstream component cleanup (CLM render recipe: 50)')
    parser.add_argument('--depth-consistency', choices=('on', 'off'), default='on',
                        help='Mask Gaussian depths by multi-view round-trip consistency BEFORE TSDF (default: on)')
    parser.add_argument('--depth-pair-file', type=Path,
                        help='Override recorded training pairs; all references/neighbours must be training views')
    parser.add_argument('--depth-filter-neighbors', type=int, default=8)
    parser.add_argument('--depth-filter-min-consistent', type=int, default=2)
    parser.add_argument('--depth-filter-max-reprojection-px', type=float, default=1.)
    parser.add_argument('--depth-filter-min-z', type=float, default=.1, help='Minimum back-projected Z, in SfM units')
    parser.add_argument('--depth-filter-chunk-rows', type=int, default=128)
    parser.add_argument('--depth-filter-device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--max-fusion-views', type=int, default=0, help='0: all train; >0: explicitly marked smoke subset')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    for name in ('clm_root', 'source', 'images', 'model_dir', 'split_dir', 'citygaussian_root'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if (args.iteration <= 0 or args.max_fusion_views < 0 or args.mesh_cluster_to_keep < 0
            or args.threads <= 0
            or not all(np.isfinite(v) and v > 0 for v in (args.mesh_voxel_size, args.mesh_sdf_trunc, args.mesh_depth_trunc))):
        parser.error('Expected positive iterations, threads, TSDF lengths and nonnegative view/cluster limits')
    checkpoint, config, count, cameras, signature, protocol_id = preflight(args)
    phase = 'pre_mutation' if checkpoint.parent.name == 'saved_tensors_pre_mutation' else 'post_mutation'
    suffix = '_depthfilter' if args.depth_consistency == 'on' else ''
    suffix += f'_smoke{args.max_fusion_views}' if args.max_fusion_views else ''
    task_name = f'mesh_{args.iteration}_{phase}_sfm'
    args.output = (args.output or args.model_dir/f'{task_name}{suffix}').expanduser().resolve()
    summary = dict(checkpoint=str(checkpoint), phase=phase, gaussian_count=count,
                   fusion_views=len(signature['fusion_names']),
                   mesh_units=signature['mesh_coordinates'],
                   cluster_to_keep=args.mesh_cluster_to_keep,
                   depth_consistency={key: value for key, value in signature['depth_consistency'].items()
                                      if key not in ('neighbours_by_reference', 'fusion_names', 'depth_names')},
                   tsdf_sfm=signature['tsdf_sfm'], output=str(args.output), protocol_id=protocol_id)
    print(json.dumps(summary, indent=2), flush=True)
    protocol_file = args.output/'protocol.json'
    if args.output.exists():
        if not protocol_file.is_file() or json.loads(protocol_file.read_text())['protocol_id'] != protocol_id:
            raise ValueError('Output exists with a different/incomplete protocol; choose a new OUTPUT')
    if args.dry_run:
        return summary
    if not (args.output/'mesh/mesh_extraction.json').is_file():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for native plane-depth extraction')
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(protocol_file, dict(protocol_id=protocol_id, signature=signature))
    mesh_record = args.output/'mesh/mesh_extraction.json'
    mesh_path = args.output/'mesh/mesh.ply'
    if not mesh_record.is_file():
        extract_mesh(args, checkpoint, config, count, cameras, signature, protocol_id)
    record = json.loads(mesh_record.read_text())
    if record['protocol_id'] != protocol_id or sha256(mesh_path) != record['mesh_sha256']:
        raise ValueError('Existing mesh does not match this checkpoint/protocol')
    for stamp in signature['checkpoint_files'].values():
        if identity(stamp['path']) != stamp:
            raise ValueError('Checkpoint changed during mesh extraction')
    pairs = signature['depth_consistency']
    if pairs['enabled'] and pairs['pair_file'] is not None and sha256(pairs['pair_file']) != pairs['pair_file_sha256']:
        raise ValueError('Training pair file changed during mesh extraction')
    write_json(args.output/'summary.json', dict(**summary, mesh=str(mesh_path),
               is_full_training_view_fusion=signature['is_full_training_view_fusion']))
    (args.output/'.complete').touch()
    print(f'Mesh extraction complete (native SfM units): {mesh_path}', flush=True)


if __name__ == '__main__':
    main()
