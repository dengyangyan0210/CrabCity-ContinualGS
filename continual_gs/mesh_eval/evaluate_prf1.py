#!/usr/bin/env python3
"""Adapt a Crabcity scene mesh to the unchanged MatrixCity PR/F1 programs.

Only coordinate/GT/ROI preparation lives here. Surface sampling, adaptive tau,
three-stage similarity ICP, final downsampling and scoring run in the original
matrix_geoeval/evaluate_citygsv2_mesh.py subprocess.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from geo_eval.reference_to_mesh import ReferencePoints, accepted_alignment, identity, sha256, write_json
from training.citygs_mvs.prepare_scene import scene_context, check_scene_record

CLM_ROOT = Path('./third_party/clm_gs')
GT_VOXEL_METERS = 0.35
UNIT_NAMES = {'native checkpoint/SfM': 'sfm', 'meters in local SfM/scale coordinates': 'meters'}


def ply_counts(path):
    """Read counts without loading a large mesh or mapping its face lists."""
    counts = {}
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError(f'Expected PLY: {path}')
        while stream.tell() < 65536:
            line = stream.readline()
            if not line:
                break
            words = line.decode('ascii').split()
            if words[:1] == ['element']:
                counts[words[1]] = int(words[2])
            if words == ['end_header']:
                return counts
    raise ValueError(f'Missing/oversized PLY header: {path}')


def preflight(args):
    scene, package = scene_context(getattr(args, 'scene', None), getattr(args, 'package', None))
    mesh = args.mesh.expanduser().resolve()
    counts = ply_counts(mesh)
    if counts.get('vertex', 0) <= 0 or counts.get('face', 0) <= 0:
        raise ValueError('PR/F1 mesh protocol requires vertices AND triangle faces')
    metadata_path = mesh.parent/'mesh_extraction.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    check_scene_record(metadata, scene, package)
    recorded_units = UNIT_NAMES.get(metadata.get('units'))
    units = recorded_units if args.mesh_units == 'auto' else args.mesh_units
    if units is None:
        raise ValueError('Unknown mesh units; provide --mesh-units sfm or meters')
    if recorded_units is not None and units != recorded_units:
        raise ValueError('Explicit mesh units disagree with mesh_extraction.json')
    # Extraction records describe mesh.ply, not the adjacent raw fuse.ply.
    recorded_path = metadata.get('mesh', {}).get('path') or metadata.get('output')
    bound_metadata = bool(recorded_path and Path(recorded_path).resolve() == mesh)
    expected_mesh_hash = metadata.get('mesh_sha256') if bound_metadata else None
    alignment_path = (args.alignment or package/'dataset/depth_gt_lidar_sfm/alignment/alignment.json').expanduser().resolve()
    alignment, _, scale = accepted_alignment(alignment_path)
    if alignment.get('sfm_model') and Path(alignment['sfm_model']).resolve() != package/'dataset/aligned_source/sparse/0':
        raise ValueError('GT alignment belongs to a different PACKAGE SfM model')
    raw_gt = Path(alignment['gt_ply']).expanduser().resolve()
    raw_stamp = identity(raw_gt)
    recorded = alignment.get('inputs', {}).get(str(raw_gt), {})
    if any(raw_stamp[k] != recorded.get(k) for k in ('bytes', 'mtime_ns')):
        raise ValueError('Original LiDAR changed since the accepted alignment')
    if ply_counts(raw_gt).get('vertex') != alignment['gt_point_count']:
        raise ValueError('Original LiDAR count differs from accepted alignment')
    native = args.clm_root.expanduser().resolve()/'matrix_geoeval'
    preparer, evaluator = native/'prepare_citygsv2_gt.py', native/'evaluate_citygsv2_mesh.py'
    for path in (preparer, evaluator):
        if not path.is_file():
            raise FileNotFoundError(path)
    meters_per_unit = 1.0 / scale if units == 'sfm' else 1.0
    assets = (args.assets or package/'generated/citygs_mvs_citygsv2'/f'gt035_{units}').expanduser().resolve()
    crop = args.crop_json.expanduser().resolve() if args.crop_json else assets/'crop.json'
    if args.crop_json and not crop.is_file():
        raise FileNotFoundError(crop)
    output = args.output.expanduser().resolve()
    # The native scorer owns this directory and refuses mismatched caches.
    if output.exists() and not (output/'metrics.json').is_file():
        raise ValueError('Scoring output already exists without metrics; choose a new --output')
    dependencies = {key: version(key) for key in ('open3d', 'numpy', 'trimesh', 'matplotlib')}
    invariant = dict(protocol='Crabcity-original-MatrixCity-GT-adapter-v2',
                     scene=scene, package=str(package),
                     alignment=dict(**identity(alignment_path), sha256=sha256(alignment_path)),
                     raw_gt=raw_stamp, original_points=alignment['gt_point_count'],
                     mesh_units=units, meters_per_input_unit=meters_per_unit,
                     gt_voxel_meters=GT_VOXEL_METERS, preparer_sha256=sha256(preparer),
                     adapter_sha256=sha256(Path(__file__)),
                     open3d=dependencies['open3d'], numpy=dependencies['numpy'])
    command = [sys.executable, str(evaluator), '--mesh-path', str(mesh),
               '--gt-ply', str(assets/'gt_ds.ply'), '--gt-manifest', str(assets/'gt_ds.manifest.json'),
               '--crop-json', str(crop), '--transform-path', str(assets/'identity_transform.txt'),
               '--output-dir', str(output), '--scene-name', scene,
               '--meters-per-input-unit', str(meters_per_unit),
               '--expected-gt-voxel-meters', str(GT_VOXEL_METERS), '--tau-multiplier', '1.5',
               '--skip-colored-pointclouds', '--skip-plots']
    command += (['--official-random-sampling'] if args.official_random_sampling
                else ['--sampling-seed', str(args.sampling_seed)])
    return dict(scene=scene, package=str(package), mesh=str(mesh), mesh_identity=identity(mesh), expected_mesh_sha256=expected_mesh_hash,
                mesh_metadata_sha256=sha256(metadata_path) if metadata_path.is_file() else None,
                mesh_vertices=counts['vertex'], mesh_faces=counts['face'],
                requested_surface_samples=counts['vertex'] + counts['face'],
                alignment=str(alignment_path), raw_gt=str(raw_gt), scale_gt_to_sfm=scale,
                assets=str(assets), crop=str(crop), output=str(output),
                preparer=str(preparer), evaluator=str(evaluator),
                evaluator_sha256=sha256(evaluator), invariant=invariant, dependencies=dependencies,
                crop_policy=('caller-provided ROI in the mesh coordinate frame' if args.crop_json
                             else 'full original aligned GT bounds, padded by one GT voxel; independent of prediction'),
                temporary_aligned_gt_bytes=24 * alignment['gt_point_count'],
                prepare_only=args.prepare_only, evaluation_command=command,
                rendering_required=False)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'Another process holds the evaluation/GT lock: {path}') from None
        yield


def export_aligned_gt(reference, path, units, chunk_size=262144):
    """Float64 export of every original registered point; no crop or subsampling."""
    header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {reference.count}\n'
              'property double x\nproperty double y\nproperty double z\nend_header\n')
    lo, hi, count = np.full(3, np.inf), np.full(3, -np.inf), 0
    started, last_print = time.perf_counter(), time.perf_counter()
    with Path(path).open('wb') as stream:
        stream.write(header.encode('ascii'))
        for _, metric in reference.chunks(chunk_size):
            points = metric * reference.scale if units == 'sfm' else metric
            if not np.isfinite(points).all():
                raise ValueError('Original GT has non-finite coordinates; no silent removal')
            lo, hi = np.minimum(lo, points.min(axis=0)), np.maximum(hi, points.max(axis=0))
            np.asarray(points, dtype='<f8').tofile(stream)
            count += len(points)
            now = time.perf_counter()
            if now - last_print >= 10:
                print(f'Aligned GT: {count:,}/{reference.count:,}; {now-started:.1f}s', flush=True)
                last_print = now
    if count != reference.count:
        raise ValueError('Not every original GT point was exported')
    reference.verify_unchanged()
    return np.stack((lo, hi))


def full_gt_crop(bounds, padding):
    lo, hi = np.asarray(bounds) + np.array([[-padding], [padding]])
    return dict(class_name='SelectionPolygonVolume', version_major=1, version_minor=0,
                orthogonal_axis='Z', axis_min=float(lo[2]), axis_max=float(hi[2]),
                bounding_polygon=[[float(lo[0]), float(lo[1]), 0.0],
                                  [float(hi[0]), float(lo[1]), 0.0],
                                  [float(hi[0]), float(hi[1]), 0.0],
                                  [float(lo[0]), float(hi[1]), 0.0]])


def run_native(command):
    print('+ ' + shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def verify_inputs(plan):
    if (identity(plan['mesh']) != plan['mesh_identity']
            or identity(plan['raw_gt']) != plan['invariant']['raw_gt']
            or sha256(plan['alignment']) != plan['invariant']['alignment']['sha256']
            or sha256(plan['preparer']) != plan['invariant']['preparer_sha256']
            or sha256(plan['evaluator']) != plan['evaluator_sha256']):
        raise ValueError('Mesh, GT, alignment or native program changed during preparation')
    if plan['mesh_metadata_sha256'] is not None and sha256(
            Path(plan['mesh']).parent/'mesh_extraction.json') != plan['mesh_metadata_sha256']:
        raise ValueError('Mesh units/extraction record changed during preparation')


def prepare_assets(plan, *, chunk_size=262144):
    assets = Path(plan['assets'])
    if assets.exists():
        if not (assets/'.complete').is_file():
            raise ValueError(f'Incomplete GT assets; choose a new --assets or remove the interrupted cache: {assets}')
        report = json.loads((assets/'assets.json').read_text())
        if report['invariant'] != plan['invariant']:
            raise ValueError('GT asset inputs/program changed; choose a new --assets')
        for name, digest in report['files_sha256'].items():
            if sha256(assets/name) != digest:
                raise ValueError(f'GT asset changed: {assets/name}')
        print(f'Reusing prepared 0.35 m GT: {assets}', flush=True)
        return report
    reference = ReferencePoints(plan['alignment'], reference_ply=plan['raw_gt'])
    assets.mkdir()
    try:
        temporary_gt = assets/'.aligned_gt_temporary.ply'
        bounds = export_aligned_gt(reference, temporary_gt, plan['invariant']['mesh_units'], chunk_size)
        command = [sys.executable, plan['preparer'], '--input-ply', str(temporary_gt),
                   '--output-ply', str(assets/'gt_ds.ply'),
                   '--manifest-path', str(assets/'gt_ds.manifest.json'),
                   '--voxel-meters', str(GT_VOXEL_METERS),
                   '--meters-per-input-unit', str(plan['invariant']['meters_per_input_unit'])]
        verify_inputs(plan)
        run_native(command)
        native_report = json.loads((assets/'gt_ds.manifest.json').read_text())
        if (native_report['input_points'] != reference.count
                or native_report['output_points'] != ply_counts(assets/'gt_ds.ply').get('vertex')
                or native_report['output_points'] < 2):
            raise ValueError('Native GT preparation point-count verification failed')
        padding = GT_VOXEL_METERS / plan['invariant']['meters_per_input_unit']
        write_json(assets/'crop.json', full_gt_crop(bounds, padding))
        np.savetxt(assets/'identity_transform.txt', np.eye(4), fmt='%.17g')
        reference.verify_unchanged()
        verify_inputs(plan)
        temporary_gt.unlink()
        report = dict(status='complete', invariant=plan['invariant'],
                      bounds_all_original_gt=bounds.tolist(),
                      crop_policy='all original GT bounds padded by one GT voxel; independent of prediction',
                      temporary_aligned_input_removed=True, original_points=reference.count,
                      prepared_points=native_report['output_points'],
                      preparation_command=command,
                      files_sha256={name: sha256(assets/name) for name in
                                    ('gt_ds.ply', 'gt_ds.manifest.json', 'crop.json', 'identity_transform.txt')})
        write_json(assets/'assets.json', report)
        (assets/'.complete').touch()
        return report
    except BaseException:
        # Only this invocation's newly created cache is removed. SIGKILL leaves
        # an incomplete directory, which is rejected rather than reused.
        shutil.rmtree(assets)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', help='Case-sensitive scene directory name (default: Gymnasium)')
    parser.add_argument('--package', type=Path)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--mesh-units', choices=('auto', 'sfm', 'meters'), default='auto')
    parser.add_argument('--alignment', type=Path, help='Default: selected PACKAGE/dataset/depth_gt_lidar_sfm/alignment/alignment.json')
    parser.add_argument('--clm-root', type=Path, default=CLM_ROOT)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--crop-json', type=Path, help='Optional fixed ROI, in the same coordinates as the mesh')
    parser.add_argument('--output', type=Path, required=True)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument('--sampling-seed', type=int, default=20260819)
    sampling.add_argument('--official-random-sampling', action='store_true')
    parser.add_argument('--chunk-size', type=int, default=262144)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.chunk_size <= 0:
        parser.error('--chunk-size must be positive')
    plan = preflight(args)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return plan
    if plan['expected_mesh_sha256'] and sha256(plan['mesh']) != plan['expected_mesh_sha256']:
        raise ValueError('Mesh SHA-256 differs from its extraction record')
    output, assets = Path(plan['output']), Path(plan['assets'])
    with lock(output.parent/f'.{output.name}.lock'):
        with lock(assets.parent/f'.{assets.name}.lock'):
            gt = prepare_assets(plan, chunk_size=args.chunk_size)
        verify_inputs(plan)
        if args.prepare_only:
            return gt
        run_native(plan['evaluation_command'])
        metrics = json.loads((output/'metrics.json').read_text())
        if metrics['status'] != 'complete' or metrics['point_counts']['gt_full_before_crop'] != gt['prepared_points']:
            raise ValueError('Native scorer did not evaluate the complete prepared GT')
        write_json(output/'scene_adapter.json', dict(plan=plan, gt_assets=gt))
        summary = {key: metrics[key] for key in ('precision', 'recall', 'f1', 'tau_meters_scoring_frame')}
        print(json.dumps(dict(metrics=str(output/'metrics.json'), **summary), indent=2), flush=True)
        return metrics


if __name__ == '__main__':
    main()
