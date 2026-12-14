#!/usr/bin/env python3
"""Validate BASE input, or build a BASE-visible subset of packaged aligned SfM.

This filters an existing reconstruction; it does not retriangulate a BASE-only
reconstruction. Original calibration, poses, point coordinates and feature indices
are retained. UPDATE cameras and tracks are removed. No LiDAR is read.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.clm_gs.data_tools import read_images, read_names, sha256

FILES = ('cameras.bin', 'images.bin', 'points3D.bin', 'points3D.ply')
OBSERVATION = np.dtype([('x', '<f8'), ('y', '<f8'), ('point', '<i8')])


def scene_context(scene=None, package=None):
    package = package or os.environ.get('PACKAGE')
    scene = scene or os.environ.get('SCENE') or (Path(package).name if package else 'Gymnasium')
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', scene):
        raise ValueError(f'Invalid scene directory name: {scene}')
    dataset = Path(os.environ.get('DATASET_ROOT', './data/CrabCity'))
    return scene, Path(package or dataset/scene).expanduser().resolve()


def check_scene_record(record, scene, package):
    if record.get('scene') is not None and record['scene'] != scene:
        raise ValueError(f"Scene mismatch: selected {scene}, artifact belongs to {record['scene']}")
    if record.get('package') is not None and Path(record['package']).resolve() != Path(package).resolve():
        raise ValueError('Selected PACKAGE differs from artifact scene package')


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError('Truncated COLMAP model')
    return data


def image_records(path):
    with path.open('rb') as stream:
        count, = struct.unpack('<Q', read_exact(stream, 8))
        for _ in range(count):
            header = read_exact(stream, 64)
            raw_name = bytearray()
            while (byte := read_exact(stream, 1)) != b'\0':
                raw_name.extend(byte)
            size, = struct.unpack('<Q', read_exact(stream, 8))
            yield header, bytes(raw_name), read_exact(stream, size * 24)
        if stream.read(1):
            raise ValueError(f'Trailing bytes: {path}')


def validate_source(package, source):
    base = set(read_names(package/'manifests/base.txt'))
    update = set(read_names(package/'manifests/update_all.txt'))
    if base & update:
        raise ValueError('BASE and UPDATE lists overlap')
    for name in FILES:
        if not (source/'sparse/0'/name).is_file() or not (source/'sparse/0'/name).stat().st_size:
            raise FileNotFoundError(source/'sparse/0'/name)
    images = read_images(source/'sparse/0/images.bin')
    aligned = read_images(package/'dataset/aligned_source/sparse/0/images.bin')
    if set(images) != base or any(images[name] != aligned.get(name) for name in base):
        raise ValueError('SOURCE must match current BASE names, aligned image IDs, poses and camera IDs')
    return images


def subset_model(aligned, output, selected):
    """Stream binary records; retain points with >=2 BASE observations."""
    output.mkdir(parents=True)
    selected_ids = {record[0] for record in selected.values()}
    retained = set()
    ply_header = ('ply\nformat binary_little_endian 1.0\nelement vertex {count:020d}\n'
                  'property float x\nproperty float y\nproperty float z\n'
                  'property float nx\nproperty float ny\nproperty float nz\n'
                  'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with (aligned/'points3D.bin').open('rb') as src, (output/'points3D.bin').open('wb') as dst, \
            (output/'points3D.ply').open('wb') as ply:
        total, = struct.unpack('<Q', read_exact(src, 8))
        dst.write(struct.pack('<Q', 0))
        ply.write(ply_header.format(count=0).encode('ascii'))
        for _ in range(total):
            raw = read_exact(src, 43)
            point_id, x, y, z, r, g, b, error = struct.unpack('<QdddBBBd', raw)
            size, = struct.unpack('<Q', read_exact(src, 8))
            tracks = np.frombuffer(read_exact(src, size * 8), dtype='<i4').reshape(-1, 2)
            keep = [i for i, (image_id, _) in enumerate(tracks) if int(image_id) in selected_ids]
            if len(keep) < 2:
                continue
            if point_id in retained or point_id > np.iinfo(np.int64).max:
                raise ValueError('Duplicate/out-of-range COLMAP point ID')
            retained.add(point_id)
            dst.write(raw)
            dst.write(struct.pack('<Q', len(keep)))
            dst.write(tracks[keep].tobytes())
            ply.write(struct.pack('<6f3B', x, y, z, 0, 0, 0, r, g, b))
        if src.read(1):
            raise ValueError('Trailing bytes in points3D.bin')
        if not retained:
            raise ValueError('No SfM point has two BASE observations; supply a prepared SOURCE')
        dst.seek(0)
        dst.write(struct.pack('<Q', len(retained)))
        ply.seek(0)
        ply.write(ply_header.format(count=len(retained)).encode('ascii'))
    retained_array = np.sort(np.fromiter(retained, dtype=np.int64))
    with (output/'images.bin').open('wb') as dst:
        dst.write(struct.pack('<Q', len(selected)))
        for header, raw_name, observations in image_records(aligned/'images.bin'):
            if raw_name.decode('utf-8') not in selected:
                continue
            obs = np.frombuffer(observations, dtype=OBSERVATION).copy()
            indices = np.searchsorted(retained_array, obs['point'])
            valid = retained_array[np.minimum(indices, len(retained_array)-1)] == obs['point']
            obs['point'][~valid] = -1
            dst.write(header + raw_name + b'\0' + struct.pack('<Q', len(obs)))
            dst.write(obs.tobytes())
    shutil.copy2(aligned/'cameras.bin', output/'cameras.bin')
    return len(retained)


def ensure_source(package, source):
    package, source = Path(package).resolve(), Path(source).resolve()
    cache = package/'generated/citygs_mvs_base_source'
    if source != cache:
        images = validate_source(package, source)
        return dict(source=str(source), base_images=len(images), preparation='existing BASE reconstruction')
    aligned = package/'dataset/aligned_source/sparse/0'
    inputs = [aligned/name for name in FILES[:3]] + [package/'manifests'/name
                                                    for name in ('base.txt', 'update_all.txt')]
    invariant = dict(schema_version=1, method='aligned SfM subset; no retriangulation',
                     minimum_base_track_length=2, inputs={str(p): sha256(p) for p in inputs})
    cache.parent.mkdir(parents=True, exist_ok=True)
    with (cache.parent/'.citygs_mvs_base_source.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if source.exists():
            report = json.loads((source/'source.json').read_text())
            if (report['invariant'] != invariant or not (source/'.complete').is_file()
                    or any(sha256(source/'sparse/0'/name) != report['files_sha256'][name] for name in FILES)):
                raise ValueError('Generated SOURCE cache changed/incomplete; select a new PACKAGE or explicit SOURCE')
            validate_source(package, source)
            return report
        base = set(read_names(package/'manifests/base.txt'))
        update = set(read_names(package/'manifests/update_all.txt'))
        images = read_images(aligned/'images.bin')
        if base & update or not base <= images.keys():
            raise ValueError('Invalid BASE/UPDATE manifests or missing aligned cameras')
        selected = {name: record for name, record in images.items() if name in base}
        temporary = Path(tempfile.mkdtemp(prefix='.base-source-', dir=cache.parent))
        try:
            count = subset_model(aligned, temporary/'sparse/0', selected)
            report = dict(source=str(source), base_images=len(selected), points=count, invariant=invariant,
                          preparation='packaged aligned SfM filtered to BASE-visible points; not BASE-only SfM',
                          files_sha256={name: sha256(temporary/'sparse/0'/name) for name in FILES})
            (temporary/'source.json').write_text(json.dumps(report, indent=2) + '\n')
            (temporary/'.complete').touch()
            validate_source(package, temporary)
            if any(sha256(p) != invariant['inputs'][str(p)] for p in inputs):
                raise ValueError('SfM/manifests changed during preparation')
            temporary.rename(source)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(ensure_source(args.package, args.source), indent=2))


if __name__ == '__main__':
    main()
