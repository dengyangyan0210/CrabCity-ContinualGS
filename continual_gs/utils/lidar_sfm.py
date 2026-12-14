"""Bounded-memory PLY access, COLMAP cameras and LiDAR -> SfM registration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import numpy as np


def transform_points(points, matrix):
    return np.asarray(points, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


class PLYPoints:
    def __init__(self, path):
        from plyfile import PlyData

        self.path = Path(path).resolve()
        # The 411M-point Gymnasium cloud must stay on disk, including its RGB.
        with self.path.open("rb") as stream:
            if stream.readline().strip() != b"ply" or b"binary_" not in stream.readline():
                raise ValueError("Expected a binary PLY for bounded-memory processing")
        self.vertices = PlyData.read(str(self.path), mmap="r")["vertex"].data
        if not {"x", "y", "z"} <= set(self.vertices.dtype.names):
            raise ValueError("PLY vertex element must contain x, y, z")
        if len(self.vertices) < 3:
            raise ValueError("Point cloud contains fewer than three points")

    def read(self, selection):
        vertices = self.vertices[selection]
        return np.column_stack([vertices[name] for name in ("x", "y", "z")]).astype(np.float64)

    def sample(self, max_points):
        step = max(1, math.ceil(len(self.vertices) / max_points))
        points = self.read(slice(None, None, step))
        return points[np.isfinite(points).all(axis=1)]


def read_origin(path):
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#"):
            continue
        try:
            values = np.asarray([float(value) for value in line.split()])
        except ValueError:
            continue
        if values.shape == (3,) and np.isfinite(values).all():
            return values
    raise ValueError(f"No finite XYZ origin found in {path}")


def read_sfm_points(model, max_points=300000, min_track=3, max_error=2.0):
    """Read XYZ only; skip tracks without retaining millions of observations."""
    path = Path(model) / "points3D.bin"
    points = []
    with path.open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        step = max(1, math.ceil(count / max_points))
        for index in range(count):
            record = struct.unpack("<QdddBBBdQ", stream.read(51))
            track = record[-1]
            stream.seek(8 * track, 1)
            if index % step == 0 and track >= min_track and 0 <= record[-2] <= max_error:
                points.append(record[1:4])
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points[np.isfinite(points).all(axis=1)]


def quaternion_rotation(qvec):
    q = np.asarray(qvec, dtype=np.float64)
    if not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1, atol=1e-5):
        raise ValueError("Invalid COLMAP quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                     [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                     [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y]])


def read_views(model, image_dir=None, image_list=None):
    """Use the same optimized PINHOLE intrinsics/extrinsics as CLM-GS."""
    from PIL import Image

    cameras = {}
    with (Path(model) / "cameras.bin").open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            camera_id, kind, width, height = struct.unpack("<iiQQ", stream.read(24))
            if kind == 0:  # SIMPLE_PINHOLE
                f, cx, cy = struct.unpack("<3d", stream.read(24))
                fx = fy = f
            elif kind == 1:  # PINHOLE
                fx, fy, cx, cy = struct.unpack("<4d", stream.read(32))
            else:
                raise ValueError("Undistort images/model first; only PINHOLE/SIMPLE_PINHOLE are supported")
            if min(width, height, fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
                raise ValueError(f"Invalid camera {camera_id}")
            cameras[camera_id] = (width, height, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]))
    views = []
    with (Path(model) / "images.bin").open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            header = struct.unpack("<i7di", stream.read(64))
            name = bytearray()
            while True:
                char = stream.read(1)
                if not char:
                    raise ValueError("Truncated COLMAP image name")
                if char == b"\0":
                    break
                name.extend(char)
            name = name.decode("utf-8")
            observations, = struct.unpack("<Q", stream.read(8))
            stream.seek(observations * 24, 1)
            width, height, K = cameras[header[-1]]
            matrix = np.eye(4)
            matrix[:3, :3] = quaternion_rotation(header[1:5])
            matrix[:3, 3] = header[5:8]
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite camera pose: {name}")
            views.append({"id": header[0], "name": name, "K": K.copy(),
                          "T_w2c": matrix, "width": width, "height": height})
    names = {view["name"] for view in views}
    if len(names) != len(views) or len({Path(name).stem for name in names}) != len(names):
        raise ValueError("Duplicate image names/stems would collide in depth outputs")
    if image_list is not None:
        selected = Path(image_list).read_text().splitlines()
        if not selected or any(not name for name in selected) or len(set(selected)) != len(selected):
            raise ValueError("Image list must contain unique nonempty names")
        if not set(selected) <= names:
            raise ValueError(f"Images absent from COLMAP: {sorted(set(selected) - names)[:5]}")
        views = [view for view in views if view["name"] in set(selected)]
    for view in views:
        if Path(view["name"]).name != view["name"]:
            raise ValueError("Expected plain image filenames")
        if image_dir is not None:
            with Image.open(Path(image_dir) / view["name"]) as image:
                width, height = image.size
            view["K"][0] *= width / view["width"]
            view["K"][1] *= height / view["height"]
            view["width"], view["height"] = width, height
    return sorted(views, key=lambda view: view["id"])


def similarity_scale(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Expected a finite 4x4 similarity transform")
    singular = np.linalg.svd(matrix[:3, :3], compute_uv=False)
    scale = float(singular.mean())
    if scale <= 0 or not np.allclose(singular, scale, rtol=1e-5) or np.linalg.det(matrix[:3, :3]) <= 0:
        raise ValueError("Transform must have positive uniform scale and a proper rotation")
    return scale


def distance_report(points, tree, matrix, threshold):
    distances, _ = tree.query(transform_points(points, matrix), workers=1)
    inside = distances <= threshold
    return {"count": len(points), "inliers": int(inside.sum()), "fitness": float(inside.mean()),
            "inlier_rmse": float(np.sqrt(np.mean(distances[inside] ** 2))) if inside.any() else None,
            "median_distance": float(np.median(distances)),
            "clipped_rmse": float(np.sqrt(np.mean(np.minimum(distances, threshold) ** 2)))}


def align_gt_to_sfm(cloud, args, output):
    """Register sparse SfM to dense LiDAR, then invert to get GT -> SfM."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    output = Path(output)
    output.mkdir(parents=True)
    initial = np.eye(4)
    if args.init_transform is not None:
        initial = np.loadtxt(args.init_transform)
    else:
        initial[:3, 3] = -read_origin(args.origin_file)
    initial_scale = similarity_scale(initial)
    if args.registration == "rigid" and not np.isclose(initial_scale, 1, atol=1e-6):
        raise ValueError("Use similarity registration for a scaled initial transform")
    lidar = transform_points(cloud.sample(args.alignment_max_points), initial)
    sfm = read_sfm_points(args.sfm_model, args.sfm_max_points, args.min_track_length, args.max_reprojection_error)
    if len(lidar) < 100 or len(sfm) < 100:
        raise ValueError("Not enough valid LiDAR/SfM points for registration")
    # Reject remote triangulation outliers using the actual LiDAR footprint.
    margin = max(args.voxel_sizes) * 3
    sfm = sfm[((sfm >= lidar.min(0)-margin) & (sfm <= lidar.max(0)+margin)).all(1)]
    if len(sfm) < 100:
        raise ValueError("No meaningful overlap after origin/initial transform; check coordinate frames")
    # Hold out 20% of sampled SfM geometry; it is never used to fit ICP.
    holdout = np.arange(len(sfm)) % 5 == 0
    fit, validation = sfm[~holdout], sfm[holdout]
    tree = cKDTree(lidar)
    before = distance_report(validation, tree, np.eye(4), args.validation_distance)
    if before["inliers"] < 20:
        raise ValueError("Initial alignment has no overlap; provide a valid --init-transform")

    def point_cloud(points):
        result = o3d.geometry.PointCloud()
        result.points = o3d.utility.Vector3dVector(points)
        return result

    source, target = point_cloud(fit), point_cloud(lidar)
    correction = np.eye(4)
    stages = []
    for voxel in args.voxel_sizes:
        source_down, target_down = source.voxel_down_sample(voxel), target.voxel_down_sample(voxel)
        distance = voxel * 2
        if args.registration == "rigid":
            target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.5, max_nn=40))
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane(
                o3d.pipelines.registration.HuberLoss(k=distance * .25))
        else:
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint(True)
        result = o3d.pipelines.registration.registration_icp(
            source_down, target_down, distance, correction, estimation,
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=args.icp_iterations))
        correction = result.transformation
        stages.append({"voxel_size": voxel, "fitness": result.fitness, "inlier_rmse": result.inlier_rmse})
        print(f"ICP voxel={voxel:g}: fitness={result.fitness:.4f}, RMSE={result.inlier_rmse:.4f}", flush=True)
    after = distance_report(validation, tree, correction, args.validation_distance)
    matrix = np.linalg.inv(correction) @ initial
    scale = similarity_scale(matrix)
    accepted = (after["fitness"] >= args.min_fitness and after["inliers"] >= 20
                and after["inlier_rmse"] is not None and after["inlier_rmse"] <= args.max_alignment_rmse
                and after["clipped_rmse"] <= before["clipped_rmse"] * 1.02 + 1e-8
                and abs(scale - 1) <= args.max_scale_deviation)
    report = {"accepted": bool(accepted), "gt_ply": str(cloud.path), "sfm_model": str(args.sfm_model.resolve()),
              "gt_point_count": len(cloud.vertices), "gt_sample_count": len(lidar),
              "sfm_fit_count": len(fit), "sfm_validation_count": len(validation),
              "initial_gt_to_sfm": initial.tolist(), "gt_to_sfm": matrix.tolist(),
              "sfm_to_gt": np.linalg.inv(matrix).tolist(), "scale_gt_to_sfm": scale,
              "depth_units": "SfM coordinate units; depth_meters = depth_sfm / scale_gt_to_sfm",
              "registration": args.registration, "stages": stages, "before": before, "after": after,
              "validation_direction": "held-out SfM -> sampled LiDAR (distance in initial SfM frame)",
              "thresholds": {"validation_distance": args.validation_distance, "min_fitness": args.min_fitness,
                             "max_alignment_rmse": args.max_alignment_rmse, "max_scale_deviation": args.max_scale_deviation}}
    report["inputs"] = {}
    for path in (cloud.path, args.sfm_model / "points3D.bin", args.sfm_model / "cameras.bin", args.sfm_model / "images.bin"):
        if path.is_file():
            status = path.stat()
            report["inputs"][str(path.resolve())] = {"bytes": status.st_size, "mtime_ns": status.st_mtime_ns}
    (output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savetxt(output / "gt_to_sfm.txt", matrix, fmt="%.17g", header="X_sfm = matrix @ [X_gt, 1]")
    np.savetxt(output / "sfm_to_gt.txt", np.linalg.inv(matrix), fmt="%.17g")
    # Small inspection artifacts, not another 11 GB copy of the original cloud.
    source.paint_uniform_color([1., .2, .2])
    target.transform(np.linalg.inv(correction))
    target.paint_uniform_color([.2, .7, 1.])
    o3d.io.write_point_cloud(str(output / "sfm_sample.ply"), source.voxel_down_sample(args.voxel_sizes[-1]))
    o3d.io.write_point_cloud(str(output / "gt_aligned_sample.ply"), target.voxel_down_sample(args.voxel_sizes[-1]))
    if not accepted:
        raise RuntimeError(f"Alignment failed quality gates; inspect {output / 'alignment.json'} before generating depth")
    return matrix, report


def build_tiles(cloud, matrix, output, chunk_size=1000000, tile_size=50.):
    """One streaming pass; store aligned float32 XYZ in spatial XY tiles."""
    from tqdm import tqdm

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tiles = {}
    for start in tqdm(range(0, len(cloud.vertices), chunk_size), desc="Align/index LiDAR"):
        points = cloud.read(slice(start, start + chunk_size))
        points = points[np.isfinite(points).all(axis=1)]
        points = transform_points(points, matrix).astype("<f4")
        points = points[np.isfinite(points).all(axis=1)]
        cells = np.floor(points[:, :2] / tile_size).astype(np.int64)
        order = np.lexsort((cells[:, 1], cells[:, 0]))
        points, cells = points[order], cells[order]
        bounds = np.r_[0, np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1)) + 1, len(cells)]
        for left, right in zip(bounds[:-1], bounds[1:]):
            if left == right:
                continue
            filename = f"tile_{cells[left, 0]}_{cells[left, 1]}.bin"
            block = points[left:right]
            with (output / filename).open("ab") as stream:
                block.tofile(stream)
            if filename not in tiles:
                tiles[filename] = {"file": filename, "count": 0, "min": block.min(0), "max": block.max(0)}
            tile = tiles[filename]
            tile["count"] += len(block)
            tile["min"] = np.minimum(tile["min"], block.min(0))
            tile["max"] = np.maximum(tile["max"], block.max(0))
    manifest = []
    for tile in tiles.values():
        if (output / tile["file"]).stat().st_size != tile["count"] * 12:
            raise ValueError("Incomplete aligned tile")
        manifest.append(dict(tile, min=tile["min"].tolist(), max=tile["max"].tolist()))
    if not manifest:
        raise ValueError("No finite LiDAR points")
    (output / "tiles.json").write_text(json.dumps({"format": "little-endian float32 XYZ", "tile_size": tile_size,
                                                  "gt_to_sfm": matrix.tolist(), "tiles": manifest}, indent=2) + "\n")
    (output / ".complete").touch()
    return manifest


def visible_tiles(tiles, view, depth_min, depth_max):
    """Conservative AABB/frustum test, including a pixel-rounding margin."""
    lower = np.array([tile["min"] for tile in tiles], dtype=np.float64)
    upper = np.array([tile["max"] for tile in tiles], dtype=np.float64)
    choices = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    corners = np.where(choices[None].astype(bool), upper[:, None], lower[:, None])
    camera = transform_points(corners.reshape(-1, 3), view["T_w2c"]).reshape(-1, 8, 3)
    x, y, z = camera[..., 0], camera[..., 1], camera[..., 2]
    K, width, height = view["K"], view["width"], view["height"]
    planes = [z - depth_min, K[0, 0]*x + (K[0, 2]+1)*z,
              (width+1-K[0, 2])*z - K[0, 0]*x,
              K[1, 1]*y + (K[1, 2]+1)*z, (height+1-K[1, 2])*z - K[1, 1]*y]
    if np.isfinite(depth_max):
        planes.append(depth_max - z)
    keep = np.ones(len(tiles), dtype=bool)
    for plane in planes:
        keep &= ~np.all(plane < -1e-6, axis=1)
    return np.flatnonzero(keep)


def update_zbuffer(depth, points, K, matrix, depth_min=1e-3, depth_max=np.inf):
    camera = transform_points(points, matrix)
    camera = camera[np.isfinite(camera).all(1) & (camera[:, 2] > depth_min) & (camera[:, 2] < depth_max)]
    if not len(camera):
        return
    u = K[0, 0] * camera[:, 0] / camera[:, 2] + K[0, 2]
    v = K[1, 1] * camera[:, 1] / camera[:, 2] + K[1, 2]
    height, width = depth.shape
    valid = (u >= -.5) & (u < width-.5) & (v >= -.5) & (v < height-.5)
    u, v = np.floor(u[valid]+.5).astype(np.int64), np.floor(v[valid]+.5).astype(np.int64)
    np.minimum.at(depth.ravel(), v * width + u, camera[valid, 2].astype(np.float32))


def project_view(tiles_dir, tiles, view, chunk_size=1000000, depth_min=1e-3, depth_max=np.inf):
    depth = np.full((view["height"], view["width"]), np.inf, dtype=np.float32)
    selected = visible_tiles(tiles, view, depth_min, depth_max)
    for index in selected:
        tile = tiles[index]
        points = np.memmap(Path(tiles_dir) / tile["file"], dtype="<f4", mode="r", shape=(tile["count"], 3))
        for start in range(0, len(points), chunk_size):
            update_zbuffer(depth, points[start:start+chunk_size], view["K"], view["T_w2c"], depth_min, depth_max)
        del points
    return depth, len(selected)
