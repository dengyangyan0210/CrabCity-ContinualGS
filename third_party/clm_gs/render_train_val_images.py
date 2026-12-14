#!/usr/bin/env python3
import csv
import json
import os
import sys
from argparse import ArgumentParser

import torch
from PIL import Image
from tqdm import tqdm
from torchvision.transforms.functional import to_tensor

from arguments import (
    AuxiliaryParams,
    ModelParams,
    PipelineParams,
    OptimizationParams,
    BenchmarkParams,
    DebugParams,
    init_args,
)
from render_bigcity_images import render_single_image
from scene import load_scene_info_for_rendering
from scene.cameras import Camera
from strategies.clm_offload import GaussianModelCLMOffload
from utils.image_utils import psnr
from utils.loss_utils import ssim
from utils.system_utils import searchForMaxIteration
import utils.general_utils as utils


def camera_from_info(idx, info, height, width):
    dummy = torch.empty((3, height, width), dtype=torch.uint8)
    return Camera(
        colmap_id=info.uid,
        R=info.R,
        T=info.T,
        FoVx=info.FovX,
        FoVy=info.FovY,
        image=dummy,
        gt_alpha_mask=None,
        image_name=info.image_name,
        uid=idx,
        offload=True,
        cx=None if info.cx is None else info.cx * width / info.width,
        cy=None if info.cy is None else info.cy * height / info.height,
    )


def render_split(name, cameras, gaussians, background, args, height, width, save_gt=False):
    out_dir = os.path.join(args.output_dir, "renders" if save_gt else name)
    gt_dir = os.path.join(args.output_dir, "gt") if save_gt else None
    os.makedirs(out_dir, exist_ok=True)
    if gt_dir:
        os.makedirs(gt_dir, exist_ok=True)
    if args.limit > 0:
        cameras = cameras[: args.limit]

    for idx, info in enumerate(tqdm(cameras, desc=f"render {name}")):
        filename = f"{idx:04d}_{info.image_name}.png"
        save_path = os.path.join(out_dir, filename)
        if not (args.skip_existing and os.path.exists(save_path)):
            camera = camera_from_info(idx, info, height, width)
            with torch.no_grad():
                render_single_image(camera, gaussians, background, save_path, args)
        if gt_dir:
            gt_path = os.path.join(gt_dir, filename)
            if not (args.skip_existing and os.path.exists(gt_path)):
                with Image.open(info.image_path) as image:
                    image.convert("RGB").save(gt_path)

    return len(cameras), out_dir, gt_dir


@torch.inference_mode()
def evaluate_saved_images(render_dir, gt_dir, device):
    import lpips

    render_names = sorted(name for name in os.listdir(render_dir) if name.endswith(".png"))
    gt_names = sorted(name for name in os.listdir(gt_dir) if name.endswith(".png"))
    if not render_names or render_names != gt_names:
        raise RuntimeError("Render/GT PNG sets are empty or do not match")

    lpips_vgg = lpips.LPIPS(net="vgg", verbose=False).eval().to(device)
    rows = []
    for filename in tqdm(render_names, desc="metrics val"):
        render_path = os.path.join(render_dir, filename)
        gt_path = os.path.join(gt_dir, filename)
        with Image.open(render_path) as image:
            rendered = to_tensor(image.convert("RGB")).to(device)
        with Image.open(gt_path) as image:
            gt = to_tensor(image.convert("RGB")).to(device)
        if rendered.shape != gt.shape:
            raise RuntimeError(
                f"Shape mismatch for {filename}: render={tuple(rendered.shape)} gt={tuple(gt.shape)}"
            )

        rendered_batch = rendered.unsqueeze(0)
        gt_batch = gt.unsqueeze(0)
        rows.append(
            {
                "image": os.path.splitext(filename[5:])[0],
                "psnr_db": psnr(rendered, gt).mean().item(),
                "ssim": ssim(rendered_batch, gt_batch).item(),
                "lpips_vgg": lpips_vgg(
                    rendered_batch, gt_batch, normalize=True
                ).item(),
                "render": os.path.abspath(render_path),
                "gt": os.path.abspath(gt_path),
            }
        )

    aggregate = {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("psnr_db", "ssim", "lpips_vgg")
    }
    return rows, aggregate


def write_metrics(
    output_dir, rows, aggregate, iteration, checkpoint, llffhold, eval_list
):
    split_rule = (
        {
            "eval_list": os.path.abspath(eval_list),
            "rule": "Exact image basename membership in explicit eval list",
        }
        if eval_list
        else {
            "llffhold": llffhold,
            "rule": f"COLMAP registered images sorted by image_name; index % {llffhold} == 0",
        }
    )
    result = {
        "iteration": iteration,
        "checkpoint": checkpoint,
        "split": {
            "name": "val",
            "count": len(rows),
            "eval": True,
            **split_rule,
        },
        "metric_conventions": {
            "psnr_db": "mean of per-channel PSNR, matching CLM-GS train.py",
            "ssim": "CLM-GS utils.loss_utils.ssim, 11x11 Gaussian window",
            "lpips_vgg": "lpips 0.1, VGG backbone, normalize=True",
        },
        "aggregate": aggregate,
        "per_image": rows,
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as file:
        json.dump(result, file, indent=2)
    with open(os.path.join(output_dir, "metrics.csv"), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(output_dir, "results.txt"), "w") as file:
        file.write(f"iteration: {iteration}\n")
        file.write(f"val_images: {len(rows)}\n")
        for key, value in aggregate.items():
            file.write(f"{key}: {value:.10f}\n")


def load_saved_gaussians(gaussians, args):
    if args.load_pt_path:
        gaussians.load_tensors(args.load_pt_path)
        return args.iteration, args.load_pt_path

    if args.load_ply_path:
        gaussians.load_ply(args.load_ply_path)
        return args.iteration, args.load_ply_path

    if args.iteration == -1:
        tensor_root = os.path.join(args.model_path, "saved_tensors")
        ply_root = os.path.join(args.model_path, "point_cloud")
        if os.path.isdir(tensor_root):
            iteration = searchForMaxIteration(tensor_root)
            path = os.path.join(tensor_root, f"iteration_{iteration}")
            gaussians.load_tensors(path)
            return iteration, path
        iteration = searchForMaxIteration(ply_root)
    else:
        iteration = args.iteration

    tensor_path = os.path.join(args.model_path, "saved_tensors", f"iteration_{iteration}")
    if os.path.isdir(tensor_path):
        gaussians.load_tensors(tensor_path)
        return iteration, tensor_path

    ply_path = os.path.join(args.model_path, "point_cloud", f"iteration_{iteration}")
    gaussians.load_ply(ply_path)
    return iteration, ply_path


def main():
    parser = ArgumentParser(description="Render train/val cameras from a saved CLM-GS PLY")
    AuxiliaryParams(parser)
    lp = ModelParams(parser)
    OptimizationParams(parser)
    PipelineParams(parser)
    BenchmarkParams(parser)
    DebugParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--split", choices=("all", "train", "val"), default="all")
    parser.add_argument("--metrics", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    if args.metrics and args.split != "val":
        parser.error("--metrics requires --split val")
    args.save_video = False

    if not (args.clm_offload or args.naive_offload or args.no_offload):
        args.clm_offload = True
    init_args(args)
    args = utils.get_args()
    torch.cuda.set_device(args.gpu)

    if args.output_dir is None:
        args.output_dir = os.path.join(args.model_path, "renders_train_val")
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = open(os.path.join(args.output_dir, "render_train_val.log"), "w")
    utils.set_log_file(log_file)

    scene_info, _ = load_scene_info_for_rendering(args)
    all_cameras = scene_info.train_cameras + scene_info.test_cameras
    height = min(cam.height for cam in all_cameras)
    width = min(cam.width for cam in all_cameras)
    utils.set_img_size(height, width)

    gaussians = GaussianModelCLMOffload(
        sh_degree=lp.extract(args).sh_degree,
        only_for_rendering=True,
    )
    iteration, loaded_path = load_saved_gaussians(gaussians, args)
    utils.print_rank_0(f"Loaded Gaussians from {loaded_path}")
    gaussians.active_sh_degree = gaussians.max_sh_degree

    background = None
    if args.white_background:
        background = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")

    rendered_train = rendered_val = 0
    if args.split in ("all", "train"):
        rendered_train, _, _ = render_split(
            "train", scene_info.train_cameras, gaussians, background, args, height, width
        )
    if args.split in ("all", "val"):
        rendered_val, render_dir, gt_dir = render_split(
            "val",
            scene_info.test_cameras,
            gaussians,
            background,
            args,
            height,
            width,
            save_gt=args.metrics,
        )
        if args.metrics:
            rows, aggregate = evaluate_saved_images(render_dir, gt_dir, f"cuda:{args.gpu}")
            write_metrics(
                args.output_dir,
                rows,
                aggregate,
                iteration,
                loaded_path,
                args.llffhold,
                args.eval_list,
            )
    log_file.write(f"Loaded iteration={iteration} path={loaded_path}\n")
    log_file.write(f"Rendered train={rendered_train} val={rendered_val}\n")
    log_file.close()


if __name__ == "__main__":
    main()
