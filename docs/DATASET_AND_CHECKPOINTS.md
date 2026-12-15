# CrabCity Dataset (`.ply` LiDAR GT) & Pre-Trained Checkpoints Guide

<div align="center">
  <h2>CrabCity: An Aerial-LiDAR Dataset for Continual 3D Gaussian Splatting</h2>
  <p><i>Capture Once. Revisit. Update.</i></p>
  <video controls autoplay loop muted playsinline width="100%" poster="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_poster.jpg">
    <source src="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4" type="video/mp4">
    Your browser does not support the HTML5 video tag.
  </video>
  <p>
    <sub>🎬 <b>CrabCity Benchmark Overview</b> — Auto-playing muted for browser compliance; click 🔊 on the player bar to enable the instrumental soundtrack, or <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4">direct-link / download HD MP4</a>.</sub>
  </p>
</div>

---


This document specifies the exact directory layout, `.ply`-only Airborne LiDAR ground-truth convention, checkpoint tensor format, and direct Hugging Face Hub upload/download workflow for the **CrabCity** 6-scene continual 3DGS benchmark (`17.30 GiB` total dataset + `12` pre-trained checkpoints).

- **GitHub Code Repository**: [https://github.com/dengyangyan0210/CrabCity-ContinualGS](https://github.com/dengyangyan0210/CrabCity-ContinualGS)
- **Hugging Face Dataset Hub**: [https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS)
- **Hugging Face Checkpoints Hub**: [https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints)

---

## 1. Dataset Directory Layout (`$CRABCITY_ROOT`, `17.30 GiB` Total)

For privacy and compact distribution, **only the pre-aligned local-metric `.ply` surface point cloud (`0.35 m` voxel-downsampled, `x/y/z` coordinates only)** is released for Airborne LiDAR ground truth—raw survey `.las` files and redundant per-view depth caches are excluded.

```text
data/CrabCity/
└── <Scene>/
    ├── dataset/
    │   ├── aligned_source/
    │   │   └── sparse/0/                        # Jointly registered COLMAP pinhole model (cameras.bin, images.bin, points3D.bin)
    │   └── images_4/                            # 4x downsampled undistorted UAV RGB imagery (packed as <Scene>_images_4.tar on HF)
    ├── lidar_gt/
    │   ├── <Scene>_lidar_gt_035m_sfm.ply        # Metric Airborne LiDAR GT point cloud (.ply) pre-aligned to aligned_source (T = I)
    │   ├── full_scene_crop.json                 # Official full-scene SelectionPolygonVolume
    │   └── update_roi_crop.json                 # Official Update-ROI SelectionPolygonVolume (also in configs/update_roi_crops/)
    ├── manifests/
    │   ├── base_gauu_ratio01/                   # Initial historical sortie split (train.txt, eval.txt)
    │   └── update_gauu_ratio01_citygsmvs_100k_v2/
    │       ├── base_train.txt                   # Historical training views (B_train)
    │       ├── update_train.txt                 # New incremental sortie training views (U_train)
    │       ├── base_eval.txt                    # Quarantined historical test views (B_eval, 10% hold-out)
    │       ├── update_eval.txt                  # Quarantined incremental test views (U_eval, 10% hold-out)
    │       └── eval.txt                         # Union of base_eval.txt + update_eval.txt
    └── coverage_masks/                          # Pixel-level Shared / New_Pure / New_Weak masks (.npz) for U_eval
```

### Coordinate & Metric Evaluation Convention (`T = I`)
All COLMAP camera poses in `dataset/aligned_source/sparse/0` and `<Scene>_lidar_gt_035m_sfm.ply` share the **exact same pre-aligned metric coordinate frame** (`T = I_4`, unit scale `1.0`). Zero post-hoc ICP registration is applied during 3D Mesh `Precision / Recall / F1` evaluation.

---

## 2. Pre-Trained Checkpoint Format (`$CHECKPOINT_ROOT`)

```text
checkpoints/
└── <Scene>/
    ├── initial_100k/
    │   └── iteration_99997/                     # Initial 100k Base 3DGS model (xyz.pt, opacity.pt, scaling.pt, rotation.pt, parameters.pt)
    └── continual_30k/
        ├── saved_tensors_pre_mutation/
        │   └── iteration_29997/                 # Updated 30k 3DGS geometry + purified shared base colors f_0
        ├── chrono_solar_pyramid.pt              # Sortie-segmented dual-scale (2.5m + 0.35m) surface-voxel appearance grids & W_v
        └── chrono_mm_stats.json                 # Phase-II MM convergence log
```

---

## 3. Direct Resumable Upload to Hugging Face Hub (Maintainer Guide)

`scripts/upload_to_huggingface.py` streams `.ply` LiDAR GT files, COLMAP models, and `.pt` checkpoints **directly from disk to Hugging Face LFS without duplicating 100+ GiB of staging tarballs** (only packing `<Scene>_images_4.tar` one scene at a time in `/tmp`, requiring `< 2.5 GiB` peak temporary disk space):

```bash
# Step 1: Authenticate with a Hugging Face Write Token (https://huggingface.co/settings/tokens)
huggingface-cli login
# (or export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx")

# Step 2: Dry-run audit (verifies all 6 scenes' RGB/SfM, .ply LiDAR GT, and 12 checkpoints, 0 network writes)
python scripts/upload_to_huggingface.py --dry-run \
    --local-ssd-root /path/to/Crabcity_s

# Step 3A: Upload all 6 scenes' Dataset (RGB + SfM + .ply LiDAR GT ONLY = 17.30 GiB total)
python scripts/upload_to_huggingface.py --target dataset \
    --local-ssd-root /path/to/Crabcity_s \
    --hf-dataset-repo yangyan0210/CrabCity-ContinualGS

# Step 3B: Upload all 12 Pre-Trained Checkpoints (Initial 100k + Continual Full 30k)
python scripts/upload_to_huggingface.py --target checkpoints \
    --local-ssd-root /path/to/Crabcity_s \
    --hf-models-repo yangyan0210/CrabCity-ContinualGS-Checkpoints
```
