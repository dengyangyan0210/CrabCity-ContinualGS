# CrabCity Dataset & Pre-Trained Checkpoints Guide

This document specifies the exact directory layout, coordinate conventions, checkpoint tensor format, and packaging/verification workflow for the **CrabCity** 6-scene continual 3DGS benchmark (`59.88 GiB` dataset + `12` pre-trained checkpoints).

- **GitHub Code Repository**: [https://github.com/dengyangyan0210/CrabCity-ContinualGS](https://github.com/dengyangyan0210/CrabCity-ContinualGS)
- **Hugging Face Dataset Hub**: [https://huggingface.co/datasets/dengyangyan0210/CrabCity-ContinualGS](https://huggingface.co/datasets/dengyangyan0210/CrabCity-ContinualGS)
- **Hugging Face Checkpoints Hub**: [https://huggingface.co/dengyangyan0210/CrabCity-ContinualGS-Checkpoints](https://huggingface.co/dengyangyan0210/CrabCity-ContinualGS-Checkpoints)

---

## 1. Directory Layout (`$CRABCITY_ROOT`)

After extracting the scene archives (`<Scene>_rgb_sfm.tar.gz` and `<Scene>_lidar_gt.tar.gz`) under `$CRABCITY_ROOT` (default `./data/CrabCity`), each scene (`Gymnasium`, `OfficeBuilding`, `Residentialbuilding`, `campus`, `park`, `forest`) follows an identical layout:

```text
data/CrabCity/
└── <Scene>/
    ├── dataset/
    │   ├── aligned_source/
    │   │   └── sparse/0/                  # Jointly registered COLMAP pinhole model (cameras.bin, images.bin, points3D.bin)
    │   ├── images_4/                      # 4x downsampled undistorted UAV RGB imagery (e.g., 1320 x 989)
    │   └── depth_gt_lidar_sfm/            # Metric Airborne LiDAR ground truth in native T = I frame (EPSG:32651 local metric)
    │       ├── gt_eval_pointcloud.ply     # 0.35m voxel-downsampled metric LiDAR surface point cloud for 3D Mesh P/R/F1
    │       ├── depths/                    # Per-view metric LiDAR z-depth maps (.npy / .npz)
    │       └── view_records/              # Per-view valid pixel statistics & alignment metadata
    ├── manifests/
    │   ├── base_gauu_ratio01/             # Initial historical sortie split (train.txt, eval.txt)
    │   └── update_gauu_ratio01_citygsmvs_100k_v2/
    │       ├── base_train.txt             # Historical training views (B_train)
    │       ├── update_train.txt           # New incremental sortie training views (U_train)
    │       ├── base_eval.txt              # Quarantined historical test views (B_eval, 10% uniform hold-out)
    │       ├── update_eval.txt            # Quarantined incremental test views (U_eval, 10% uniform hold-out)
    │       └── eval.txt                   # Union of base_eval.txt + update_eval.txt
    └── coverage_masks/                    # Pixel-level Shared / New / New_Pure / New_Weak decoupling masks for U_eval
```

### Coordinate & Metric Evaluation Convention (`T = I`)
All COLMAP camera poses in `dataset/aligned_source/sparse/0` are pre-aligned via rigid `SE(3)` point-to-plane ICP (held-out inlier RMSE $\le 0.485\text{ m}$, unit scale `1.0`) directly into the metric Airborne LiDAR coordinate frame (`EPSG:32651`, WGS84 / UTM Zone 51N with local meter translation). Consequently:
- **Zero post-hoc ICP registration is permitted during 3D Mesh evaluation** (`T = I_4`).
- `configs/update_roi_crops/<Scene>_update_roi_crop.json` defines the official `SelectionPolygonVolume` footprint of the `UPDATE` sortie for `Update-ROI Mesh P/R/F1`.

---

## 2. Pre-Trained Checkpoint Format (`$CHECKPOINT_ROOT`)

Each released 3DGS checkpoint directory stores compact contiguous raw tensors (`[:N]`, no preallocation padding) directly loadable by `continual_gs.utils.protocol.load_raw_tensors`:

```text
checkpoints/
└── <Scene>/
    ├── initial_100k/
    │   └── iteration_99997/               # Initial 100k Base 3DGS model (trained strictly on base_train.txt)
    │       ├── xyz.pt                     # [N, 3] float32 3D Gaussian centers
    │       ├── opacity.pt                 # [N, 1] float32 inverse-sigmoid opacities
    │       ├── scaling.pt                 # [N, 3] float32 log-scales
    │       ├── rotation.pt                # [N, 4] float32 unnormalized quaternions (wxyz)
    │       └── parameters.pt              # [N, 48] float32 / float16 SH coefficients (sh0 [3] + shN [45], degree 3)
    └── continual_30k/
        ├── saved_tensors_pre_mutation/
        │   └── iteration_29997/           # Updated 30k 3DGS geometry + purified shared base colors f_0
        │       ├── xyz.pt
        │       ├── opacity.pt
        │       ├── scaling.pt
        │       ├── rotation.pt
        │       └── parameters.pt
        ├── chrono_solar_pyramid.pt        # Sortie-segmented dual-scale (2.5m + 0.35m) surface-voxel appearance grids & W_v
        └── chrono_mm_stats.json           # Phase-II MM convergence log (strict zero eval-view quarantine verified)
```

---

## 3. Packaging & Uploading from Local Experiment Storage (Maintainer Guide)

To package local experiment directories into clean `.tar.gz` archives + `SHA256SUMS.txt` ready for `huggingface-cli upload`:

```bash
# 1. Dry-run check of all 6 scenes & 12 checkpoints on local disk
python scripts/package_and_verify_release.py --mode inspect \
    --local-ssd-root /path/to/Crabcity_s

# 2. Build upload-ready tarballs + SHA256SUMS.txt (can package a single scene or all 6 scenes)
python scripts/package_and_verify_release.py --mode package \
    --local-ssd-root /path/to/Crabcity_s \
    --out-dir ./release_upload_staging \
    --scenes Gymnasium OfficeBuilding Residentialbuilding campus park forest

# 3. Upload to Hugging Face Hub
huggingface-cli upload dengyangyan0210/CrabCity-ContinualGS ./release_upload_staging/dataset --repo-type dataset
huggingface-cli upload dengyangyan0210/CrabCity-ContinualGS-Checkpoints ./release_upload_staging/checkpoints --repo-type model
```
