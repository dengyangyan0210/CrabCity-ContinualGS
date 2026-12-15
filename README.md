# CrabCity-ContinualGS: Large-Scale Continual 3D Gaussian Splatting for Multi-Sortie Aerial Mapping

[![GitHub Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/dengyangyan0210/CrabCity-ContinualGS)
[![Dataset](https://img.shields.io/badge/Dataset-CrabCity_6_Scenes-FFD21E?logo=huggingface)](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-12_Pretrained_Models-007EC6?logo=huggingface)](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official open-source PyTorch/CUDA implementation, **CrabCity** 6-scene UAV + Airborne LiDAR continual mapping benchmark, and pre-trained 3DGS checkpoints (`Initial 100k` & `Updated 30k`) for large-scale continual urban 3D Gaussian Splatting.

<div align="center">
  <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS">
    <img src="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_poster.jpg" width="100%" alt="CrabCity Promotional Video">
  </a>
  <p>
    <sub>🎬 <b><a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS">Watch Auto-Playing Benchmark Overview on Hugging Face Dataset Homepage</a></b> (or <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4">open direct 1080p HD MP4 stream</a>).</sub>
  </p>
</div>

---

## Highlights

Updating city-scale ($16\text{M}–39\text{M}$ primitives) 3D Gaussian Splatting models across asynchronous UAV sorties faces three coupled challenges: **monocular depth scale warp in newly expanded regions**, **stability–plasticity conflict under low historical replay**, and **cross-sortie moving cast shadows / exposure shifts**. Our framework resolves all three within a single **30,000-exposure** incremental update budget (~5% of joint retraining time on a single 24 GB RTX 4090 GPU):

1. **4D Manifold Bilateral Depth Modulation & Beer-Lambert Deficit Seeding (`D_occ`)**: Rectifies non-rigid monocular depth warps on an occupancy-weighted 4D `[x, y, inv_depth, luma]` manifold (`~40 ms/view`) and queries exact 3D Beer-Lambert ray slab missingness via a custom Triton kernel to seed under-reconstructed facades and expansion zones without polluting converged historical surfaces.
2. **5-D Fisher Information Plasticity Network (`Fisher NSP-Net`)**: A compact `1,291`-parameter self-supervised MLP taking intrinsic Gaussian attributes and cross-session photogrammetric Fisher precisions $\mathbf{z}_i = [o_i, \ln s_{i,\max}, \ln(1+F_{i,B}), \ln(1+F_{i,U}), \eta_{i,U}]^\top \in \mathbb{R}^5$ (`default` $\lambda_{\text{stab}}=0.80$) to modulate fused-CUDA 3D center/covariance step sizes and quota-invariant Long-Axis Split (`LAS`) densification.
3. **Chrono-Solar Dual-Scale Surface-Voxel Appearance Consolidation**: Anchors time-varying cast shadows and local irradiance onto solid `2.5 m + 0.35 m` 3D surface voxels $\mathbf{P}_s$ decoupled from camera-level $3\times 4$ affine exposure transforms $\mathbf{W}_v$, solved via closed-form Jensen Majorization–Minimization (MM) and shared base-albedo $\mathbf{f}_0$ purification with **strict zero test-pixel access**.

```mermaid
flowchart LR
    A["Initial 100k 3DGS\n(16M-35M Gaussians)"] --> B["Stage 1 & 2: 4D Bilateral Depth\n+ Beer-Lambert Deficit Seeding"]
    U["New UAV Sortie Views\n+ Sparse SfM Tracks"] --> B
    B --> C["Stage 3: 5-D Fisher NSP-Net (λ=0.80)\n+ Fused Decoupled Step & LAS"]
    C --> D["Stage 4: Chrono-Solar (2.5m + 0.35m)\nJensen MM + Base Color f₀ Purification"]
    D --> E["Updated Metric 3DGS\nReal-Time Rendering & TSDF Mesh"]
```

---

## 1. The `CrabCity` Continual Aerial-LiDAR Benchmark Dataset

`CrabCity` comprises **6 real-world multi-sortie UAV oblique/nadir scenes** (`9,674` calibrated UAV images at `4×` downsampled `1320×989` benchmark resolution) co-registered (`T = I`) to **Airborne LiDAR surface point clouds (`.ply` format, `0.35 m` voxel-downsampled in the native metric SfM coordinate frame; `17.30 GiB` total across all 6 scenes)**:

| Scene | `BASE` Train / Eval | `UPDATE` Train / Eval | Shared / New Sparse (%) | Surveyed DSM (`B` / `U` / `New` $\text{km}^2$) | Metric $\tau$ (m) | RGB + SfM Size | LiDAR GT (`.ply`) | Scene Link |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gymnasium** | 1,448 / 181 | 430 / 54 | 36.6 / 63.4 | 1.331 / 0.813 / 0.073 | 0.3446 | 2.98 GiB | 0.69 GiB (`30.9M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/Gymnasium) |
| **OfficeBuilding** | 948 / 119 | 176 / 22 | 31.1 / 68.9 | 1.056 / 0.435 / 0.024 | 0.3420 | 1.82 GiB | 0.67 GiB (`30.2M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/OfficeBuilding) |
| **Residential** (`Residentialbuilding`) | 700 / 88 | 374 / 47 | 17.9 / 82.1 | 1.484 / 0.935 / 0.154 | 0.3448 | 1.66 GiB | 1.05 GiB (`46.8M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/Residentialbuilding) |
| **Campus** (`campus`) | 750 / 94 | 267 / 34 | 32.4 / 67.6 | 0.736 / 0.596 / 0.157 | 0.3579 | 1.53 GiB | 0.39 GiB (`17.4M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/campus) |
| **Wetland Park** (`park`) | 1,367 / 171 | 447 / 56 | 28.3 / 71.7 | 1.219 / 0.607 / 0.125 | 0.3473 | 2.85 GiB | 0.80 GiB (`35.8M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/park) |
| **Forest** (`forest`) | 1,250 / 157 | 439 / 55 | 20.6 / 79.4 | 0.809 / 0.451 / 0.227 | 0.3429 | 1.77 GiB | 1.09 GiB (`48.7M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/forest) |
| **Total (6 Scenes)** | **6,463 / 810** | **2,133 / 268** | — | **6.635 / 3.837 / 0.760** | — | **12.61 GiB** | **4.69 GiB (`209.8M` pts)** | **[Hugging Face Hub](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS)** |

See [`docs/DATASET_AND_CHECKPOINTS.md`](docs/DATASET_AND_CHECKPOINTS.md) for the exact `.ply` LiDAR GT convention (`T = I`), directory structure, and one-command download/verification instructions.

---

## 2. Model Zoo & Pre-Trained Checkpoints (All 6 Scenes)

We release **all 12 checkpoints** across the 6 scenes: **(a)** `Initial (100k)` base models (`iteration_99997`) trained solely on `BASE` views, and **(b)** `Continual Full (30k)` updated models (`iteration_29997` 5-tensor checkpoint + `chrono_solar_pyramid.pt`).

| Scene | Checkpoint Stage | #GS (M) | B PSNR↑ | U PSNR↑ | `U_Shared / U_Pure`↑ | Overall PSNR / SSIM / LPIPS | Full Mesh F1↑ `[T=I]` | Update-ROI F1↑ | LiDAR `U` MAE↓ (m) | Size (GiB) | Checkpoint Link |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gymnasium** | `Initial (100k)` | 25.86 | 27.00 | 19.35 | 20.59 / 17.91 | 25.24 / 0.823 / 0.259 | 53.78% | 52.51% | 3.209 | 10.00 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Gymnasium/initial_100k) |
| **Gymnasium** | **`Ours Full (5-D Fisher λ=0.80 + Chrono)`** | **26.39** | **28.27** | **26.51** | **27.36 / 25.92** | **27.87 / 0.885 / 0.207** | **57.08%** | **60.83%** | **2.282** | 11.82 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Gymnasium/continual_30k) |
| **OfficeBuilding** | `Initial (100k)` | 21.17 | 29.26 | 22.10 | 23.85 / 19.37 | 28.14 / 0.861 / 0.214 | 49.73% | 53.23% | 1.817 | 4.65 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/OfficeBuilding/initial_100k) |
| **OfficeBuilding** | **`Ours Full (30k)`** | **23.52** | **30.14** | **29.64** | **30.56 / 28.78** | **30.06 / 0.902 / 0.170** | **50.79%** | **55.54%** | **1.377** | 9.54 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/OfficeBuilding/continual_30k) |
| **Residential** | `Initial (100k)` | 33.76 | 27.24 | 15.60 | 19.79 / 15.37 | 23.19 / 0.729 / 0.298 | 40.48% | 45.87% | 4.701 | 10.33 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Residentialbuilding/initial_100k) |
| **Residential** | **`Ours Full (30k)`** | **38.82** | **28.01** | **25.27** | **27.29 / 25.60** | **27.06 / 0.868 / 0.203** | **44.52%** | **53.28%** | **1.805** | 14.18 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Residentialbuilding/continual_30k) |
| **Campus** | `Initial (100k)` | 16.23 | 29.12 | 20.64 | 21.67 / 19.39 | 26.87 / 0.831 / 0.251 | 50.16% | 51.42% | 1.608 | 3.57 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/campus/initial_100k) |
| **Campus** | **`Ours Full (30k)`** | **22.66** | **30.17** | **28.88** | **29.35 / 28.37** | **29.83 / 0.902 / 0.186** | **52.36%** | **58.27%** | **1.244** | 9.28 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/campus/continual_30k) |
| **Wetland Park** | `Initial (100k)` | 17.68 | 26.71 | 19.58 | 20.17 / 18.30 | 24.95 / 0.775 / 0.358 | 40.11% | 31.38% | 3.274 | 3.89 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/park/initial_100k) |
| **Wetland Park** | **`Ours Full (30k)`** | **24.00** | **27.75** | **26.64** | **26.75 / 25.54** | **27.48 / 0.840 / 0.306** | **40.00%** | **30.81%** | **1.771** | 11.19 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/park/continual_30k) |
| **Forest** | `Initial (100k)` | 34.91 | 20.02 | 12.24 | 16.50 / 10.27 | 18.00 / 0.506 / 0.480 | 26.85% | 28.14% | 14.307 | 7.67 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/forest/initial_100k) |
| **Forest** | **`Ours Full (30k)`** | **36.17** | **20.78** | **19.62** | **20.73 / 19.31** | **20.48 / 0.571 / 0.440** | **32.46%** | **35.07%** | **2.260** | 12.39 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/forest/continual_30k) |

---

## 3. Installation

Tested on Linux (Ubuntu 22.04) with Python 3.10, PyTorch 2.4+ (CUDA 12.1), Triton 3.0+, `gsplat >= 1.4.0`, and a single NVIDIA RTX 4090 (24 GB VRAM):

```bash
git clone https://github.com/dengyangyan0210/CrabCity-ContinualGS.git
cd CrabCity-ContinualGS

conda env create -f environment.yml
conda activate continual_gs

# Compile lightweight CLM-GS CUDA/C++ offload extensions
pip install --no-build-isolation third_party/clm_gs/submodules/simple-knn
pip install --no-build-isolation third_party/clm_gs/submodules/clm_kernels
pip install --no-build-isolation third_party/clm_gs/submodules/cpu-adam

# Run unit tests (4D bilateral modulation, Beer-Lambert Triton deficit, 5-D Fisher NSP-Net)
python -m unittest discover -s tests -v
```

*(Note: Our fused CUDA plasticity step-gain kernel `plasticity_adam_ext.py`, active-SH gather/scatter kernel `fast_sh_gpu_ext.py`, and AVX2/OpenMP sparse CPU Adam `fast_cpu_adam_ext.py` compile JIT automatically via `torch.utils.cpp_extension` on first run.)*

---

## 4. Quickstart: Training & Evaluation

### 4.1 Download & Verify Dataset / Checkpoints
Place downloaded scenes under `./data/CrabCity/<Scene>` and checkpoints under `./checkpoints/<Scene>`, then verify tensor integrity:

```bash
export CRABCITY_ROOT=./data/CrabCity
export CHECKPOINT_ROOT=./checkpoints

# Verify dataset manifests, camera counts, and 5-tensor + Chrono-Solar checkpoints
python scripts/package_and_verify_release.py --mode verify \
    --dataset-root "$CRABCITY_ROOT" \
    --checkpoint-root "$CHECKPOINT_ROOT"
```

### 4.2 Run Continual 3DGS Update (Default: `5-D Fisher NSP-Net [λ=0.80] + 4D-Mod Seeding + Chrono-Solar`)
```bash
python scripts/train_continual_update.py \
    --scene Gymnasium \
    --dataset-root "$CRABCITY_ROOT" \
    --initial-checkpoint "$CHECKPOINT_ROOT/Gymnasium/initial_100k/iteration_99997" \
    --output-dir ./outputs/Gymnasium_fisher080_chrono_30k \
    --fisher-lambda-stab 0.80 \
    --enable-chrono-solar \
    --total-budget 30000 \
    --base-percent 25.0 \
    --gpu 0
```
*(Set `--fisher-lambda-stab 1.05` for the compact `23.51M`-Gaussian operating point.)*

### 4.3 Evaluate RGB (`B / U / U_Shared / U_Pure`), Airborne LiDAR Depth MAE, and Native `T=I` 3D Mesh `F1`
```bash
python scripts/evaluate_suite.py \
    --scene Gymnasium \
    --dataset-root "$CRABCITY_ROOT" \
    --checkpoint "$CHECKPOINT_ROOT/Gymnasium/continual_30k/saved_tensors_pre_mutation/iteration_29997" \
    --chrono-pyramid "$CHECKPOINT_ROOT/Gymnasium/continual_30k/chrono_solar_pyramid.pt" \
    --roi-crop configs/update_roi_crops/Gymnasium_update_roi_crop.json \
    --output-dir ./eval_results/Gymnasium \
    --gpu 0
```

---

## 5. Repository Structure

```text
CrabCity-ContinualGS/
├── configs/
│   ├── crabcity_benchmark_manifest.json   # Machine-readable 6-scene dataset & 12-checkpoint metadata
│   └── update_roi_crops/                  # Official Update-ROI 3D bounding polygons for all 6 scenes
├── continual_gs/
│   ├── bilateral_scale_modulation.py      # Stage 1: 4D Manifold Bilateral Depth Scale Modulation
│   ├── deficit/volumetric_deficit.py      # Stage 2: Triton Beer-Lambert Volumetric Occupancy Deficit (D_occ)
│   ├── plasticity/fisher_plasticity_net.py# Stage 3: 5-D Fisher Information Plasticity Network (1,291 params)
│   ├── plasticity/plasticity_adam_ext.py  # Fused CUDA kernel for decoupled 3D center/covariance step gains
│   ├── stitching/covis_stitch.py          # Cross-session co-visibility multi-view LNCC boundary stitching
│   └── closed_loop/
│       ├── fisher_nsp_grow_hooks.py       # Online Fisher-NSP + quota-invariant LAS densification hooks
│       ├── chrono_solar_hooks.py          # Stage 4: Dual-Scale Surface-Voxel Chrono-Solar MM & f_0 Purification
│       ├── evaluate_chrono_rgb.py         # Strict zero-test-pixel Chrono-Solar gsplat RGB evaluator
│       └── fast_cpu_adam_ext.py           # Lossless AVX2/OpenMP sparse active-SH CPU Adam
├── third_party/clm_gs/                    # Scalable CPU-offload 3DGS engine (adapted from nyu-systems/CLM-GS)
├── scripts/
│   ├── train_continual_update.py          # End-to-end 30k continual update CLI
│   ├── evaluate_suite.py                  # Unified RGB + LiDAR Depth MAE + Native T=I / ROI Mesh F1 evaluator
│   ├── package_and_verify_release.py      # Archive packaging, SHA256 generation & local checkpoint verifier
│   └── run_all_6scenes.sh                 # Batch reproduction across all 6 CrabCity scenes
└── tests/                                 # Standalone unit tests
```

---

## 6. Acknowledgements & License

This codebase builds upon [gsplat](https://github.com/nerfstudio-project/gsplat), [CLM-GS](https://github.com/nyu-systems/CLM-GS), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and [Improved-GS](https://github.com/XiaoBin2001/Improved-GS). Our newly contributed continual learning, Fisher plasticity gating, volumetric deficit seeding, and `Chrono-Solar` appearance modules are released under the [MIT License](LICENSE); third-party components retain their original licenses (see `third_party/clm_gs/LICENSE.txt`).
