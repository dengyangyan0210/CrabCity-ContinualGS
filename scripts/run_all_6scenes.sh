#!/usr/bin/env bash
set -euo pipefail

CRABCITY_ROOT="${CRABCITY_ROOT:-./data/CrabCity}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"
GPU="${GPU:-0}"

SCENES=(Gymnasium OfficeBuilding Residentialbuilding campus park forest)

for SCENE in "${SCENES[@]}"; do
    echo "============================================================"
    echo "[ContinualGS] Running 30k Continual Update on ${SCENE} (GPU ${GPU})"
    echo "============================================================"
    python scripts/train_continual_update.py \
        --scene "${SCENE}" \
        --dataset-root "${CRABCITY_ROOT}" \
        --initial-checkpoint "${CHECKPOINT_ROOT}/${SCENE}/initial_100k/iteration_99997" \
        --output-dir "${OUTPUT_ROOT}/${SCENE}_continual_30k" \
        --fisher-lambda-stab 0.80 \
        --enable-chrono-solar \
        --total-budget 30000 \
        --base-percent 25.0 \
        --gpu "${GPU}"

    python scripts/evaluate_suite.py \
        --scene "${SCENE}" \
        --dataset-root "${CRABCITY_ROOT}" \
        --checkpoint "${OUTPUT_ROOT}/${SCENE}_continual_30k/saved_tensors_pre_mutation/iteration_29997" \
        --chrono-pyramid "${OUTPUT_ROOT}/${SCENE}_continual_30k/chrono_solar_pyramid.pt" \
        --roi-crop "configs/update_roi_crops/${SCENE}_update_roi_crop.json" \
        --output-dir "${OUTPUT_ROOT}/${SCENE}_continual_30k" \
        --gpu "${GPU}"
done
