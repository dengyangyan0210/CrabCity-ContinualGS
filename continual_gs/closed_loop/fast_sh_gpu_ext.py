#!/usr/bin/env python3
"""Fused CUDA Kernels for Post-Densification GPU-Resident Spherical Harmonics (`fast_sh_gpu_ext.py`).

Eliminates 100% of post-densification (`iter > 1800`, 94% of training) PCIe H2D/D2H SH transfers,
`order_calculation` (`28.8M` sort + `115 MB` per-batch `cudaHostAlloc`), and CPU DDR5 `CPUAdam`
bottlenecks by maintaining on GDDR6X:
  - `f_dc` (`[N, 3]` `float32` master + `float32` `exp_avg, exp_avg_sq`), updated every batch;
  - `f_rest` (`[N, 45]` `float32` master + `bfloat16` `exp_avg, exp_avg_sq`), updated every `K`
    batches (`K=1, 2, 4`) with zero master-weight quantization and full `10^-38` exponent range.
"""
from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

_SH_EXT = None

_CPP_DECL = r"""
#include <torch/extension.h>

torch::Tensor gather_sh48_forward(
    const torch::Tensor& fdc_fp32,
    const torch::Tensor& frest_fp32,
    const torch::Tensor& filter_idx
);

void scatter_add_sh_grads(
    const torch::Tensor& shs_grad,
    const torch::Tensor& filter_idx,
    torch::Tensor& fdc_grad,
    torch::Tensor& frest_grad_compact,
    const torch::Tensor& slot_map,
    bool accum_frest
);

void fdc_selective_adam_inplace_zero(
    torch::Tensor& param,
    torch::Tensor& param_grad,
    torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq,
    const torch::Tensor& vis_mask,
    double step_size,
    double b1,
    double b2,
    double bc2_inv_sqrt,
    double eps,
    double grad_scale
);

void frest_bf16_selective_adam(
    torch::Tensor& param_fp32,
    const torch::Tensor& compact_grad_fp32,
    torch::Tensor& exp_avg_bf16,
    torch::Tensor& exp_avg_sq_bf16,
    const torch::Tensor& touched_rows,
    double step_size,
    double b1,
    double b2,
    double bc2_inv_sqrt,
    double eps,
    double grad_scale
);
"""

_CUDA_IMPL = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/BFloat16.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

__global__ void gather_sh48_forward_kernel(
    const float* __restrict__ fdc,
    const float* __restrict__ frest,
    const int64_t* __restrict__ filter_idx,
    float* __restrict__ out_sh48,
    const int64_t M
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M * 48;
    if (idx >= total) return;
    const int64_t row = idx / 48;
    const int col = static_cast<int>(idx - row * 48);
    const int64_t g_row = filter_idx[row];
    if (col < 3) {
        out_sh48[idx] = fdc[g_row * 3 + col];
    } else {
        out_sh48[idx] = frest[g_row * 45 + (col - 3)];
    }
}

template <bool ACCUM_FREST>
__global__ void scatter_add_sh_grads_kernel(
    const float* __restrict__ shs_grad,
    const int64_t* __restrict__ filter_idx,
    float* __restrict__ fdc_grad,
    float* __restrict__ frest_grad_compact,
    const int32_t* __restrict__ slot_map,
    const int64_t M
) {
    // Notice filter_idx has strictly unique Gaussian IDs per camera (`fully_fused_projection(packed=True)`),
    // so every row writes to a distinct global Gaussian (`0` atomic contention within a microbatch;
    // direct `+=` is race-free!).
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (ACCUM_FREST) {
        const int64_t total = M * 48;
        if (idx >= total) return;
        const int64_t row = idx / 48;
        const int col = static_cast<int>(idx - row * 48);
        const int64_t g_row = filter_idx[row];
        const float val = shs_grad[idx];
        if (col < 3) {
            fdc_grad[g_row * 3 + col] += val;
        } else {
            const int64_t slot = static_cast<int64_t>(slot_map[g_row]);
            frest_grad_compact[slot * 45 + (col - 3)] += val;
        }
    } else {
        const int64_t total = M * 3;
        if (idx >= total) return;
        const int64_t row = idx / 3;
        const int col = static_cast<int>(idx - row * 3);
        const int64_t g_row = filter_idx[row];
        fdc_grad[g_row * 3 + col] += shs_grad[row * 48 + col];
    }
}

__global__ void fdc_selective_adam_kernel(
    float* __restrict__ param,
    float* __restrict__ param_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const bool* __restrict__ vis_mask,
    const float step_size,
    const float b1,
    const float b2,
    const float bc2_inv_sqrt,
    const float eps,
    const float grad_scale,
    const int64_t N
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = N * 3;
    if (idx >= total) return;
    const int64_t g_row = idx / 3;
    if (vis_mask[g_row]) {
        const float g = param_grad[idx] * grad_scale;
        const float m = b1 * exp_avg[idx] + (1.0f - b1) * g;
        const float v = b2 * exp_avg_sq[idx] + (1.0f - b2) * g * g;
        const float denom = sqrtf(v) * bc2_inv_sqrt + eps;
        param[idx] += step_size * (m / denom);
        exp_avg[idx] = m;
        exp_avg_sq[idx] = v;
        param_grad[idx] = 0.0f;
    }
}

__global__ void frest_bf16_selective_adam_kernel(
    float* __restrict__ param_fp32,
    const float* __restrict__ compact_grad,
    at::BFloat16* __restrict__ exp_avg_bf16,
    at::BFloat16* __restrict__ exp_avg_sq_bf16,
    const int64_t* __restrict__ touched_rows,
    const float step_size,
    const float b1,
    const float b2,
    const float bc2_inv_sqrt,
    const float eps,
    const float grad_scale,
    const int64_t M_touched
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M_touched * 45;
    if (idx >= total) return;
    const int64_t t_row = idx / 45;
    const int col = static_cast<int>(idx - t_row * 45);
    const int64_t g_off = touched_rows[t_row] * 45 + col;

    const float g = compact_grad[idx] * grad_scale;
    const float m_prev = static_cast<float>(exp_avg_bf16[g_off]);
    const float v_prev = static_cast<float>(exp_avg_sq_bf16[g_off]);
    const float m = b1 * m_prev + (1.0f - b1) * g;
    const float v = b2 * v_prev + (1.0f - b2) * g * g;
    const float denom = sqrtf(v) * bc2_inv_sqrt + eps;
    param_fp32[g_off] += step_size * (m / denom);
    exp_avg_bf16[g_off] = static_cast<at::BFloat16>(m);
    exp_avg_sq_bf16[g_off] = static_cast<at::BFloat16>(v);
}

} // namespace

torch::Tensor gather_sh48_forward(
    const torch::Tensor& fdc_fp32,
    const torch::Tensor& frest_fp32,
    const torch::Tensor& filter_idx
) {
    const at::cuda::OptionalCUDAGuard guard(device_of(fdc_fp32));
    const int64_t M = filter_idx.size(0);
    auto out = torch::empty({M, 48}, fdc_fp32.options());
    if (M == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t total = M * 48;
    const int blocks = static_cast<int>((total + 255) / 256);
    gather_sh48_forward_kernel<<<blocks, 256, 0, stream>>>(
        fdc_fp32.data_ptr<float>(),
        frest_fp32.data_ptr<float>(),
        filter_idx.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        M
    );
    return out;
}

void scatter_add_sh_grads(
    const torch::Tensor& shs_grad,
    const torch::Tensor& filter_idx,
    torch::Tensor& fdc_grad,
    torch::Tensor& frest_grad_compact,
    const torch::Tensor& slot_map,
    bool accum_frest
) {
    const at::cuda::OptionalCUDAGuard guard(device_of(fdc_grad));
    const int64_t M = filter_idx.size(0);
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (accum_frest) {
        const int64_t total = M * 48;
        const int blocks = static_cast<int>((total + 255) / 256);
        scatter_add_sh_grads_kernel<true><<<blocks, 256, 0, stream>>>(
            shs_grad.data_ptr<float>(),
            filter_idx.data_ptr<int64_t>(),
            fdc_grad.data_ptr<float>(),
            frest_grad_compact.data_ptr<float>(),
            slot_map.data_ptr<int32_t>(),
            M
        );
    } else {
        const int64_t total = M * 3;
        const int blocks = static_cast<int>((total + 255) / 256);
        scatter_add_sh_grads_kernel<false><<<blocks, 256, 0, stream>>>(
            shs_grad.data_ptr<float>(),
            filter_idx.data_ptr<int64_t>(),
            fdc_grad.data_ptr<float>(),
            nullptr,
            nullptr,
            M
        );
    }
}

void fdc_selective_adam_inplace_zero(
    torch::Tensor& param,
    torch::Tensor& param_grad,
    torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq,
    const torch::Tensor& vis_mask,
    double step_size,
    double b1,
    double b2,
    double bc2_inv_sqrt,
    double eps,
    double grad_scale
) {
    const at::cuda::OptionalCUDAGuard guard(device_of(param));
    const int64_t N = vis_mask.numel();
    if (N == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>((N * 3 + 255) / 256);
    fdc_selective_adam_kernel<<<blocks, 256, 0, stream>>>(
        param.data_ptr<float>(),
        param_grad.data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        vis_mask.data_ptr<bool>(),
        static_cast<float>(step_size),
        static_cast<float>(b1),
        static_cast<float>(b2),
        static_cast<float>(bc2_inv_sqrt),
        static_cast<float>(eps),
        static_cast<float>(grad_scale),
        N
    );
}

void frest_bf16_selective_adam(
    torch::Tensor& param_fp32,
    const torch::Tensor& compact_grad_fp32,
    torch::Tensor& exp_avg_bf16,
    torch::Tensor& exp_avg_sq_bf16,
    const torch::Tensor& touched_rows,
    double step_size,
    double b1,
    double b2,
    double bc2_inv_sqrt,
    double eps,
    double grad_scale
) {
    const at::cuda::OptionalCUDAGuard guard(device_of(param_fp32));
    const int64_t M_touched = touched_rows.numel();
    if (M_touched == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>((M_touched * 45 + 255) / 256);
    frest_bf16_selective_adam_kernel<<<blocks, 256, 0, stream>>>(
        param_fp32.data_ptr<float>(),
        compact_grad_fp32.data_ptr<float>(),
        exp_avg_bf16.data_ptr<at::BFloat16>(),
        exp_avg_sq_bf16.data_ptr<at::BFloat16>(),
        touched_rows.data_ptr<int64_t>(),
        static_cast<float>(step_size),
        static_cast<float>(b1),
        static_cast<float>(b2),
        static_cast<float>(bc2_inv_sqrt),
        static_cast<float>(eps),
        static_cast<float>(grad_scale),
        M_touched
    );
}
"""


def get_fast_sh_gpu_ext():
    global _SH_EXT
    if _SH_EXT is None:
        build_dir = Path(__file__).resolve().parent / "_cuda_build"
        build_dir.mkdir(parents=True, exist_ok=True)
        _SH_EXT = load_inline(
            name="fast_sh_gpu_ext_v1",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_IMPL],
            functions=[
                "gather_sh48_forward",
                "scatter_add_sh_grads",
                "fdc_selective_adam_inplace_zero",
                "frest_bf16_selective_adam",
            ],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _SH_EXT
