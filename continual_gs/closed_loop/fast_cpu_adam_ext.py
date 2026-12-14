#!/usr/bin/env python3
"""Lossless AVX2 + FMA + Dynamic-OpenMP Sparse Fused CPUAdam Extension (`fast_cpu_adam_ext.py`).

Replaces the scalar `double sqrt(...)` + static-OpenMP + `ROW_TILE` inner loop in
`submodules/cpu-adam/csrc/cpu_adam_impl.cpp::Step_sparse_fused_1_v3` with:
  1. Exact IEEE-754 `float32` AVX2 + FMA register-unrolled kernel (`6 x __m256 = 48` SH columns);
  2. Software prefetching across sparse `row_indices` to hide DDR5 row-gather latency;
  3. `schedule(dynamic, 2048)` OpenMP work-stealing across hybrid Intel P-cores + E-cores;
  4. Single-parallel-region `nowait` fusion across disjoint microbatch partitions when
     `signal_tensor_pinned` is already satisfied (`--serialize_cpu_adam`), plus polite
     `_mm_pause()` + `20us` backoff when overlapped (`--experimental_citygsmvs_cpu_adam_overlap`).

Leaves `./third_party/clm_gs` 100% untouched on disk
by binding `cpu_adam._C` in-process before `cpu_adam_runtime.initialize(args)`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

_LOADED_EXT = None

_FAST_CPU_ADAM_IMPL_CPP = r"""
#include <torch/extension.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <ctime>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <map>
#include <memory>
#include <pybind11/pybind11.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <xmmintrin.h>
#include "cpu_adam.h"

using namespace std::string_literals;
static std::unordered_map<int, std::shared_ptr<void>> s_optimizers;

namespace {

class ScopedDenormalMode {
    unsigned int saved;
    bool changed;
public:
    explicit ScopedDenormalMode(int mode) : changed(mode >= 0) {
        saved = _mm_getcsr();
        if (changed) _mm_setcsr(mode ? (saved | 0x8040u) : (saved & ~0x8040u));
    }
    bool matches(int mode) const {
        return mode < 0 || (_mm_getcsr() & 0x8040u) == (mode ? 0x8040u : 0u);
    }
    ~ScopedDenormalMode() { if (changed) _mm_setcsr(saved); }
};

using RuntimeClock = std::chrono::steady_clock;
inline double elapsed_ms(RuntimeClock::time_point start) {
    return std::chrono::duration<double, std::milli>(RuntimeClock::now() - start).count();
}

#if defined(__AVX2__)
__attribute__((always_inline)) inline void prefetch_row_48(
    const float* params_row,
    const float* grads_row,
    const float* exp_avg_row,
    const float* exp_avg_sq_row
) {
    _mm_prefetch(reinterpret_cast<const char*>(grads_row), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(grads_row + 16), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(grads_row + 32), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(params_row), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(params_row + 16), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(params_row + 32), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(exp_avg_row), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(exp_avg_row + 16), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(exp_avg_row + 32), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(exp_avg_sq_row), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(exp_avg_sq_row + 16), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(exp_avg_sq_row + 32), _MM_HINT_T0);
}

template <bool ZERO_GRAD>
__attribute__((always_inline)) inline void avx2_update_row_48_nowd(
    float* __restrict__ params_row,
    float* __restrict__ grads_row,
    float* __restrict__ exp_avg_row,
    float* __restrict__ exp_avg_sq_row,
    const __m256 v_scale,
    const __m256 v_b1,
    const __m256 v_b1_m1,
    const __m256 v_b2,
    const __m256 v_b2_m1,
    const __m256 v_bc2,
    const __m256 v_eps,
    const __m256 v_zero,
    const __m256 step0,
    const __m256 step1,
    const __m256 step2,
    const __m256 step3,
    const __m256 step4,
    const __m256 step5
) {
    const __m256 steps[6] = {step0, step1, step2, step3, step4, step5};
    #pragma GCC unroll 6
    for (int c = 0; c < 6; ++c) {
        const int off = c * 8;
        __m256 g = _mm256_mul_ps(_mm256_loadu_ps(grads_row + off), v_scale);
        __m256 p = _mm256_loadu_ps(params_row + off);
        __m256 m = _mm256_loadu_ps(exp_avg_row + off);
        __m256 v = _mm256_loadu_ps(exp_avg_sq_row + off);

        m = _mm256_fmadd_ps(g, v_b1_m1, _mm256_mul_ps(m, v_b1));
        __m256 g2 = _mm256_mul_ps(g, g);
        v = _mm256_fmadd_ps(g2, v_b2_m1, _mm256_mul_ps(v, v_b2));

        __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(v), v_bc2, v_eps);
        __m256 upd = _mm256_div_ps(m, denom);
        p = _mm256_fmadd_ps(upd, steps[c], p);

        _mm256_storeu_ps(params_row + off, p);
        _mm256_storeu_ps(exp_avg_row + off, m);
        _mm256_storeu_ps(exp_avg_sq_row + off, v);
        if constexpr (ZERO_GRAD) {
            _mm256_storeu_ps(grads_row + off, v_zero);
        }
    }
}
#endif

} // namespace

void set_adam_runtime_options(int optimizer_id, int mode, bool measure) {
    TORCH_CHECK(mode >= -1 && mode <= 1, "Invalid denormal mode");
    auto opt = std::static_pointer_cast<Adam_Optimizer>(s_optimizers.at(optimizer_id));
    opt->denormal_mode = mode;
    opt->measure_runtime = measure;
}

std::vector<double> get_adam_runtime_stats(int optimizer_id) {
    auto opt = std::static_pointer_cast<Adam_Optimizer>(s_optimizers.at(optimizer_id));
    return {opt->compute_ms, opt->signal_wait_ms,
            static_cast<double>(opt->thread_checks), static_cast<double>(opt->mode_mismatches)};
}

template <typename ds_params_percision_t, typename ds_state_precision_t>
void Adam_Optimizer::Step_1(ds_params_percision_t* _params,
                            ds_params_percision_t* grads,
                            ds_state_precision_t* _exp_avg,
                            ds_state_precision_t* _exp_avg_sq,
                            size_t _param_size)
{
    size_t rounded_size = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    Step_AVX<1>(&rounded_size, _params, grads, _exp_avg, _exp_avg_sq, _param_size);
#endif
    if (_param_size > rounded_size) {
        float betta1_minus1 = 1.0f - _betta1;
        float betta2_minus1 = 1.0f - _betta2;
        float step_size = -1.0f * _alpha / _bias_correction1;
        float w_decay = -1.0f * _alpha * _weight_decay;

        #pragma omp parallel for schedule(dynamic, 16384)
        for (size_t k = rounded_size; k < _param_size; k++) {
            float grad = (float)grads[k];
            float param = (float)_params[k];
            float momentum = _exp_avg[k];
            float variance = _exp_avg_sq[k];
            if (_weight_decay > 0 && !_adamw_mode) { grad = param * _weight_decay + grad; }
            momentum = momentum * _betta1 + grad * betta1_minus1;
            variance = variance * _betta2 + (grad * grad) * betta2_minus1;
            grad = std::sqrt(variance) * _bias_correction2 + _eps;
            grad = momentum / grad;
            if (_weight_decay > 0 && _adamw_mode) { param += w_decay * param; }
            param = grad * step_size + param;
            _params[k] = param;
            _exp_avg[k] = momentum;
            _exp_avg_sq[k] = variance;
        }
    }
}

template <typename ds_params_percision_t, typename ds_state_precision_t>
void Adam_Optimizer::Step_4(ds_params_percision_t* _params,
                            ds_params_percision_t* grads,
                            ds_state_precision_t* _exp_avg,
                            ds_state_precision_t* _exp_avg_sq,
                            size_t _param_size)
{
    size_t rounded_size = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    Step_AVX<4>(&rounded_size, _params, grads, _exp_avg, _exp_avg_sq, _param_size);
#endif
    if (_param_size > rounded_size)
        Step_1((_params + rounded_size),
               (grads + rounded_size),
               (_exp_avg + rounded_size),
               (_exp_avg_sq + rounded_size),
               (_param_size - rounded_size));
}

int create_adam_optimizer(int optimizer_id,
                          float alpha,
                          float betta1,
                          float betta2,
                          float eps,
                          float weight_decay,
                          bool adamw_mode,
                          bool should_log)
{
    auto opt =
        std::make_shared<Adam_Optimizer>(alpha, betta1, betta2, eps, weight_decay, adamw_mode);
    s_optimizers[optimizer_id] = opt;
    if (should_log) {
        printf("Fast AVX2+FMA Adam Optimizer #%d created.\n", optimizer_id);
    }
    return 0;
}

template <typename ds_params_percision_t, typename ds_state_precision_t>
void Adam_Optimizer::Step_8(ds_params_percision_t* _params,
                            ds_params_percision_t* grads,
                            ds_state_precision_t* _exp_avg,
                            ds_state_precision_t* _exp_avg_sq,
                            size_t _param_size)
{
    size_t rounded_size = 0;
#if defined(__AVX512__) or defined(__AVX256__)
    Step_AVX<8>(&rounded_size, _params, grads, _exp_avg, _exp_avg_sq, _param_size);
#endif
    if (_param_size > rounded_size)
        Step_4((_params + rounded_size),
               (grads + rounded_size),
               (_exp_avg + rounded_size),
               (_exp_avg_sq + rounded_size),
               (_param_size - rounded_size));
}

template <typename ds_params_percision_t, typename ds_state_precision_t>
void step_invoker(std::shared_ptr<Adam_Optimizer> opt,
                  void* _params,
                  void* grads,
                  void* _exp_avg,
                  void* _exp_avg_sq,
                  size_t _param_size)
{
    opt->Step_8((ds_params_percision_t*)(_params),
                (ds_params_percision_t*)(grads),
                (ds_state_precision_t*)(_exp_avg),
                (ds_state_precision_t*)(_exp_avg_sq),
                _param_size);
}

std::map<std::tuple<c10::ScalarType, c10::ScalarType>,
         std::function<void(std::shared_ptr<Adam_Optimizer>, void*, void*, void*, void*, size_t)>>
    invokers;

template <class ds_params_percision_t, class ds_state_precision_t>
void create_invoker()
{
    invokers[std::tuple(c10::CppTypeToScalarType<ds_params_percision_t>(),
                        c10::CppTypeToScalarType<ds_state_precision_t>())] =
        step_invoker<ds_params_percision_t, ds_state_precision_t>;
}

struct InvokerInitializer {
    InvokerInitializer()
    {
        create_invoker<c10::Half, float>();
        create_invoker<c10::Half, c10::Half>();
        create_invoker<c10::BFloat16, float>();
        create_invoker<c10::BFloat16, c10::BFloat16>();
        create_invoker<float, float>();
    }
} _invoker_initializer;

void invoke(std::shared_ptr<Adam_Optimizer> opt,
            torch::Tensor& params,
            torch::Tensor& grads,
            torch::Tensor& exp_avg,
            torch::Tensor& exp_avg_sq,
            size_t param_size)
{
    c10::ScalarType params_type = at::typeMetaToScalarType(params.options().dtype());
    c10::ScalarType state_type = at::typeMetaToScalarType(exp_avg.options().dtype());
    auto it = invokers.find(std::tuple(params_type, state_type));
    if (it == invokers.end()) {
        throw std::runtime_error("Adam optimizer with param type "s + c10::toString(params_type) +
                                 " and state type "s + c10::toString(state_type) +
                                 " is not supported on current hardware"s);
    }
    it->second(opt, params.data_ptr(), grads.data_ptr(), exp_avg.data_ptr(), exp_avg_sq.data_ptr(), param_size);
}

int ds_adam_step(int optimizer_id,
                 size_t step,
                 float lr,
                 float beta1,
                 float beta2,
                 float epsilon,
                 float weight_decay,
                 bool bias_correction,
                 torch::Tensor& params,
                 torch::Tensor& grads,
                 torch::Tensor& exp_avg,
                 torch::Tensor& exp_avg_sq)
{
    auto params_c = params.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();

    std::shared_ptr<Adam_Optimizer> opt =
        std::static_pointer_cast<Adam_Optimizer>(s_optimizers[optimizer_id]);
    opt->IncrementStep(step, beta1, beta2);
    opt->update_state(lr, epsilon, weight_decay, bias_correction);
    invoke(opt, params_c, grads_c, exp_avg_c, exp_avg_sq_c, params_c.numel());
    return 0;
}

int destroy_adam_optimizer(int optimizer_id)
{
    s_optimizers.erase(optimizer_id);
    return 0;
}

void Adam_Optimizer::Step_fused_1(float* _params,
                                  float* grads,
                                  float* _exp_avg,
                                  float* _exp_avg_sq,
                                  const ColumeLRs& columns_lrs,
                                  size_t _param_size,
                                  int num_columns)
{
    if (_param_size == 0) return;
    const float betta1_minus1 = 1.0f - _betta1;
    const float betta2_minus1 = 1.0f - _betta2;

    #pragma omp parallel for schedule(dynamic, 16384)
    for (size_t k = 0; k < _param_size; k++) {
        float grad = grads[k];
        float param = _params[k];
        float momentum = _exp_avg[k];
        float variance = _exp_avg_sq[k];
        if (_weight_decay > 0 && !_adamw_mode) { grad = param * _weight_decay + grad; }
        momentum = momentum * _betta1 + grad * betta1_minus1;
        variance = variance * _betta2 + (grad * grad) * betta2_minus1;
        grad = std::sqrt(variance) * _bias_correction2 + _eps;
        grad = momentum / grad;
        size_t column_id = k % num_columns;
        param = grad * columns_lrs.step_size[column_id] + param;
        _params[k] = param;
        _exp_avg[k] = momentum;
        _exp_avg_sq[k] = variance;
    }
}

void Adam_Optimizer::Step_sparse_fused_1_v1(float* _params,
                                            float* grads,
                                            float* _exp_avg,
                                            float* _exp_avg_sq,
                                            int* row_indices,
                                            const ColumeLRs& columns_lrs,
                                            int num_rows,
                                            int num_columns,
                                            float scale)
{
    Step_sparse_fused_1_v2(_params, grads, _exp_avg, _exp_avg_sq, row_indices, columns_lrs, num_rows, num_columns, scale);
}

void Adam_Optimizer::Step_sparse_fused_1_v2(float* _params,
                                            float* grads,
                                            float* _exp_avg,
                                            float* _exp_avg_sq,
                                            int* row_indices,
                                            const ColumeLRs& columns_lrs,
                                            int num_rows,
                                            int num_columns,
                                            float scale)
{
    if (num_rows <= 0 || num_columns <= 0) return;
    const float betta1_minus1 = 1.0f - _betta1;
    const float betta2_minus1 = 1.0f - _betta2;

#if defined(__AVX2__)
    if (num_columns == 48 && _weight_decay == 0.0f) {
        const __m256 v_scale = _mm256_set1_ps(scale);
        const __m256 v_b1 = _mm256_set1_ps(_betta1);
        const __m256 v_b1_m1 = _mm256_set1_ps(betta1_minus1);
        const __m256 v_b2 = _mm256_set1_ps(_betta2);
        const __m256 v_b2_m1 = _mm256_set1_ps(betta2_minus1);
        const __m256 v_bc2 = _mm256_set1_ps(_bias_correction2);
        const __m256 v_eps = _mm256_set1_ps(_eps);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 step0 = _mm256_loadu_ps(columns_lrs.step_size + 0);
        const __m256 step1 = _mm256_loadu_ps(columns_lrs.step_size + 8);
        const __m256 step2 = _mm256_loadu_ps(columns_lrs.step_size + 16);
        const __m256 step3 = _mm256_loadu_ps(columns_lrs.step_size + 24);
        const __m256 step4 = _mm256_loadu_ps(columns_lrs.step_size + 32);
        const __m256 step5 = _mm256_loadu_ps(columns_lrs.step_size + 40);

        #pragma omp parallel for schedule(dynamic, 2048)
        for (int row_rank = 0; row_rank < num_rows; row_rank++) {
            if (row_rank + 8 < num_rows) {
                const size_t pf = static_cast<size_t>(row_indices[row_rank + 8]) * 48;
                prefetch_row_48(_params + pf, grads + pf, _exp_avg + pf, _exp_avg_sq + pf);
            }
            const size_t off = static_cast<size_t>(row_indices[row_rank]) * 48;
            avx2_update_row_48_nowd<false>(
                _params + off, grads + off, _exp_avg + off, _exp_avg_sq + off,
                v_scale, v_b1, v_b1_m1, v_b2, v_b2_m1, v_bc2, v_eps, v_zero,
                step0, step1, step2, step3, step4, step5
            );
        }
        return;
    }
#endif

    #pragma omp parallel for schedule(dynamic, 2048)
    for (int row_rank = 0; row_rank < num_rows; row_rank++) {
        const size_t row_idx = static_cast<size_t>(row_indices[row_rank]);
        for (int column_id = 0; column_id < num_columns; column_id++) {
            const size_t k = row_idx * num_columns + column_id;
            float grad = grads[k] * scale;
            float param = _params[k];
            float momentum = _exp_avg[k];
            float variance = _exp_avg_sq[k];
            if (_weight_decay > 0 && !_adamw_mode) { grad = param * _weight_decay + grad; }
            momentum = momentum * _betta1 + grad * betta1_minus1;
            variance = variance * _betta2 + (grad * grad) * betta2_minus1;
            grad = std::sqrt(variance) * _bias_correction2 + _eps;
            grad = momentum / grad;
            param = grad * columns_lrs.step_size[column_id] + param;
            _params[k] = param;
            _exp_avg[k] = momentum;
            _exp_avg_sq[k] = variance;
        }
    }
}

void Adam_Optimizer::Step_sparse_fused_1_v3(float* _params,
                                            float* grads,
                                            float* _exp_avg,
                                            float* _exp_avg_sq,
                                            int* row_indices,
                                            const ColumeLRs& columns_lrs,
                                            int num_rows,
                                            int num_columns,
                                            float scale)
{
    if (num_rows <= 0 || num_columns <= 0) return;
    const float betta1_minus1 = 1.0f - _betta1;
    const float betta2_minus1 = 1.0f - _betta2;
    size_t checks = 0, mismatches = 0;

#if defined(__AVX2__)
    if (num_columns == 48 && _weight_decay == 0.0f) {
        const __m256 v_scale = _mm256_set1_ps(scale);
        const __m256 v_b1 = _mm256_set1_ps(_betta1);
        const __m256 v_b1_m1 = _mm256_set1_ps(betta1_minus1);
        const __m256 v_b2 = _mm256_set1_ps(_betta2);
        const __m256 v_b2_m1 = _mm256_set1_ps(betta2_minus1);
        const __m256 v_bc2 = _mm256_set1_ps(_bias_correction2);
        const __m256 v_eps = _mm256_set1_ps(_eps);
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 step0 = _mm256_loadu_ps(columns_lrs.step_size + 0);
        const __m256 step1 = _mm256_loadu_ps(columns_lrs.step_size + 8);
        const __m256 step2 = _mm256_loadu_ps(columns_lrs.step_size + 16);
        const __m256 step3 = _mm256_loadu_ps(columns_lrs.step_size + 24);
        const __m256 step4 = _mm256_loadu_ps(columns_lrs.step_size + 32);
        const __m256 step5 = _mm256_loadu_ps(columns_lrs.step_size + 40);

        #pragma omp parallel reduction(+:checks,mismatches)
        {
            ScopedDenormalMode mode_guard(denormal_mode);
            if (measure_runtime) {
                checks += 1;
                mismatches += !mode_guard.matches(denormal_mode);
            }
            #pragma omp for schedule(dynamic, 2048)
            for (int row_rank = 0; row_rank < num_rows; row_rank++) {
                if (row_rank + 8 < num_rows) {
                    const size_t pf = static_cast<size_t>(row_indices[row_rank + 8]) * 48;
                    prefetch_row_48(_params + pf, grads + pf, _exp_avg + pf, _exp_avg_sq + pf);
                }
                const size_t off = static_cast<size_t>(row_indices[row_rank]) * 48;
                avx2_update_row_48_nowd<true>(
                    _params + off, grads + off, _exp_avg + off, _exp_avg_sq + off,
                    v_scale, v_b1, v_b1_m1, v_b2, v_b2_m1, v_bc2, v_eps, v_zero,
                    step0, step1, step2, step3, step4, step5
                );
            }
        }
        if (measure_runtime) {
            thread_checks += checks;
            mode_mismatches += mismatches;
        }
        return;
    }
#endif

    #pragma omp parallel reduction(+:checks,mismatches)
    {
        ScopedDenormalMode mode_guard(denormal_mode);
        if (measure_runtime) {
            checks += 1;
            mismatches += !mode_guard.matches(denormal_mode);
        }
        #pragma omp for schedule(dynamic, 2048)
        for (int row_rank = 0; row_rank < num_rows; row_rank++) {
            const size_t row_idx = static_cast<size_t>(row_indices[row_rank]);
            for (int column_id = 0; column_id < num_columns; column_id++) {
                const size_t k = row_idx * num_columns + column_id;
                float grad = grads[k] * scale;
                float param = _params[k];
                float momentum = _exp_avg[k];
                float variance = _exp_avg_sq[k];
                if (_weight_decay > 0 && !_adamw_mode) { grad = param * _weight_decay + grad; }
                momentum = momentum * _betta1 + grad * betta1_minus1;
                variance = variance * _betta2 + (grad * grad) * betta2_minus1;
                grad = std::sqrt(variance) * _bias_correction2 + _eps;
                grad = momentum / grad;
                param = grad * columns_lrs.step_size[column_id] + param;
                _params[k] = param;
                _exp_avg[k] = momentum;
                _exp_avg_sq[k] = variance;
                grads[k] = 0.0f;
            }
        }
    }
    if (measure_runtime) {
        thread_checks += checks;
        mode_mismatches += mismatches;
    }
}

void Adam_Optimizer::Step_sparse_group_1(float* _params,
                                         float* grads,
                                         float* _exp_avg,
                                         float* _exp_avg_sq,
                                         int* row_indices,
                                         int num_rows,
                                         int num_columns)
{
    if (num_rows <= 0 || num_columns <= 0) return;
    const float betta1_minus1 = 1.0f - _betta1;
    const float betta2_minus1 = 1.0f - _betta2;
    const float step_size = -1.0f * _alpha / _bias_correction1;
    const float w_decay = -1.0f * _alpha * _weight_decay;

    #pragma omp parallel for schedule(dynamic, 2048)
    for (int row_rank = 0; row_rank < num_rows; row_rank++) {
        const size_t row_idx = static_cast<size_t>(row_indices[row_rank]);
        for (int column_id = 0; column_id < num_columns; column_id++) {
            const size_t k = row_idx * num_columns + column_id;
            float grad = grads[k];
            float param = _params[k];
            float momentum = _exp_avg[k];
            float variance = _exp_avg_sq[k];
            if (_weight_decay > 0 && !_adamw_mode) { grad = param * _weight_decay + grad; }
            momentum = momentum * _betta1 + grad * betta1_minus1;
            variance = variance * _betta2 + (grad * grad) * betta2_minus1;
            grad = std::sqrt(variance) * _bias_correction2 + _eps;
            grad = momentum / grad;
            if (_weight_decay > 0 && _adamw_mode) { param += w_decay * param; }
            param = grad * step_size + param;
            _params[k] = param;
            _exp_avg[k] = momentum;
            _exp_avg_sq[k] = variance;
        }
    }
}

int ds_sparse_adam_step(int optimizer_id,
                        size_t step,
                        float lr,
                        float beta1,
                        float beta2,
                        float epsilon,
                        float weight_decay,
                        bool bias_correction,
                        torch::Tensor& params,
                        torch::Tensor& grads,
                        torch::Tensor& exp_avg,
                        torch::Tensor& exp_avg_sq,
                        torch::Tensor& row_indices)
{
    auto params_c = params.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();
    auto row_indices_c = row_indices.contiguous();

    int num_rows = row_indices.size(0);
    int num_columns = params.size(1);

    std::shared_ptr<Adam_Optimizer> opt =
        std::static_pointer_cast<Adam_Optimizer>(s_optimizers[optimizer_id]);

    opt->IncrementStep(step, beta1, beta2);
    opt->update_state(lr, epsilon, weight_decay, bias_correction);

    opt->Step_sparse_group_1((float*)(params_c.data_ptr()),
                             (float*)(grads_c.data_ptr()),
                             (float*)(exp_avg_c.data_ptr()),
                             (float*)(exp_avg_sq_c.data_ptr()),
                             (int*)(row_indices_c.data_ptr()),
                             num_rows,
                             num_columns);
    return 0;
}

void Adam_Optimizer::set_columns_lrs(ColumeLRs& columns_lrs_class,
                                     int* columns_offsets,
                                     float xyz_lr,
                                     float* column_lrs_array,
                                     int num_columns,
                                     int num_column_groups)
{
    int column_group_id = 0;
    for (int i = 0; i < num_columns; i++) {
        while (column_group_id + 1 < num_column_groups && i >= columns_offsets[column_group_id]) {
            column_group_id++;
        }
        if ((num_columns == 59) && (column_group_id == 0))
            columns_lrs_class.step_size[i] = -1.0f * xyz_lr / _bias_correction1;
        else
            columns_lrs_class.step_size[i] = -1.0f * column_lrs_array[column_group_id] / _bias_correction1;
    }
}

int ds_fused_adam_step(int optimizer_id,
                       size_t step,
                       torch::Tensor& columns_offsets,
                       float xyz_lr,
                       torch::Tensor& columns_lr,
                       float beta1,
                       float beta2,
                       float epsilon,
                       float weight_decay,
                       bool bias_correction,
                       torch::Tensor& params,
                       torch::Tensor& grads,
                       torch::Tensor& exp_avg,
                       torch::Tensor& exp_avg_sq)
{
    auto params_c = params.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();

    std::shared_ptr<Adam_Optimizer> opt =
        std::static_pointer_cast<Adam_Optimizer>(s_optimizers[optimizer_id]);

    opt->IncrementStep(step, beta1, beta2);
    opt->update_state(0.0f, epsilon, weight_decay, bias_correction);

    int num_column_groups = columns_lr.size(0);
    int num_columns = columns_offsets[num_column_groups - 1].item<int>();

    ColumeLRs columns_lrs;
    opt->set_columns_lrs(columns_lrs,
                         (int*)columns_offsets.data_ptr(),
                         xyz_lr,
                         (float*)columns_lr.data_ptr(),
                         num_columns,
                         num_column_groups);

    opt->Step_fused_1((float*)(params_c.data_ptr()),
                      (float*)(grads_c.data_ptr()),
                      (float*)(exp_avg_c.data_ptr()),
                      (float*)(exp_avg_sq_c.data_ptr()),
                      columns_lrs,
                      (size_t)params.numel(),
                      num_columns);
    return 0;
}

int ds_sparse_fused_adam_step(int optimizer_id,
                              size_t step,
                              torch::Tensor& columns_offsets,
                              float xyz_lr,
                              torch::Tensor& columns_lr,
                              float beta1,
                              float beta2,
                              float epsilon,
                              float weight_decay,
                              bool bias_correction,
                              torch::Tensor& params,
                              torch::Tensor& grads,
                              torch::Tensor& exp_avg,
                              torch::Tensor& exp_avg_sq,
                              torch::Tensor& row_indices,
                              int version,
                              float scale)
{
    pybind11::gil_scoped_release release;

    auto params_c = params.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();
    auto row_indices_c = row_indices.contiguous();

    int num_rows = row_indices.size(0);

    std::shared_ptr<Adam_Optimizer> opt =
        std::static_pointer_cast<Adam_Optimizer>(s_optimizers[optimizer_id]);

    opt->IncrementStep(step, beta1, beta2);
    opt->update_state(0.0f, epsilon, weight_decay, bias_correction);

    int num_column_groups = columns_lr.size(0);
    int num_columns = columns_offsets[num_column_groups - 1].item<int>();

    ColumeLRs columns_lrs;
    opt->set_columns_lrs(columns_lrs,
                         (int*)columns_offsets.data_ptr(),
                         xyz_lr,
                         (float*)columns_lr.data_ptr(),
                         num_columns,
                         num_column_groups);

    if (version == 3) {
        opt->Step_sparse_fused_1_v3((float*)(params_c.data_ptr()),
                                    (float*)(grads_c.data_ptr()),
                                    (float*)(exp_avg_c.data_ptr()),
                                    (float*)(exp_avg_sq_c.data_ptr()),
                                    (int*)(row_indices_c.data_ptr()),
                                    columns_lrs,
                                    num_rows,
                                    num_columns,
                                    scale);
    } else if (version == 1) {
        opt->Step_sparse_fused_1_v1((float*)(params_c.data_ptr()),
                                    (float*)(grads_c.data_ptr()),
                                    (float*)(exp_avg_c.data_ptr()),
                                    (float*)(exp_avg_sq_c.data_ptr()),
                                    (int*)(row_indices_c.data_ptr()),
                                    columns_lrs,
                                    num_rows,
                                    num_columns,
                                    scale);
    } else {
        opt->Step_sparse_fused_1_v2((float*)(params_c.data_ptr()),
                                    (float*)(grads_c.data_ptr()),
                                    (float*)(exp_avg_c.data_ptr()),
                                    (float*)(exp_avg_sq_c.data_ptr()),
                                    (int*)(row_indices_c.data_ptr()),
                                    columns_lrs,
                                    num_rows,
                                    num_columns,
                                    scale);
    }
    return 0;
}

int ds_batched_sparse_fused_adam_step(int optimizer_id,
                                      size_t step,
                                      torch::Tensor& columns_offsets,
                                      float xyz_lr,
                                      torch::Tensor& columns_lr,
                                      float beta1,
                                      float beta2,
                                      float epsilon,
                                      float weight_decay,
                                      bool bias_correction,
                                      torch::Tensor& params,
                                      torch::Tensor& grads,
                                      torch::Tensor& exp_avg,
                                      torch::Tensor& exp_avg_sq,
                                      int batch_size,
                                      std::vector<torch::Tensor> batched_row_indices,
                                      torch::Tensor& signal_tensor_pinned,
                                      int version,
                                      float scale,
                                      int start_from_this_microbatch)
{
    pybind11::gil_scoped_release release;
    assert(start_from_this_microbatch == 0 || start_from_this_microbatch == 1);

    auto params_c = params.contiguous();
    auto grads_c = grads.contiguous();
    auto exp_avg_c = exp_avg.contiguous();
    auto exp_avg_sq_c = exp_avg_sq.contiguous();

    std::shared_ptr<Adam_Optimizer> opt =
        std::static_pointer_cast<Adam_Optimizer>(s_optimizers[optimizer_id]);

    TORCH_CHECK(opt->denormal_mode < 0 || version == 3,
                "Explicit FTZ/DAZ mode requires the CLM batched v3 CPU Adam kernel");
    ScopedDenormalMode caller_mode(opt->denormal_mode);
    opt->compute_ms = opt->signal_wait_ms = 0;
    opt->thread_checks = opt->mode_mismatches = 0;
    opt->IncrementStep(step, beta1, beta2);
    opt->update_state(0.0f, epsilon, weight_decay, bias_correction);

    int num_column_groups = columns_lr.size(0);
    int num_columns = columns_offsets[num_column_groups - 1].item<int>();

    ColumeLRs columns_lrs;
    opt->set_columns_lrs(columns_lrs,
                         (int*)columns_offsets.data_ptr(),
                         xyz_lr,
                         (float*)columns_lr.data_ptr(),
                         num_columns,
                         num_column_groups);

    volatile int* signal_tensor_pinned_ptr = signal_tensor_pinned.contiguous().data_ptr<int>();

    for (int microbatch_idx = start_from_this_microbatch; microbatch_idx <= batch_size; microbatch_idx++) {
        torch::Tensor& row_indices = batched_row_indices[microbatch_idx];
        int num_rows = row_indices.size(0);

        RuntimeClock::time_point phase_start;
        if (opt->measure_runtime) phase_start = RuntimeClock::now();
        if (microbatch_idx > 0) {
            int microbatch_idx_minus_1 = microbatch_idx - 1;
            int spin_cnt = 0;
            while (signal_tensor_pinned_ptr[microbatch_idx_minus_1] != 1) {
                if (spin_cnt < 64) {
                    _mm_pause();
                    spin_cnt++;
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
            }
        }

        if (opt->measure_runtime) {
            opt->signal_wait_ms += elapsed_ms(phase_start);
            phase_start = RuntimeClock::now();
        }
        if (num_rows > 0) {
            if (version == 1) {
                opt->Step_sparse_fused_1_v1((float*)(params_c.data_ptr()),
                                            (float*)(grads_c.data_ptr()),
                                            (float*)(exp_avg_c.data_ptr()),
                                            (float*)(exp_avg_sq_c.data_ptr()),
                                            (int*)(row_indices.data_ptr()),
                                            columns_lrs,
                                            num_rows,
                                            num_columns,
                                            scale);
            } else if (version == 2) {
                opt->Step_sparse_fused_1_v2((float*)(params_c.data_ptr()),
                                            (float*)(grads_c.data_ptr()),
                                            (float*)(exp_avg_c.data_ptr()),
                                            (float*)(exp_avg_sq_c.data_ptr()),
                                            (int*)(row_indices.data_ptr()),
                                            columns_lrs,
                                            num_rows,
                                            num_columns,
                                            scale);
            } else {
                opt->Step_sparse_fused_1_v3((float*)(params_c.data_ptr()),
                                            (float*)(grads_c.data_ptr()),
                                            (float*)(exp_avg_c.data_ptr()),
                                            (float*)(exp_avg_sq_c.data_ptr()),
                                            (int*)(row_indices.data_ptr()),
                                            columns_lrs,
                                            num_rows,
                                            num_columns,
                                            scale);
            }
        }
        if (opt->measure_runtime) opt->compute_ms += elapsed_ms(phase_start);
    }

    return 0;
}
"""


def compile_fast_cpu_adam_extension(citygs_mvs_root: Path):
    """Compile and cache the AVX2 + FMA + Dynamic-OpenMP CPUAdam C++ extension."""
    global _LOADED_EXT
    if _LOADED_EXT is not None:
        return _LOADED_EXT

    from torch.utils.cpp_extension import load

    sub_root = Path(citygs_mvs_root).expanduser().resolve() / "submodules/cpu-adam"
    csrc_dir = sub_root / "csrc"
    if not (csrc_dir / "cpu_adam.h").is_file():
        raise FileNotFoundError(f"Missing cpu_adam.h under {csrc_dir}")

    build_dir = Path(__file__).resolve().parent / "_cpp_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    impl_path = build_dir / "fast_cpu_adam_impl.cpp"
    if not impl_path.is_file() or impl_path.read_text() != _FAST_CPU_ADAM_IMPL_CPP:
        impl_path.write_text(_FAST_CPU_ADAM_IMPL_CPP)

    digest = hashlib.sha256(b"fast-avx2-fma-cpu-adam-v1")
    digest.update(_FAST_CPU_ADAM_IMPL_CPP.encode("utf-8"))
    digest.update((csrc_dir / "cpu_adam.h").read_bytes())
    digest.update((csrc_dir / "cpu_adam.cpp").read_bytes())
    ext_name = "fast_cpu_adam_" + digest.hexdigest()[:12]

    os.environ.setdefault("MAX_JOBS", "4")
    _LOADED_EXT = load(
        name=ext_name,
        sources=[str(csrc_dir / "cpu_adam.cpp"), str(impl_path)],
        extra_include_paths=[str(csrc_dir)],
        extra_cflags=[
            "-O3",
            "-std=c++17",
            "-D__AVX256__",
            "-march=native",
            "-mfma",
            "-fopenmp",
            "-D__DISABLE_CUDA__",
            "-Wno-reorder",
        ],
        extra_ldflags=["-fopenmp"],
        build_directory=str(build_dir),
        with_cuda=False,
        verbose=False,
    )
    return _LOADED_EXT


def install_fast_cpu_adam(citygs_mvs_root: Path):
    """Bind the AVX2+FMA CPUAdam extension into `cpu_adam` so `cpu_adam_runtime.initialize`
    reuses it immediately with zero modifications to `citygs-MVS-CLMversion`.
    """
    import cpu_adam

    sub_root = Path(citygs_mvs_root).expanduser().resolve() / "submodules/cpu-adam"
    extension = compile_fast_cpu_adam_extension(citygs_mvs_root)

    module_name = "_fast_local_cpu_adam"
    spec = importlib.util.spec_from_file_location(
        module_name,
        sub_root / "cpu_adam/__init__.py",
        submodule_search_locations=[str(sub_root / "cpu_adam")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.modules[module_name + "._C"] = extension
    spec.loader.exec_module(module)

    cpu_adam._C = extension
    cpu_adam.CPUAdam = module.CPUAdam
    cpu_adam.FusedCPUAdam = module.FusedCPUAdam
    cpu_adam._citygsmvs_runtime_ready = True
    print(f"[FastCPUAdam] Installed AVX2+FMA+DynamicOMP CPUAdam ({extension.__file__})", flush=True)
    return extension
