#pragma once

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define H3_FP32_HD __host__ __device__ __forceinline__
#else
#define H3_FP32_HD inline
#endif

H3_FP32_HD float h3_fp32_multiply_rn(float left, float right) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(left, right);
#else
    volatile float rounded = left * right;
    return rounded;
#endif
}

H3_FP32_HD float h3_fp32_add_rn(float left, float right) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(left, right);
#else
    volatile float rounded = left + right;
    return rounded;
#endif
}

H3_FP32_HD float h3_fp32_gated_residual(
    float base,
    float update,
    float gate,
    float restore_scale) {
    const float restored = h3_fp32_multiply_rn(update, restore_scale);
    const float gated = h3_fp32_multiply_rn(restored, gate);
    return h3_fp32_add_rn(base, gated);
}

#undef H3_FP32_HD
