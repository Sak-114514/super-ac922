#pragma once

// Keep the pointwise FP32 operations as separately rounded operations.
// CUDA intrinsics make these pointwise operation boundaries explicit without
// changing the compiler's contraction policy for the separate RMS reduction.
// The host path uses volatile stores so this header can be exercised by the
// CPU-only contract smoke test.

#if defined(__CUDACC__)
#define H3_HD __host__ __device__ __forceinline__
#else
#define H3_HD inline
#endif

H3_HD float h3_mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  volatile float result = a * b;
  return result;
#endif
}

H3_HD float h3_add_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(a, b);
#else
  volatile float result = a + b;
  return result;
#endif
}

H3_HD float h3_norm_adaln_scalar(float x, float inverse_rms, float weight,
                                 float scale, float shift) {
  const float normalized = h3_mul_rn(x, inverse_rms);
  const float base = h3_mul_rn(normalized, weight);
  const float scaled = h3_mul_rn(base, scale);
  const float base_plus_scaled = h3_add_rn(base, scaled);
  return h3_add_rn(base_plus_scaled, shift);
}

#undef H3_HD
