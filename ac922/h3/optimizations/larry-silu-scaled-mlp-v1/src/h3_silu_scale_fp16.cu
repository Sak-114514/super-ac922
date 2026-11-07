// SPDX-License-Identifier: BSD-3-Clause
//
// Experimental H3 FC1 -> SiLU/mul -> FC2 operand conversion.
// Semantics to preserve per element:
//   f32 SiLU(gate), f32 multiply by up, RN f32 multiply by 1/128, RN half.
// This source is isolated from production. It has not been built or run on GPU.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <climits>

namespace {

__device__ __forceinline__ float h3_silu_f32(float gate) {
  const float exp_term = expf(-gate);
  const float denominator = 1.0f + exp_term;
  return gate / denominator;
}

__device__ __forceinline__ float h3_scaled_value(float gate, float up) {
  const float product = h3_silu_f32(gate) * up;
  return __fmul_rn(product, 0x1p-7f);
}

__global__ void h3_silu_scale_fp16_kernel(
    const float* __restrict__ fc1, __half* __restrict__ fc2_operand,
    int rows, int ffn_size) {
  const int row = blockIdx.x;
  if (row >= rows) return;

  const int vector_count = ffn_size / 4;
  const int vector_start = static_cast<int>(threadIdx.x);
  const int vector_step = static_cast<int>(blockDim.x);
  const int input_row = row * (ffn_size * 2);
  const int output_row = row * ffn_size;

  for (int vector = vector_start; vector < vector_count; vector += vector_step) {
    const int col = vector * 4;
    const float4 gate = *reinterpret_cast<const float4*>(fc1 + input_row + col);
    const float4 up = *reinterpret_cast<const float4*>(
        fc1 + input_row + ffn_size + col);
    __half2* output = reinterpret_cast<__half2*>(fc2_operand + output_row + col);
    output[0] = __floats2half2_rn(
        h3_scaled_value(gate.x, up.x), h3_scaled_value(gate.y, up.y));
    output[1] = __floats2half2_rn(
        h3_scaled_value(gate.z, up.z), h3_scaled_value(gate.w, up.w));
  }
}

torch::Tensor h3_fc1_silu_scale_fp16(const torch::Tensor& fc1) {
  TORCH_CHECK(fc1.is_cuda(), "FC1 tensor must be CUDA resident");
  TORCH_CHECK(fc1.scalar_type() == torch::kFloat32,
              "FC1 must retain FP32 gate/up values");
  TORCH_CHECK(fc1.dim() == 2 && fc1.is_contiguous(),
              "FC1 must be contiguous [rows, 2*ffn]");
  TORCH_CHECK(fc1.size(1) > 0 && fc1.size(1) % 8 == 0,
              "H3 SwiGLU width must be a positive multiple of four");
  TORCH_CHECK(!fc1.requires_grad(), "inference-only candidate");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(fc1.data_ptr()) % 16 == 0,
              "FC1 requires 16-byte vector-load alignment");

  c10::cuda::CUDAGuard device_guard(fc1.device());
  const int64_t rows64 = fc1.size(0);
  const int64_t full_width64 = fc1.size(1);
  TORCH_CHECK(rows64 <= INT_MAX && full_width64 <= INT_MAX,
              "H3 candidate shape exceeds 32-bit kernel indexing");
  const int rows = static_cast<int>(rows64);
  const int ffn_size = static_cast<int>(full_width64 / 2);
  TORCH_CHECK(rows64 * full_width64 <= INT_MAX,
              "H3 FC2 operand exceeds 32-bit indexing");

  auto output = torch::empty(
      {rows64, ffn_size},
      fc1.options().dtype(torch::kFloat16));
  if (rows == 0) return output;

  constexpr int threads = 1024;
  h3_silu_scale_fp16_kernel<<<rows, threads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      fc1.data_ptr<float>(), reinterpret_cast<__half*>(output.data_ptr()),
      rows, ffn_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward", &h3_fc1_silu_scale_fp16,
             "H3 experimental FC1 SiLU plus scale-to-FP16 input");
}
