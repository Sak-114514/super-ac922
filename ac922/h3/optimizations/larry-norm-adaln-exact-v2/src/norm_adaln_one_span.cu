#include <algorithm>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "cub_helpers.h"
#include "ordered_f32.h"

namespace {

constexpr int kHiddenSize = 5376;
constexpr int kVectorWidth = 4;

static_assert(kHiddenSize % kVectorWidth == 0);
static_assert(sizeof(float4) == sizeof(float) * kVectorWidth);

// This specializes the aligned, contiguous float4 fast branch of
// vllm::vectorize_read_with_alignment<VEC_SIZE=4>. The caller rejects
// misaligned pointers and non-contiguous [rows,5376] inputs rather than
// silently entering a different scalar-prefix/tail mapping.
__global__ void rmsnorm_adaln_one_span_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    float* __restrict__ output,
    int hidden_size,
    float epsilon) {
  __shared__ typename cub::BlockReduce<float, 1024>::TempStorage reduce_store;
  __shared__ float inverse_rms;

  const int vector_count = hidden_size / kVectorWidth;
  const float4* input4 = reinterpret_cast<const float4*>(
      input + static_cast<int64_t>(blockIdx.x) * hidden_size);
  float variance = 0.0f;

  // Same source-level thread-stride and in-vector accumulation order as the
  // vLLM VEC_SIZE=4 aligned read branch: i = threadIdx.x + n*blockDim.x, then
  // components x/y/z/w in order. Leave NVCC's default contraction policy in
  // place until the installed baseline SASS establishes whether its
  // variance += x*x statements become FFMA. Source order alone does not
  // prove identical rounding; a real-device bitwise comparison is required.
  for (int i = threadIdx.x; i < vector_count; i += blockDim.x) {
    const float4 v = input4[i];
    variance += v.x * v.x;
    variance += v.y * v.y;
    variance += v.z * v.z;
    variance += v.w * v.w;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  variance = BlockReduce(reduce_store).Reduce(variance, CubAddOp{}, blockDim.x);
  if (threadIdx.x == 0) {
    // Keep the original runtime hidden_size division and rsqrtf call.
    inverse_rms = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  const float4* weight4 = reinterpret_cast<const float4*>(weight);
  const float4* scale4 = reinterpret_cast<const float4*>(scale);
  const float4* shift4 = reinterpret_cast<const float4*>(shift);
  float4* output4 = reinterpret_cast<float4*>(
      output + static_cast<int64_t>(blockIdx.x) * hidden_size);

  for (int i = threadIdx.x; i < vector_count; i += blockDim.x) {
    const float4 x = input4[i];
    const float4 w = weight4[i];
    const float4 a = scale4[i];
    const float4 b = shift4[i];
    float4 y;
    y.x = h3_norm_adaln_scalar(x.x, inverse_rms, w.x, a.x, b.x);
    y.y = h3_norm_adaln_scalar(x.y, inverse_rms, w.y, a.y, b.y);
    y.z = h3_norm_adaln_scalar(x.z, inverse_rms, w.z, a.z, b.z);
    y.w = h3_norm_adaln_scalar(x.w, inverse_rms, w.w, a.w, b.w);
    output4[i] = y;
  }
}

}  // namespace

void launch_rmsnorm_adaln_one_span(const float* input, const float* weight,
                                   const float* scale, const float* shift,
                                   float* output, int span_rows,
                                   int dispatch_rows, float epsilon,
                                   cudaStream_t stream) {
  // Match rms_norm(): max_block_size is selected from the *full original
  // tensor's* row count, not the per-span row count.
  const int max_block_size = dispatch_rows < 256 ? 1024 : 256;
  const int threads = std::min(kHiddenSize / kVectorWidth, max_block_size);
  rmsnorm_adaln_one_span_kernel<<<span_rows, threads, 0, stream>>>(
      input, weight, scale, shift, output, kHiddenSize, epsilon);
}
