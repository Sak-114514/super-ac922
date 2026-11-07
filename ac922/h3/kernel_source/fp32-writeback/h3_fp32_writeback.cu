#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>

#include "h3_fp32_writeback_math.h"

namespace {

__global__ void fp32_gated_residual_writeback(
    const float* base,
    const float* update,
    const float* gate,
    float* destination,
    int64_t width,
    float restore_scale) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_start = row * width;
    for (int64_t column = threadIdx.x; column < width;
         column += blockDim.x) {
        const int64_t index = row_start + column;
        const float base_value = base[index];
        const float update_value = update[index];
        const float gate_value = gate[column];
        destination[index] =
            h3_fp32_gated_residual(base_value, update_value, gate_value,
                                   restore_scale);
    }
}

__global__ void fp32_scaled_fp16_store(
    const float* source,
    __half* destination,
    int64_t width,
    int64_t source_row_stride,
    float scale) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    const int64_t source_row = token * source_row_stride;
    const int64_t output_row_start = token * width;
    for (int64_t column = threadIdx.x; column < width;
         column += blockDim.x) {
        const float scaled = __fmul_rn(source[source_row + column], scale);
        destination[output_row_start + column] = __float2half_rn(scaled);
    }
}

bool valid_scale(float scale) {
    return scale == 1.0f || scale == 128.0f;
}

bool valid_kv_scale(float scale) {
    return scale == 1.0f || scale == 1.0f / 128.0f;
}

}  // namespace

extern "C" int h3_fp32_writeback(
    const float* base,
    const float* update,
    const float* gate,
    float* destination,
    int64_t rows,
    int64_t width,
    float restore_scale,
    cudaStream_t stream) {
    if (rows <= 0 || width <= 0 || !valid_scale(restore_scale) ||
        base == nullptr || update == nullptr || gate == nullptr ||
        destination == nullptr || rows > std::numeric_limits<int64_t>::max() / width ||
        rows > std::numeric_limits<int>::max()) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    constexpr int threads = 256;
    fp32_gated_residual_writeback<<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
        base, update, gate, destination, width, restore_scale);
    return static_cast<int>(cudaPeekAtLastError());
}

extern "C" int h3_scaled_fp32_to_fp16_store(
    const float* source,
    __half* destination,
    int64_t tokens,
    int64_t heads,
    int64_t head_dim,
    int64_t source_row_stride,
    int64_t source_head_stride,
    float scale,
    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || head_dim <= 0 ||
        source_head_stride != head_dim ||
        source == nullptr || destination == nullptr || !valid_kv_scale(scale) ||
        heads > std::numeric_limits<int64_t>::max() / head_dim ||
        tokens > std::numeric_limits<int>::max()) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t width = heads * head_dim;
    if (source_row_stride < width ||
        tokens - 1 > (std::numeric_limits<int64_t>::max() - width) / source_row_stride) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    constexpr int threads = 256;
    fp32_scaled_fp16_store<<<static_cast<unsigned int>(tokens), threads, 0, stream>>>(
        source, destination, width, source_row_stride, scale);
    return static_cast<int>(cudaPeekAtLastError());
}
