#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>

#include "q4k_pair_decode.h"

// One lane handles two adjacent columns. The 2-D grid assigns rows directly,
// avoiding per-element row division/modulo in the scalar flattened kernel.
// Q4_K's 32-value groups make every even-aligned pair share scale/min metadata.
__global__ void q4k_fold_delta_f16_pair2_kernel(
    const uint8_t *__restrict__ q4_bytes,
    const float *__restrict__ delta_f32,
    __half *__restrict__ output_f16,
    int64_t rows,
    int64_t columns,
    int64_t q4_row_stride_bytes,
    int64_t delta_row_stride,
    int64_t output_row_stride,
    float strength) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int64_t column = static_cast<int64_t>(blockIdx.x) *
        (static_cast<int64_t>(blockDim.x) * 2) +
        static_cast<int64_t>(threadIdx.x) * 2;
    if (row >= rows || column + 1 >= columns) {
        return;
    }

    const auto *row_blocks = reinterpret_cast<const Q4KBlock *>(
        q4_bytes + row * q4_row_stride_bytes);
    const int64_t block_index = column / 256;
    const int in_block = static_cast<int>(column % 256);
    float base0_f32, base1_f32;
    q4k_decode_pair_f32(row_blocks + block_index, in_block,
                        &base0_f32, &base1_f32);
    const __half2 base16 = __floats2half2_rn(base0_f32, base1_f32);

    const int64_t delta_offset = row * delta_row_stride + column;
    const float scaled0_f32 = __fmul_rn(delta_f32[delta_offset], strength);
    const float scaled1_f32 = __fmul_rn(delta_f32[delta_offset + 1], strength);
    const __half2 delta16 = __floats2half2_rn(scaled0_f32, scaled1_f32);
    const __half2 sum16 = __hadd2(base16, delta16);

    __half *output = output_f16 + row * output_row_stride + column;
    if ((reinterpret_cast<uintptr_t>(output) & (alignof(__half2) - 1u)) == 0) {
        *reinterpret_cast<__half2 *>(output) = sum16;
    } else {
        output[0] = __low2half(sum16);
        output[1] = __high2half(sum16);
    }
}

namespace {

bool valid_row_span(int64_t rows, int64_t columns, int64_t q4_row_stride_bytes,
                    int64_t delta_row_stride, int64_t output_row_stride) {
    if (rows <= 0 || rows > 65535 || columns <= 0 || columns % 256 != 0 ||
        q4_row_stride_bytes <= 0 || delta_row_stride < columns ||
        output_row_stride < columns ||
        rows > std::numeric_limits<int64_t>::max() / columns) {
        return false;
    }
    const int64_t blocks_per_row = columns / 256;
    if (blocks_per_row > std::numeric_limits<int64_t>::max() /
                             static_cast<int64_t>(sizeof(Q4KBlock))) {
        return false;
    }
    const int64_t q4_row_bytes = blocks_per_row * sizeof(Q4KBlock);
    if (q4_row_stride_bytes < q4_row_bytes ||
        q4_row_stride_bytes % alignof(Q4KBlock) != 0) {
        return false;
    }
    const int64_t max = std::numeric_limits<int64_t>::max();
    return rows == 1 ||
        (q4_row_stride_bytes <= (max - q4_row_bytes) / (rows - 1) &&
         delta_row_stride <= (max - columns) / (rows - 1) &&
         output_row_stride <= (max - columns) / (rows - 1));
}

}  // namespace

extern "C" int h3_q4k_fold_delta_f16_pair2_async(
    const void *q4_rows,
    const float *delta_f32,
    void *output_f16,
    int64_t rows,
    int64_t columns,
    int64_t q4_row_stride_bytes,
    int64_t delta_row_stride,
    int64_t output_row_stride,
    float strength,
    void *cuda_stream) {
    if (!q4_rows || !delta_f32 || !output_f16 || !std::isfinite(strength) ||
        !valid_row_span(rows, columns, q4_row_stride_bytes,
                        delta_row_stride, output_row_stride)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr unsigned int threads = 256;
    const int64_t blocks_x = (columns - 1) / (threads * 2) + 1;
    if (blocks_x <= 0 || blocks_x > std::numeric_limits<int>::max()) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned int>(blocks_x),
                    static_cast<unsigned int>(rows), 1);
    q4k_fold_delta_f16_pair2_kernel<<<grid, threads, 0,
        reinterpret_cast<cudaStream_t>(cuda_stream)>>>(
            reinterpret_cast<const uint8_t *>(q4_rows), delta_f32,
            reinterpret_cast<__half *>(output_f16), rows, columns,
            q4_row_stride_bytes, delta_row_stride, output_row_stride, strength);
    return static_cast<int>(cudaGetLastError());
}
