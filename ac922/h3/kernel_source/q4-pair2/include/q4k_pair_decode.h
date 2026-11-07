#pragma once

#include <stdint.h>

#include "../../../include/q4k_decode.h"

// Decode an even-aligned pair from the same 32-value Q4_K group. Such pairs
// share scale/minimum metadata and one pair of half block scales. Odd or
// group-edge inputs use the scalar decoder to keep this helper general.
__host__ __device__ inline void q4k_decode_pair_f32(
    const Q4KBlock *block, int k_in_block, float *first, float *second) {
    const int lane = k_in_block & 31;
    if ((k_in_block & 1) != 0 || lane == 31) {
        *first = q4k_decode_value_f32(block, k_in_block);
        *second = q4k_decode_value_f32(block, k_in_block + 1);
        return;
    }

    const int group = k_in_block >> 5;
    uint8_t scale_q, min_q;
    q4k_scale_min(block->scales, group, &scale_q, &min_q);
    const float d = q4k_fp16_bits_to_f32(block->d);
    const float dmin = q4k_fp16_bits_to_f32(block->dmin);
    const float d1 = d * static_cast<float>(scale_q);
    const float m1 = dmin * static_cast<float>(min_q);

    const int packed_index = (group >> 1) * 32 + lane;
#if defined(__CUDA_ARCH__)
    // Even lane plus the 16-byte Q4_K header makes this a naturally aligned
    // little-endian 16-bit load on the target GPU.
    const uint16_t packed_pair = *reinterpret_cast<const uint16_t *>(
        block->qs + packed_index);
#else
    const uint16_t packed_pair = static_cast<uint16_t>(block->qs[packed_index]) |
        static_cast<uint16_t>(static_cast<uint16_t>(block->qs[packed_index + 1]) << 8);
#endif
    const int nibble_shift = (group & 1) ? 4 : 0;
    const int quant0 = (packed_pair >> nibble_shift) & 0x0f;
    const int quant1 = (packed_pair >> (nibble_shift + 8)) & 0x0f;
    const float weighted0 = d1 * static_cast<float>(quant0);
    const float weighted1 = d1 * static_cast<float>(quant1);
    *first = weighted0 - m1;
    *second = weighted1 - m1;
}
