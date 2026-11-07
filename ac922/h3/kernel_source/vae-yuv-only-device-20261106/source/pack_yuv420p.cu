// A leaf candidate for SM70. The caller owns its CUDA stream, input, output
// and initially zero invalid flag, and checks the flag after completion.
#if defined(__clang__)
#define H3_PIXEL_INLINE __attribute__((device, always_inline)) inline
#define H3_PIXEL_KERNEL __attribute__((global))
#else
#define H3_PIXEL_INLINE __device__ __forceinline__
#define H3_PIXEL_KERNEL __global__
#endif

namespace h3_yuv {

H3_PIXEL_INLINE float add(float a, float b) {
    float out;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

H3_PIXEL_INLINE float mul(float a, float b) {
    float out;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

H3_PIXEL_INLINE bool finite(float value) {
    unsigned int bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(value));
    return (bits & 0x7f800000U) != 0x7f800000U;
}

H3_PIXEL_INLINE float widen(float value) { return value; }

H3_PIXEL_INLINE float widen(unsigned short bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

H3_PIXEL_INLINE unsigned char rounded_u8(float value) {
    int out;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(out) : "f"(value));
    return static_cast<unsigned char>(out);
}

}  // namespace h3_yuv

#include "pixel_math.h"

namespace {

template <typename T>
H3_PIXEL_INLINE void pack_video(const T* raw, int width, int height, int frames,
                                unsigned char* yuv, unsigned int* invalid) {
    unsigned int bx, by, t, tx, ty, nx, ny;
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(bx));
    asm("mov.u32 %0, %%ctaid.y;" : "=r"(by));
    asm("mov.u32 %0, %%ctaid.z;" : "=r"(t));
    asm("mov.u32 %0, %%tid.x;" : "=r"(tx));
    asm("mov.u32 %0, %%tid.y;" : "=r"(ty));
    asm("mov.u32 %0, %%ntid.x;" : "=r"(nx));
    asm("mov.u32 %0, %%ntid.y;" : "=r"(ny));
    const unsigned int x = bx * nx + tx;
    const unsigned int y = by * ny + ty;
    if (width <= 0 || height <= 0 || frames <= 0 || (width & 1) || (height & 1)) {
        asm volatile("red.global.or.b32 [%0], 1;" : : "l"(invalid) : "memory");
        return;
    }
    if (t >= static_cast<unsigned int>(frames) || x >= static_cast<unsigned int>(width / 2) ||
        y >= static_cast<unsigned int>(height / 2)) return;
    const auto pixels = static_cast<unsigned long long>(width) * height;
    const auto frame_offset = t * pixels;
    if (!h3_yuv::pack_block(raw + frame_offset, frames * pixels,
                            yuv + (frame_offset * 3 / 2), width, height, x, y)) {
        asm volatile("red.global.or.b32 [%0], 1;" : : "l"(invalid) : "memory");
    }
}

}  // namespace

// Input contiguous [1,3,T,H,W], output concatenated frame-major Y,U,V.
// Suggested block (32,8,1), grid (ceil(W/64),ceil(H/16),T).
extern "C" H3_PIXEL_KERNEL void h3_pack_yuv420p_raw_f16(
        const unsigned short* raw, int width, int height, int frames,
        unsigned char* yuv, unsigned int* invalid) {
    pack_video(raw, width, height, frames, yuv, invalid);
}

extern "C" H3_PIXEL_KERNEL void h3_pack_yuv420p_raw_f32(
        const float* raw, int width, int height, int frames,
        unsigned char* yuv, unsigned int* invalid) {
    pack_video(raw, width, height, frames, yuv, invalid);
}
